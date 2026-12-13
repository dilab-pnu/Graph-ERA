from __future__ import annotations

import json
import base64
import mimetypes
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.utils.json_utils import extract_json_object


@dataclass
class LLMCallRecord:
    elapsed_s: float
    prompt_chars: int
    response_chars: int


class LocalLLMClient:
    """Lazy local LLM wrapper for M3D extraction agents.

    A single LocalLLMClient instance owns the loaded model. Agents receive this
    instance and call `generate_json`, so multiple agents in one process reuse
    the same model instead of loading it repeatedly.
    """

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 2048,
        verbose: bool = False,
    ):
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.verbose = verbose
        self._model: Any | None = None
        self._processor: Any | None = None
        self._torchvision_stub_library: Any | None = None
        self.load_count = 0
        self.call_count = 0
        self.call_records: list[LLMCallRecord] = []
        self._raw_response_count = 0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def generate_text(self, prompt: str) -> str:
        started = time.perf_counter()
        if self.model.startswith("hf:"):
            content = self._generate_hf(prompt)
        elif self.model.startswith("vllm:"):
            content = self._generate_vllm(prompt)
        else:
            raise ValueError(f"Unsupported M3D LLM model URI: {self.model}")
        self._record_call(started, prompt, content)
        return content

    def generate_vision_text(self, prompt: str, image_paths: list[str | Path]) -> str:
        started = time.perf_counter()
        if self.model.startswith("hf:"):
            content = self._generate_hf_vision(prompt, image_paths)
        elif self.model.startswith("vllm:"):
            content = self._generate_vllm(prompt, image_paths=image_paths)
        else:
            raise ValueError(f"Unsupported M3D LLM model URI: {self.model}")
        self._record_call(started, prompt, content)
        return content

    def generate_vision_json(self, prompt: str, image_paths: list[str | Path]) -> dict[str, Any]:
        content = self.generate_vision_text(prompt, image_paths)
        try:
            return extract_json_object(content)
        except ValueError:
            retry_prompt = _json_retry_prompt(prompt)
            return extract_json_object(self.generate_vision_text(retry_prompt, image_paths))

    def _record_call(self, started: float, prompt: str, content: str) -> None:
        elapsed = round(time.perf_counter() - started, 3)
        self.call_count += 1
        self.call_records.append(LLMCallRecord(elapsed, len(prompt), len(content)))

    def generate_json(self, prompt: str) -> dict[str, Any]:
        content = self.generate_text(prompt)
        try:
            return extract_json_object(content)
        except ValueError:
            retry_prompt = _json_retry_prompt(prompt)
            return extract_json_object(self.generate_text(retry_prompt))

    def stats(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "is_loaded": self.is_loaded,
            "load_count": self.load_count,
            "call_count": self.call_count,
            "calls": [record.__dict__ for record in self.call_records],
        }

    def close(self) -> None:
        self._model = None
        self._processor = None
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _generate_hf(self, prompt: str) -> str:
        import torch

        self._load_hf()
        text = self._chat_template(prompt)
        inputs = self._processor(text=[text], return_tensors="pt")
        try:
            device = next(self._model.parameters()).device
        except Exception:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": getattr(tokenizer, "eos_token_id", None),
        }
        if self.temperature > 0:
            generate_kwargs["temperature"] = self.temperature
            generate_kwargs["top_p"] = self.top_p
        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **generate_kwargs)
        new_ids = output_ids[:, inputs["input_ids"].shape[-1] :]
        return self._processor.batch_decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def _generate_hf_vision(self, prompt: str, image_paths: list[str | Path]) -> str:
        import torch
        from PIL import Image

        if not image_paths:
            raise RuntimeError("HF vision generation requires at least one image path.")
        self._load_hf()
        text = self._chat_template(prompt)
        images = [Image.open(path).convert("RGB") for path in image_paths]
        try:
            inputs = self._processor(text=[text], images=images, return_tensors="pt")
        except TypeError as exc:
            raise RuntimeError("Loaded HF processor does not accept image inputs.") from exc
        try:
            device = next(self._model.parameters()).device
        except Exception:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": getattr(tokenizer, "eos_token_id", None),
        }
        if self.temperature > 0:
            generate_kwargs["temperature"] = self.temperature
            generate_kwargs["top_p"] = self.top_p
        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **generate_kwargs)
        new_ids = output_ids[:, inputs["input_ids"].shape[-1] :]
        return self._processor.batch_decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def _generate_vllm(self, prompt: str, image_paths: list[str | Path] | None = None) -> str:
        base_url, served_model_name = self._vllm_endpoint()
        request_prompt = self._vllm_prompt(prompt)
        content: str | list[dict[str, Any]]
        if image_paths:
            content = [{"type": "text", "text": request_prompt}]
            for image_path in image_paths:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _image_data_url(Path(image_path))},
                    }
                )
        else:
            content = request_prompt
        payload: dict[str, Any] = {
            "model": served_model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
        }
        if _env_flag("M3D_VLLM_JSON_OBJECT"):
            payload["response_format"] = {"type": "json_object"}
        if _env_flag("M3D_VLLM_DISABLE_THINKING"):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout = int(os.environ.get("M3D_VLLM_HTTP_TIMEOUT", "1800"))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                parsed = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"vLLM HTTP {exc.code}: {detail}") from exc
        choices = parsed.get("choices") or []
        if not choices:
            raise RuntimeError(f"vLLM response has no choices: {parsed}")
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if not content:
            raise RuntimeError(f"vLLM response has empty content: {parsed}")
        result = str(content).strip()
        self._save_raw_response(result)
        return result

    def _vllm_prompt(self, prompt: str) -> str:
        if not _env_flag("M3D_VLLM_DISABLE_THINKING"):
            return prompt
        directive = (
            "/no_think\n"
            "Return only one valid JSON object. Do not include reasoning, analysis, markdown fences, or prose.\n\n"
        )
        return directive + prompt

    def _save_raw_response(self, content: str) -> None:
        raw_dir = os.environ.get("M3D_RAW_RESPONSE_DIR", "").strip()
        if not raw_dir:
            return
        self._raw_response_count += 1
        path = Path(raw_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"raw_response_{self._raw_response_count:04d}.txt").write_text(
            content,
            encoding="utf-8",
            errors="replace",
        )

    def _vllm_endpoint(self) -> tuple[str, str]:
        spec = self.model.removeprefix("vllm:")
        if "|" in spec:
            base_url, served_model_name = spec.rsplit("|", 1)
        else:
            base_url = spec
            served_model_name = os.environ.get("M3D_VLLM_SERVED_MODEL_NAME", "").strip()
        if not base_url:
            raise ValueError("vLLM model URI must include a base URL.")
        if not served_model_name:
            raise ValueError(
                "vLLM model URI must include a served model name, or set M3D_VLLM_SERVED_MODEL_NAME."
            )
        return base_url, served_model_name

    def _load_hf(self) -> None:
        if self._model is not None:
            return
        started = time.perf_counter()
        model_id = self.model.removeprefix("hf:")
        import torch

        self._ensure_torchvision_nms_stub()
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor
        try:
            from transformers import AutoModelForMultimodalLM
        except ImportError:
            AutoModelForMultimodalLM = None

        self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        common_kwargs = {"device_map": "auto", "trust_remote_code": True, "low_cpu_mem_usage": True}
        dtype_kwargs = {"dtype": torch.bfloat16}
        model_errors: list[str] = []
        model_classes = [cls for cls in (AutoModelForMultimodalLM, AutoModelForImageTextToText, AutoModelForCausalLM) if cls is not None]
        for model_class in model_classes:
            try:
                self._model = model_class.from_pretrained(model_id, **common_kwargs, **dtype_kwargs)
                self._model.eval()
                break
            except TypeError:
                self._model = model_class.from_pretrained(model_id, **common_kwargs, torch_dtype=torch.bfloat16)
                self._model.eval()
                break
            except Exception as exc:
                model_errors.append(f"{model_class.__name__}: {exc}")
                self._model = None
        if self._model is None:
            raise RuntimeError("Failed to load HF model: " + " | ".join(model_errors))
        self.load_count += 1
        if self.verbose:
            print(f"[M3D LLM] loaded {model_id} in {time.perf_counter() - started:.2f}s")

    def _chat_template(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            return self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _ensure_torchvision_nms_stub(self) -> None:
        try:
            from torch.library import Library

            lib = Library("torchvision", "DEF")
            try:
                lib.define("nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
                self._torchvision_stub_library = lib
            except RuntimeError as exc:
                if "already" not in str(exc).lower():
                    raise
        except Exception:
            pass

def _image_data_url(image_path: Path) -> str:
    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{data}"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _json_retry_prompt(prompt: str) -> str:
    return (
        f"{prompt}\n\n"
        "The previous response was not valid JSON. Rerun the same extraction from the same evidence. "
        "Return one compact, fully closed JSON object only. "
        "Do not include markdown, explanations, evidence text, or trailing comments. "
        "Keep labels concise so the JSON fits within the response budget."
    )
