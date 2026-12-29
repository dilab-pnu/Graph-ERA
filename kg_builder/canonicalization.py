from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

VOCABULARY_DIR = Path(__file__).with_name("vocabulary")

_SUBSCRIPT_TRANSLATION = str.maketrans(
    {
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "ₓ": "x",
    }
)
_DASHES = "‐‑‒–—−"


@dataclass(frozen=True)
class CanonicalTerm:
    source: str
    canonical: str
    rule: str

    @property
    def changed(self) -> bool:
        return self.source != self.canonical


def _display_normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.translate(_SUBSCRIPT_TRANSLATION)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    for dash in _DASHES:
        text = text.replace(dash, "-")
    return " ".join(text.strip().split())


def _lookup_key(value: str) -> str:
    text = _display_normalize(value).casefold().replace("_", " ")
    text = re.sub(r"\s*-\s*", "-", text)
    return " ".join(text.split())


def _load_registry(path: Path) -> dict[str, tuple[str, str]]:
    registry: dict[str, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            alias = _lookup_key(row.get("alias", ""))
            canonical = _display_normalize(row.get("canonical", ""))
            if not alias or not canonical:
                continue
            prior = registry.get(alias)
            if prior and prior[0] != canonical:
                raise ValueError(
                    f"Conflicting canonical terms for {row.get('alias')!r}: "
                    f"{prior[0]!r} versus {canonical!r}"
                )
            registry[alias] = (canonical, row.get("note", "").strip())
    return registry


class VocabularyCanonicalizer:
    """Conservative corpus-wide normalization for shared KG node identity.

    Source CSV values remain untouched. Only unambiguous orthographic,
    abbreviation, and verb/noun variants listed in the versioned registries
    are merged. Unlisted terms retain their normalized source spelling.
    """

    def __init__(
        self,
        material_registry: Path | None = None,
        method_registry: Path | None = None,
    ) -> None:
        self.material_registry_path = material_registry or VOCABULARY_DIR / "material_aliases.csv"
        self.method_registry_path = method_registry or VOCABULARY_DIR / "method_aliases.csv"
        self._materials = _load_registry(self.material_registry_path)
        self._methods = _load_registry(self.method_registry_path)

    def material(self, value: str) -> CanonicalTerm:
        return self._canonicalize(value, self._materials, "material_alias")

    def method(self, value: str) -> CanonicalTerm:
        return self._canonicalize(value, self._methods, "method_alias")

    @staticmethod
    def _canonicalize(
        value: str,
        registry: dict[str, tuple[str, str]],
        alias_rule: str,
    ) -> CanonicalTerm:
        source = str(value or "").strip()
        normalized = _display_normalize(source)
        if not normalized:
            return CanonicalTerm(source=source, canonical="", rule="blank")
        registered = registry.get(_lookup_key(normalized))
        if registered:
            canonical = registered[0]
            rule = alias_rule if canonical != source else "canonical"
            return CanonicalTerm(source=source, canonical=canonical, rule=rule)
        rule = "format_normalization" if normalized != source else "unchanged"
        return CanonicalTerm(source=source, canonical=normalized, rule=rule)


def assert_protected_distinctions(canonicalizer: VocabularyCanonicalizer) -> None:
    """Fail if a future registry merges technologically distinct concepts."""

    protected_material_pairs = (
        ("SiO2", "SiOx"),
        ("Al2O3", "AlOx"),
        ("HfO2", "HfOx"),
        ("IGZO", "a-IGZO"),
    )
    protected_method_pairs = (
        ("ALD", "PE-ALD"),
        ("ALD", "thermal ALD"),
        ("CVD", "PECVD"),
        ("CVD", "LPCVD"),
        ("RIE", "ICP-RIE"),
        ("sputtering", "RF sputtering"),
    )
    for left, right in protected_material_pairs:
        if canonicalizer.material(left).canonical == canonicalizer.material(right).canonical:
            raise AssertionError(f"Protected materials were merged: {left} and {right}")
    for left, right in protected_method_pairs:
        if canonicalizer.method(left).canonical == canonicalizer.method(right).canonical:
            raise AssertionError(f"Protected methods were merged: {left} and {right}")
