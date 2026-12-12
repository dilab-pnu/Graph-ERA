"""Experiment-only ceilings around the preserved client; never trim model inputs."""
import json
import time
import urllib.request


def server_budget(client, system, user):
    request = urllib.request.Request(client.base_url.removesuffix('/v1') + '/tokenize',
        data=json.dumps({'model': client.model, 'messages': [
            {'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            'add_generation_prompt': True}, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=client.timeout) as response:
        value = json.loads(response.read().decode('utf-8'))
    return {'count': int(value['count']), 'max_model_len': int(value['max_model_len'])}


def limited_client_class(original, protocol, *, tokenize=server_budget):
    class BudgetClient(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.used_tokens = 0
            self.budget_events = []

        def _event(self, event):
            self.budget_events.append(event)
            if self.log_path:
                destination = self.log_path.with_name('budget_events.jsonl')
                with destination.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + '\n')

        def complete(self, system, user, *, max_tokens=0, json_mode=False):
            budget = tokenize(self, system, user)
            event = {**budget, 'tokens_used_before': self.used_tokens,
                     'input_ceiling': protocol['input_tokens_per_call'],
                     'total_ceiling': protocol['total_llm_tokens_per_method_question'],
                     'requested_max_tokens': max_tokens, 'input_truncated': False}
            if budget['count'] > protocol['input_tokens_per_call']:
                event['status'] = 'input_ceiling_exceeded_no_generation'
                self._event(event)
                raise RuntimeError('experiment_input_ceiling_exceeded; no input removed')
            available = min(budget['max_model_len'] - budget['count'],
                protocol['total_llm_tokens_per_method_question'] - self.used_tokens - budget['count'])
            if available < 1:
                event['status'] = 'total_or_physical_budget_exhausted_no_generation'
                self._event(event)
                raise RuntimeError('experiment_total_or_physical_budget_exhausted; no input removed')
            if max_tokens < 0:
                raise ValueError('Negative output ceiling')
            output = min(max_tokens or protocol['output_tokens_per_call'],
                         protocol['output_tokens_per_call'], available)
            event['applied_max_tokens'] = output
            if self.log_path is None:
                raise RuntimeError('Raw LLM logging is mandatory for budget accounting')
            old_size = self.log_path.stat().st_size if self.log_path.exists() else 0
            before = self.call_count
            started = time.monotonic()
            try:
                result = super().complete(system, user, max_tokens=output, json_mode=json_mode)
                event['status'] = 'completed'
                return result
            except Exception as exc:
                event['status'] = 'error'
                event['error'] = {'type': type(exc).__name__, 'message': str(exc)}
                raise
            finally:
                event['generation_calls'] = self.call_count - before
                event['elapsed_seconds'] = time.monotonic() - started
                if self.log_path.exists():
                    with self.log_path.open('rb') as handle:
                        handle.seek(old_size)
                        added = [json.loads(line) for line in handle.read().decode('utf-8').splitlines() if line.strip()]
                else:
                    added = []
                usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
                for call in added:
                    current = call['response']['usage']
                    assert current['prompt_tokens'] <= protocol['input_tokens_per_call']
                    assert current['completion_tokens'] <= output
                    for key in usage:
                        usage[key] += current[key]
                self.used_tokens += usage['total_tokens']
                event['usage'] = usage
                event['tokens_used_after'] = self.used_tokens
                event['usage_confirmed'] = len(added) == event['generation_calls']
                self._event(event)
                if not event['usage_confirmed']:
                    raise RuntimeError('Generation usage unconfirmed; abort rather than undercount')
                assert self.used_tokens <= protocol['total_llm_tokens_per_method_question']
    return BudgetClient
