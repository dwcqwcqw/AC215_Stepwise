"""Reserve worst-case per-provider attempt cost before making a paid request."""
import json
from pathlib import Path
import threading

# Global standard list prices, deliberately ignoring introductory discounts.
# https://cloud.google.com/model-garden/pricing (checked 2026-11-02)
RATES = {'gemini-3.8-flash': (1.5, 7.5), 'gemini-3.5-flash': (1.5, 9.)}


class BudgetExhausted(RuntimeError):
    pass


class AttemptBudget:
    def __init__(self, cap, path):
        if not 0 < cap <= 5:
            raise ValueError('Only a bounded USD5 API pilot is registered')
        self.cap, self.path = cap, Path(path)
        self.lock = threading.Lock()
        self.records = []
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def reserve(self, model, body):
        if model not in RATES:
            raise ValueError('Unreviewed model price')
        # A byte per token is a conservative text bound, with overhead cushion.
        input_bound = len(json.dumps(body, ensure_ascii=False).encode())+4096
        output_bound = body['generationConfig']['maxOutputTokens']
        if not 1 <= output_bound <= 16384:
            raise ValueError('Unregistered maximum output')
        inp, out = RATES[model]
        reserve = (input_bound*inp+output_bound*out)/1e6
        with self.lock:
            if sum(r['charged_allowance_usd'] for r in self.records)+reserve > self.cap:
                raise BudgetExhausted('Insufficient per-attempt reserve; no request sent')
            entry = {'model': model, 'input_token_upper_bound': input_bound,
                'output_token_upper_bound': output_bound, 'reservation_usd': reserve,
                'charged_allowance_usd': reserve, 'status': 'pending'}
            self.records.append(entry)
            self.save()
            return len(self.records)-1

    def settle(self, identifier, usage=None):
        with self.lock:
            r = self.records[identifier]
            if r['status'] != 'pending':
                raise ValueError('Attempt already settled')
            # A failed stream or missing usage retains its entire reservation.
            if usage and 'promptTokenCount' in usage and 'totalTokenCount' in usage:
                input_tokens = int(usage['promptTokenCount'])
                output_tokens = max(int(usage['totalTokenCount'])-input_tokens,
                    int(usage.get('candidatesTokenCount', 0))+int(usage.get('thoughtsTokenCount', 0)))
                if input_tokens > r['input_token_upper_bound'] or output_tokens > r['output_token_upper_bound']:
                    raise ValueError('Provider usage exceeded the registered token bound')
                inp, out = RATES[r['model']]
                r.update(usage=usage, charged_allowance_usd=(input_tokens*inp+output_tokens*out)/1e6,
                         status='usage_recorded')
            else:
                r['status'] = 'unknown_usage_full_reservation_retained'
            self.save()

    def save(self):
        value = {'cap_usd': self.cap,
            'charged_allowance_usd': sum(r['charged_allowance_usd'] for r in self.records),
            'attempts': self.records, 'is_invoice': False,
            'failed_attempts_count': 'Unknown usage retains full pre-attempt reservation'}
        self.path.with_suffix('.tmp').write_text(json.dumps(value, indent=2)+'\n')
        self.path.with_suffix('.tmp').replace(self.path)
