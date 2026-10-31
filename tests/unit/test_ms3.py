import unittest
import asyncio
import json
from ms3.data import prepare
from ms3.metrics import evaluate
from shared.monitoring import RequestMetricsMiddleware


def test_transport_resume_keeps_reused_tail_and_original_attempts(tmp_path, monkeypatch):
    import io
    import sys
    from ms3 import baseline
    from ms3.train import read_rows
    labels = dict(TR=5, CC=5, LR=5, GRA=5)
    source = tmp_path / 'test.jsonl'
    source.write_text(''.join(json.dumps(dict(id=str(i), prompt='An example question',
        essay='An example essay', labels=labels)) + '\n' for i in range(3)))
    ordered = read_rows(source, 3)
    output = tmp_path / 'results'
    output.mkdir()
    previous = [dict(id=r['id'], reference=labels, prediction=labels) for r in ordered]
    previous[1].update(prediction=None, error_type='URLError')
    (output / 'gemini-rag-predictions.json').write_text(json.dumps(previous))
    (output / 'gemini-rag-metrics.json').write_text(json.dumps(
        {'api': 'https://example.test', 'readiness': {'status': 'ready'}}))
    posts = []
    def urlopen(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(b'{"status":"ready"}')
        posts.append(json.loads(request.data))
        return io.BytesIO(json.dumps({'criteria': [dict(criterion=k, score=v)
                                  for k, v in labels.items()]}).encode())
    monkeypatch.setattr(baseline.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(sys, 'argv', ['baseline', '--test', str(source), '--limit', '3',
        '--api', 'https://example.test', '--output', str(output), '--resume', '--retry-transport-errors'])
    baseline.main()
    final = json.loads((output / 'gemini-rag-predictions.json').read_text())
    assert [r['id'] for r in final] == [r['id'] for r in ordered]
    assert len(posts) == 1
    assert final[-1] == previous[-1]
    assert final[1]['previous_attempts'][0]['error_type'] == 'URLError'


def record(i, prompt, essay):
    return {'essay_id': str(i), 'question': prompt, 'essay_text': essay,
            'task_achievement_band': 5, 'coherence_cohesion_band': 6,
            'lexical_resource_band': 5, 'grammatical_range_band': 6,
            'gpt_advices': ['DO NOT LEAK THIS LABEL']}


class DataTests(unittest.TestCase):
    def test_groups_and_duplicates_are_isolated(self):
        essay = ' '.join(f'word{i}' for i in range(50))
        prompt = 'Should all school students study music and art every day?'
        rows = [record(1, prompt, essay), record(2, prompt, essay),
                record(3, prompt.upper(), essay + ' extra addition'),
                record(4, 'How should cities improve access to public transport services?', essay + ' minor edit')]
        splits, audit = prepare(rows)
        actual = [r for records in splits.values() for r in records]
        self.assertEqual(audit['rejected']['duplicate_essay'], 1)
        self.assertEqual(len({r['family'] for r in actual}), 1)
        self.assertEqual(sum(bool(v) for v in splits.values()), 1)
        self.assertNotIn('gpt_advices', actual[0])
        self.assertEqual(prepare(rows), prepare(list(reversed(rows))))

    def test_invalid_scores_rejected(self):
        row = record(1, 'A sufficiently long question for this test', 'word ' * 50)
        row['lexical_resource_band'] = float('nan')
        self.assertEqual(prepare([row])[1]['rejected']['invalid_label'], 1)

    def test_quarantine_does_not_move_other_records_between_splits(self):
        rows = [record(n,'A sufficiently long shared school question',
                       ' '.join(f'word{n}_{i}' for i in range(50))) for n in range(8)]
        before, _ = prepare(rows)
        after, audit = prepare(rows, quarantined_ids=['0'])
        owners = {r['id']: k for k,v in before.items() for r in v}
        self.assertEqual(audit['quarantined_ids'], ['0'])
        for name,records in after.items():
            for row in records:
                self.assertEqual(name,owners[row['id']])

    def test_failures_remain_in_agreement_denominator(self):
        labels = dict(TR=5, CC=6, LR=5, GRA=6)
        metrics = evaluate([labels, labels], [labels, None])
        self.assertEqual(metrics['completion_rate'], .5)
        self.assertEqual(metrics['by_criterion']['TR']['within_half_band_all'], .5)
        self.assertEqual(metrics['macro_mae_valid'], 0)

    def test_stream_logging_omits_sensitive_content(self):
        async def app(scope, receive, send):
            await send({'type': 'http.response.start', 'status': 200, 'headers': []})
            await send({'type': 'http.response.body', 'body': b'private essay', 'more_body': True})
            await send({'type': 'http.response.body', 'body': b'private advice'})

        sent = []
        async def send(message):
            sent.append(message)
        async def receive():
            return {'type': 'http.request', 'body': b'private essay'}
        with self.assertLogs('stepwise.requests') as logs:
            asyncio.run(RequestMetricsMiddleware(app)(
                {'type': 'http', 'method': 'POST', 'path': '/private-user-text',
                 'query_string': b'token=private-token'}, receive, send))
        entry = json.loads(logs.records[0].getMessage())
        self.assertTrue(entry['response_completed'])
        self.assertEqual(entry['status'], 200)
        self.assertEqual(sent[0]['headers'][0][0], b'x-request-id')
        self.assertNotIn('private', logs.output[0])


def test_training_launcher_rejects_incompatible_gpu_machine_before_api(monkeypatch):
    import sys
    import pytest
    from ms3 import launch_pipeline
    monkeypatch.setattr(launch_pipeline, 'api', lambda *args: pytest.fail('Must reject before cloud API'))
    for machine, accelerator in [('a2-highgpu-1g', 'NVIDIA_TESLA_T4'),
                                 ('n1-highmem-4', 'NVIDIA_TESLA_A100')]:
        monkeypatch.setattr(sys, 'argv', ['launch', '--run', 'test-ms3', '--image',
            'registry/trainer@sha256:' + 'a'*64, '--machine-type', machine,
            '--accelerator-type', accelerator])
        with pytest.raises(ValueError, match='A100 requires'):
            launch_pipeline.main()
