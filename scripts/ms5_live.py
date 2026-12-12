"""Verify a private candidate or public gateway without persisting essays or tokens."""
import argparse
import json
from pathlib import Path
from ms3.verify_moe_release import call, digest, feedback_checks, gemini_models, require, verified_score


def verify(base, private):
    checks = {}
    def request(path, data=None):
        result, request_id = call(base, path, data, private=private)
        checks.setdefault(path, []).append(request_id)
        return result

    ready = request('/ready' if private else '/api/ready')
    layer = json.loads(Path('runtime/ms5/calibration.json').read_text())
    model_id = layer['data_sha256'][:12]
    require(ready['milestone'] == 'MS5' and ready['scorer']['calibration'] == model_id
            and ready['points'] == 359, 'Wrong release or index')
    sample = json.loads(Path('data/ms3/demo-request.json').read_text())
    score = request('/api/research-score', sample)
    require(score['calibration'] == model_id, 'Scorer worker did not load calibration')
    scores = verified_score(score)
    feedback = request('/api/feedback/stream', sample)
    models = feedback_checks(feedback, sample['essay'], scores)
    generated = request('/api/model-essay/stream', dict(prompt=sample['prompt'],
                        source_essay=sample['essay'], target_band=7, target_range='6.5-7.5'))
    text = generated['essay']
    final = verified_score(generated['evaluation'])
    history = generated['revision_history']
    require(generated['status'] == 'generated_and_independently_checked'
            and 1 <= len(history) <= 2 and all(r['target_blind'] for r in history)
            and history[-1]['essay_sha256'] == digest(text)
            and history[-1]['scores'] == final
            and 250 <= generated['word_count'] == len(text.split()) <= 450, 'Invalid reference essay')
    require(verified_score(request('/api/research-score', dict(prompt=sample['prompt'], essay=text))) == final,
            'Independent score differs')
    return dict(status='passed', scope='candidate' if private else 'public', calibration=model_id,
                index=ready['index_id'], points=ready['points'], draft=scores, reference=final,
                feedback_models=models, generation_models=gemini_models(generated['generation_calls']),
                commentary_models=feedback_checks(generated['commentary'], text, final),
                target_blind_recheck=True, requests=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate')
    args = parser.parse_args()
    print(json.dumps(verify(args.candidate or 'https://stepwise-one.vercel.app', bool(args.candidate)), indent=2))
