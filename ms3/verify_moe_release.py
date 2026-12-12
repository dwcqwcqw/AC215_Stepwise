"""Deploy to a private tag and verify the real NDJSON product flow before any cutover."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import time
import urllib.request

from ms3.release import REGION, SERVICE, cli, describe, iam_bindings, traffic

ROOT = Path.home()
CHECKPOINT = '9a0348f147fe4fce580bcbb38bafc282f820c11affbf24e27da520a17582b77f'
TAG = 'ms3-moe4096'
PUBLIC = 'https://stepwise-one.vercel.app'
CRITERIA = ('TR', 'CC', 'LR', 'GRA')
PREVIEW = ROOT / 'stepwise-moe-preview-evidence.json'
LIVE = ROOT / 'stepwise-moe-live-evidence.json'


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def call(base, path, payload=None, private=False):
    headers = {'Content-Type': 'application/json'}
    if private:
        token = subprocess.check_output(['gcloud', 'auth', 'print-identity-token'], text=True).strip()
        headers['Authorization'] = 'Bearer ' + token
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode() if payload is not None else None,
                                 headers=headers)
    with urllib.request.urlopen(req, timeout=270) as response:
        request_id = response.headers.get('X-Request-ID')
        require(request_id, 'Missing Cloud Run request ID')
        if not path.endswith('/stream'):
            return json.load(response), request_id
        require('ndjson' in response.headers.get('Content-Type', ''), 'Expected NDJSON response')
        for line in response:
            event = json.loads(line)
            if event['type'] == 'error':
                raise RuntimeError(f"{path}: {event['detail']}")
            if event['type'] == 'result':
                return event['result'], request_id
        raise RuntimeError('No final result from ' + path)


def verified_score(receipt):
    require(receipt.get('mode') == 'modernbert_moe_finetuned' and
            receipt.get('checkpoint_sha256') == CHECKPOINT and receipt.get('training_run_id') == 'z6r59g8o' and
            receipt.get('target_blind') is True and receipt.get('actual_encoder_finetune_selected') is True,
            'Wrong scorer, checkpoint or target visibility')
    scores = receipt['scores']
    require(set(scores) == set(CRITERIA) and all(type(v) in (int, float) and 0 <= v <= 9 and
            v * 2 == round(v * 2) for v in scores.values()), 'Invalid criterion scores')
    return scores


def gemini_models(calls):
    require(calls and all(c['provider'] == 'Google Vertex AI' and
                         c['model'].startswith('gemini-') and c.get('response_id') for c in calls),
            'Missing Gemini response provenance')
    return sorted({c['model_version'] for c in calls})


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def feedback_checks(result, essay, scores):
    require(result['essay_sha256'] == digest(essay) and verified_score(result['scoring']) == scores,
            'Feedback is not tied to the expected essay and scores')
    cards = result['criteria']
    require({c['criterion']: c['score'] for c in cards} == scores and len(cards) == 4,
            'Gemini feedback altered the numeric scores')
    require(all(c['essay_quote'] in essay and c['example']['before'] in essay and c['example']['after'] and
                c['standard_references']['observation']['source_url'].startswith('https://') and c['rubric'] and
                c['subcriteria'] for c in cards), 'Missing original essay evidence or official rubric citations')
    return gemini_models(result['model_calls'])


def flow(base, private=False):
    path = '/ready' if private else '/api/ready'
    for attempt in range(6):
        try:
            ready, ready_id = call(base, path, private=private)
            require(ready['points'] == 359 and ready['scorer']['scorer_format'] == 'modernbert-moe-v1',
                    'The rubric or selected scorer is not ready')
            break
        except (OSError, RuntimeError, KeyError):
            if attempt == 5:
                raise
            time.sleep(5)
    sample = json.loads(Path('data/ms3/demo-request.json').read_text())
    print('PASS readiness: ModernBERT MoE; 359 official rubric chunks', flush=True)
    raw, score_id = call(base, '/api/research-score', sample, private)
    scores = verified_score(raw)
    report, feedback_id = call(base, '/api/feedback/stream', sample, private)
    feedback_models = feedback_checks(report, sample['essay'], scores)
    print(f'PASS original four scores {scores}; Gemini feedback and official rubric', flush=True)
    result, generation_id = call(base, '/api/model-essay/stream',
        {'prompt': sample['prompt'], 'source_essay': sample['essay'], 'target_band': 9}, private)
    require(result['status'] == 'generated_and_independently_checked' and
            result['requirements']['target_band'] == 9 and result['generation_context_ids'],
            'Missing independent generation result or rubric')
    history = result['revision_history']
    print('Observed draft checks:', [{k: h[k] for k in ('iteration', 'scores', 'differences',
          'target_blind', 'essay_sha256')} for h in history], flush=True)
    require(len(history) == 2 and len({h['essay_sha256'] for h in history}) == 2 and
            all(h['iteration'] == i and h['target_blind'] is True and set(h['scores']) == set(CRITERIA)
                for i, h in enumerate(history)) and
            any(abs(d) > .5 for d in history[0]['differences'].values()), 'MoE-guided revision was not exercised')
    last = verified_score(result['evaluation'])
    text = result['essay']
    require(history[-1]['essay_sha256'] == digest(text) and history[-1]['scores'] == last and
            250 <= result['word_count'] == len(text.split()) <= 450, 'Returned draft and final scores are inconsistent')
    generation_models = gemini_models(result['generation_calls'])
    final_feedback_models = feedback_checks(result['commentary'], text, last)
    check, audit_id = call(base, '/api/research-score', {'prompt': sample['prompt'], 'essay': text}, private)
    require(verified_score(check) == last, 'Independent final rescore differs')
    print(f'PASS Gemini draft + revision; final MoE scores {last} reproduced with no target', flush=True)
    return {'original_scores': scores, 'reference_target_band': 9, 'reference_word_count': result['word_count'],
            'first_draft_scores': history[0]['scores'], 'final_scores': last, 'final_essay_sha256': digest(text),
            'drafts': 2, 'target_blind_rescore_matches': True, 'rubric_points': 359,
            'gemini_feedback_versions': feedback_models, 'gemini_generation_versions': generation_models,
            'gemini_final_feedback_versions': final_feedback_models,
            'request_ids': dict(ready=ready_id, score=score_id, feedback=feedback_id, generation=generation_id,
                                audit=audit_id)}


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    preview = commands.add_parser('preview')
    preview.add_argument('build')
    preview.add_argument('image')
    preview.add_argument('--reuse-revision')
    commands.add_parser('promote')
    args = parser.parse_args()
    if args.command == 'preview':
        until = time.monotonic() + 1500
        while time.monotonic() < until:
            build = json.loads(cli('builds', 'describe', args.build, '--region=' + REGION, '--format=json'))
            status = build['status']
            print('Cloud Build:', status, flush=True)
            if status == 'SUCCESS':
                break
            require(status in {'QUEUED', 'WORKING', 'PENDING', 'STATUS_UNKNOWN'}, f'Cloud Build ended: {status}')
            time.sleep(25)
        else:
            raise RuntimeError('Cloud Build did not finish before deadline')
        image = args.image.rsplit(':', 1)[0] + '@' + build['results']['images'][0]['digest']
        before, iam = traffic(describe()), iam_bindings()
        require(len(before) == 1 and before[0][1] == 100, 'Unexpected current traffic split')
        if not args.reuse_revision:
            cli('run', 'deploy', SERVICE, '--region=' + REGION, '--image=' + image, '--cpu=4', '--memory=8Gi',
                '--concurrency=1', '--timeout=300', '--min-instances=0', '--max-instances=1',
                '--no-traffic', '--tag=' + TAG, '--format=json')
        deployed = describe()
        require(traffic(deployed) == before and iam_bindings() == iam, 'Traffic or IAM changed during preview deploy')
        tagged = next(t for t in deployed['status']['traffic'] if t.get('tag') == TAG)
        if args.reuse_revision:
            revision = json.loads(cli('run', 'revisions', 'describe', args.reuse_revision,
                                     '--region=' + REGION, '--format=json'))
            require(tagged['revisionName'] == args.reuse_revision and tagged['revisionName'] != before[0][0]
                    and revision['status']['imageDigest'] == image, 'Reused preview does not match expected digest')
        print('No-traffic preview:', tagged['revisionName'], '; production remains:', before[0][0], flush=True)
        evidence = flow(tagged['url'], private=True)
        require(traffic(describe()) == before and iam_bindings() == iam, 'Traffic or IAM changed during preview check')
        PREVIEW.write_text(json.dumps(dict(preview=evidence, previous_revision=before[0][0],
            revision=tagged['revisionName'], image=image, build=args.build, checkpoint_sha256=CHECKPOINT,
            training_run_id='z6r59g8o', checked_at=now(), private_iam_unchanged=True), indent=2) + '\n')
        print('PREVIEW PASSED; production traffic unchanged', flush=True)
        return
    evidence = json.loads(PREVIEW.read_text())
    revision, previous = evidence['revision'], evidence['previous_revision']
    state, iam = describe(), iam_bindings()
    require(traffic(state) == [(previous, 100)] and any(
        t.get('tag') == TAG and t.get('revisionName') == revision for t in state['status']['traffic']),
        'Live traffic or preview identity changed after verification')
    def switch(target):
        cli('run', 'services', 'update-traffic', SERVICE, '--region=' + REGION,
            '--to-revisions=' + target + '=100', '--format=json')
    try:
        switch(revision)
        require(traffic(describe()) == [(revision, 100)], 'Traffic switch could not be verified')
        print('Traffic now 100%:', revision, flush=True)
        live = flow(PUBLIC)
        require(traffic(describe()) == [(revision, 100)] and iam_bindings() == iam,
                'Live traffic or IAM changed during check')
    except Exception:
        if traffic(describe()) == [(revision, 100)]:
            switch(previous)
            require(traffic(describe()) == [(previous, 100)], 'Rollback was not verified')
            print('Restored 100% to', previous, flush=True)
        raise
    LIVE.write_text(json.dumps({**evidence, 'production': live, 'production_percent': 100,
                                'public_url': PUBLIC, 'promoted_and_verified_at': now()}, indent=2) + '\n')
    print('PRODUCTION PASSED; 100% on', revision, flush=True)


if __name__ == '__main__':
    main()
