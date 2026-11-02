"""Download immutable public Writing9 JSONL sources with verified byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

REPO = 'ndtran0101/writing9-ielts-essays'
REVISION = '07984374ff6dc6738b126dc2b861f5b741ef461a'


def main():
    import requests
    root = Path('runtime/ms3/writing9-diverse-20261102/source')
    root.mkdir(parents=True, exist_ok=True)
    receipt = {'dataset': REPO, 'revision': REVISION, 'files': {},
               'excluded_source_split': 'band9_augmented (synthetic; lacks four criterion scores)'}
    for name in ('README.md', 'data/train.jsonl', 'data/test.jsonl'):
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}'
        target = root/Path(name).name
        if name.endswith('.md'):
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            target.write_bytes(response.content)
        else:
            response = requests.get(url+'?range_part=metadata', headers={'Range': 'bytes=0-0'}, timeout=60)
            response.raise_for_status()
            match = re.fullmatch(r'bytes 0-0/(\d+)', response.headers.get('Content-Range', ''))
            if not match or len(response.content) != 1:
                raise ValueError('Server did not honor size probe')
            size = int(match[1])
            parts = root/(target.name+'.chunks')
            parts.mkdir(exist_ok=True)
            chunk_size = 4*2**20

            def fetch(start):
                end = min(size, start+chunk_size)-1
                dest = parts/str(start)
                if dest.exists() and dest.stat().st_size == end-start+1:
                    return
                for attempt in range(5):
                    try:
                        r = requests.get(url+f'?range_part={start}',
                            headers={'Range': f'bytes={start}-{end}'}, timeout=60)
                        r.raise_for_status()
                        if r.headers.get('Content-Range') != f'bytes {start}-{end}/{size}' or len(r.content) != end-start+1:
                            raise ValueError('Downloaded range differs from request')
                        dest.write_bytes(r.content)
                        return
                    except (requests.RequestException, ValueError):
                        if attempt == 4:
                            raise
                        time.sleep(min(2**attempt, 8))
            with ThreadPoolExecutor(max_workers=4) as pool:
                for i, _ in enumerate(pool.map(fetch, range(0, size, chunk_size)), 1):
                    if i % 8 == 0:
                        print(json.dumps({'event': 'source_download', 'file': name, 'chunks_completed': i}), flush=True)
            with target.with_suffix('.assembling').open('wb') as out:
                for start in range(0, size, chunk_size):
                    out.write((parts/str(start)).read_bytes())
            target.with_suffix('.assembling').replace(target)
            if target.stat().st_size != size:
                raise ValueError('Assembled source size mismatch')
        receipt['files'][name] = {'bytes': target.stat().st_size,
            'sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
        print(json.dumps({'event': 'source_complete', 'file': name, **receipt['files'][name]}), flush=True)
        (root/'source-lock.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
