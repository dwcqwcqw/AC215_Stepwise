"""List exact uncovered backend functions from coverage.py's JSON report."""
import json
from pathlib import Path

report = json.loads(Path('runtime/coverage.json').read_text())
print('# Backend coverage gaps\n')
print('The host Python suite includes every module in services and shared. '
      'Separate Docker, browser and live model checks do not contribute to these counts.\n')
print('| Module | Covered lines | Functions with missed statements |')
print('| --- | ---: | --- |')
for name, item in sorted(report['files'].items()):
    stats = item['summary']
    if not stats['missing_lines']:
        continue
    missing = [f'`{key or "module scope"}`' for key, val in item['functions'].items()
               if val['summary']['missing_lines']]
    print(f"| `{name}` | {stats['covered_lines']}/{stats['num_statements']} | {', '.join(missing)} |")
