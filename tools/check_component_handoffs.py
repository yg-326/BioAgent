"""One offline contract-test entry. Production schemas/functions remain authoritative.

Default: expose known gaps as failures. --allow-known-gaps keeps strict xfail labels
for triage, never turning setup/runtime errors into expected assertion failures.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
GROUPS = json.loads((ROOT / 'tests/component_handoffs.json').read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--boundary', action='append', choices=tuple(GROUPS))
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--allow-known-gaps', action='store_true')
    parser.add_argument('--artifacts', type=Path, default=ROOT / '.handoff-tests')
    args = parser.parse_args()
    selected = args.boundary or list(GROUPS)
    # The cross-boundary mutation tests always run, including with a single group.
    files = list(dict.fromkeys(['tests/test_component_handoffs.py',
                               *(name for key in selected for name in GROUPS[key])]))
    for name in files:
        resolved = (ROOT / name).resolve()
        if not resolved.is_relative_to(ROOT) or not resolved.is_file() or resolved.suffix != '.py':
            parser.error(f'Invalid repository test reference: {name}')
    if args.list:
        print(json.dumps({'boundaries': selected, 'tests': files}, ensure_ascii=False, indent=2))
        return 0
    output = args.artifacts.resolve()
    output.mkdir(parents=True, exist_ok=True)
    identifier = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8]
    command = [sys.executable, '-m', 'pytest', '-p', 'run_control', *files, '-q', '--tb=short',
               '--junitxml', str(output / (identifier + '.xml')), '--basetemp', str(output / ('tmp-' + identifier))]
    if not args.allow_known_gaps:
        command.append('--runxfail')
    env = {**os.environ, 'PYTHONPATH': str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')}
    (output / (identifier + '-invocation.json')).write_text(
        json.dumps({'boundaries': selected, 'command': command, 'known_gaps_exposed': not args.allow_known_gaps},
                   ensure_ascii=False, indent=2), encoding='utf-8')
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
