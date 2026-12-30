"""Run the complete unittest module set with fresh Qt state for every module.

Closed Qt test windows and application event filters otherwise remain alive
across modules and make repeated global stylesheet setup increasingly costly.
This changes test process lifetime, not test selection or application behavior.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'workspaces/v1-module-tests'


def run_module(path):
    module = 'tests.'+path.stem
    env = dict(os.environ, PYTHONPATH=str(ROOT/'src'), QT_QPA_PLATFORM='offscreen',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    started = time.perf_counter()
    result = subprocess.run([sys.executable, '-m', 'unittest', module, '-q'],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=240)
    output = result.stdout.decode('utf-8', errors='replace')
    (OUTPUT/(path.stem+'.log')).write_text(output, encoding='utf-8')
    count = re.search(r'Ran (\d+) tests? in', output)
    return dict(module=module, returncode=result.returncode, tests=int(count[1]) if count else 0,
                seconds=round(time.perf_counter()-started, 3))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = []
    modules = sorted((ROOT/'tests').glob('test*.py'))
    with ThreadPoolExecutor(max_workers=3) as executor:
        jobs = {executor.submit(run_module, path): path for path in modules}
        for job in as_completed(jobs):
            try:
                item = job.result()
            except Exception as error:
                item = dict(module='tests.'+jobs[job].stem, returncode=-1, tests=0, error=str(error))
            results.append(item)
            print(json.dumps(item), flush=True)
    report = dict(success=all(r['returncode'] == 0 for r in results),
                  modules=len(results), tests=sum(r['tests'] for r in results),
                  seconds=round(time.perf_counter()-started, 3),
                  execution='same unittest modules; fresh process per module; max 3 processes',
                  results=sorted(results, key=lambda r: r['module']))
    (OUTPUT/'RESULTS.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'results'}, indent=2))
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
