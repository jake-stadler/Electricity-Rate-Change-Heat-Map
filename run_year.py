"""Run the pipeline notebooks for one EIA data year, keeping Windows awake.

Usage (from the project folder, with the data-center-project env's python):
    python run_year.py 2021 LOGFILE [FIRST_NOTEBOOK]

Sets EIA_YEAR and the env's PATH folders for the child processes only (nothing persistent), executes each
notebook with no cell time limit as a copy in runs/<year>/ (the notebooks in the repo keep their saved outputs),
and stops at the first failure. 07a (2021 only) covers two years and is executed in place.
Notebook 07 is never run: it is the 2020 check. Notebooks 01 and 02 must run first for a new year (02 reads 01's output).
"""
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

year, log_path = sys.argv[1], Path(sys.argv[2])
start = sys.argv[3] if len(sys.argv) > 3 else None     # optional: first notebook to run (earlier ones are skipped)
ENV = Path.home() / 'miniconda3' / 'envs' / 'data-center-project'
PY = str(ENV / 'python.exe')
NOTEBOOKS = ['01_census_ingest.ipynb', '02_county_customer_factors.ipynb', '03_ipf_county_utility_flows.ipynb', '04_territory_polygon_check.ipynb',
             '05_ipf_polygon_seed.ipynb', '06_split_state_rates.ipynb', '08_county_rate_map.ipynb']
IN_PLACE = ['07a_ca_cca_check_2021.ipynb'] if year == '2021' else []
if start:
    NOTEBOOKS = NOTEBOOKS[NOTEBOOKS.index(start):]

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)   # no sleep while this runs; no power setting changed

env = dict(os.environ)
env['EIA_YEAR'] = year
env['PATH'] = os.pathsep.join([str(ENV), str(ENV / 'Library' / 'mingw-w64' / 'bin'), str(ENV / 'Library' / 'usr' / 'bin'),
                               str(ENV / 'Library' / 'bin'), str(ENV / 'Scripts'), env['PATH']])
out_dir = Path('runs') / year
out_dir.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


log(f'start: EIA_YEAR={year}, keep-awake on, notebooks {NOTEBOOKS + IN_PLACE}')
for nb in NOTEBOOKS + IN_PLACE:
    cmd = [PY, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--ExecutePreprocessor.timeout=-1']
    cmd += ['--inplace'] if nb in IN_PLACE else ['--output-dir', str(out_dir)]
    t0 = time.time()
    log(f'running {nb}')
    r = subprocess.run(cmd + [nb], env=env, capture_output=True, text=True)
    mins = (time.time() - t0) / 60
    if r.returncode != 0:
        log(f'FAILED {nb} after {mins:.1f} min (exit {r.returncode}). Last output:\n' + (r.stderr or r.stdout)[-3000:])
        sys.exit(1)
    log(f'done {nb} in {mins:.1f} min')
log('all notebooks finished')
