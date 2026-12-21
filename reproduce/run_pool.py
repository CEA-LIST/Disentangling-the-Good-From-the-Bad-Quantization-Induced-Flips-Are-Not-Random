# Copyright (c) 2026 CEA (Commissariat à l'énergie atomique et aux énergies alternatives)
# Authors: Aymen Bouguerra, Fabio Arnez, Alexandra Gomez-Villa, Chokri Mraidha
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fan out (cell, seed) tasks of a scorer (default score_bank.py) over a worker pool (skip-if-done)."""
import glob, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get('PY', sys.executable)
WORKERS = int(os.environ.get('WORKERS', 28))
THREADS = os.environ.get('THREADS', '4')
SEEDS = [int(s) for s in os.environ.get('SEEDS', '0,1,2').split(',')]
OUT = os.environ.get('OUT', os.path.join(HERE, 'results'))
EXTRA = os.environ.get('EXTRA', '').split()
SCRIPT = os.environ.get('SCRIPT', 'score_bank.py')
MAX_TASKS = int(os.environ.get('MAX_TASKS', 0))      # >0: process at most this many unfinished tasks
cells = []
for pat in sys.argv[1:]:
    cells += sorted(glob.glob(pat))
# largest cells first so the tail of the job is short
cells.sort(key=lambda p: -os.path.getsize(p))
tasks = [(c, s) for s in SEEDS for c in cells]
tasks = [(c, s) for c, s in tasks if not os.path.exists(os.path.join(OUT, f"{os.path.basename(c)[:-4]}__s{s}.json"))]
if MAX_TASKS:
    tasks = tasks[:MAX_TASKS]
env = dict(os.environ, OMP_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS)
t0 = time.time()


def work(task):
    c, s = task
    out = os.path.join(OUT, f"{os.path.basename(c)[:-4]}__s{s}.json")
    if os.path.exists(out):
        return f'skip {out}'
    lock = out + '.lock'
    try:
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) > 3 * 3600:
            os.remove(lock)
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError:
        return f'locked {out}'
    p = subprocess.run([PY, os.path.join(HERE, SCRIPT), c, '--seed', str(s), '--out', OUT] + EXTRA,
                       env=env, capture_output=True, text=True)
    tail = (p.stdout.strip().splitlines() or [''])[-1]
    msg = f'[{time.time() - t0:6.0f}s] rc={p.returncode} {tail}'
    if p.returncode:
        msg += '\n' + p.stderr[-2000:]
    print(msg, flush=True)
    try: os.remove(lock)
    except OSError: pass
    return msg


print(f'{len(tasks)} tasks, {WORKERS} workers x {THREADS} threads', flush=True)
with ThreadPoolExecutor(WORKERS) as ex:
    list(ex.map(work, tasks))
print(f'ALL DONE {time.time() - t0:.0f}s', flush=True)
