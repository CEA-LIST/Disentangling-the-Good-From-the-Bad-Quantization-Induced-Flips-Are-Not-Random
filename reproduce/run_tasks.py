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

"""Run entries of tasks.json: every generation and scoring step behind the result files in results/.
Each entry has a label, its expected outputs, a command, an environment and an estimated run time in seconds.
An entry is skipped when all of its outputs exist.  Commands run from this directory (reproduce/), which bash entries
also reach as $REPRO; `python` inside a command is the interpreter that runs this script.
Usage: python run_tasks.py [--only REGEX] [--list] [--dry-run] [--force]"""
import argparse, json, os, re, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def done(t):
    return all(os.path.exists(os.path.join(HERE, o)) for o in t['outputs'])


def main():
    ap = argparse.ArgumentParser(description='Run entries of tasks.json (skip-if-done).')
    ap.add_argument('--only', help='run only the entries whose label matches this regular expression')
    ap.add_argument('--list', action='store_true', help='list the selected entries with their status, run nothing')
    ap.add_argument('--dry-run', action='store_true', help='print the environment and command of each entry, run nothing')
    ap.add_argument('--force', action='store_true', help='run an entry even when its outputs exist')
    a = ap.parse_args()
    tasks = json.load(open(os.path.join(HERE, 'tasks.json')))
    if a.only:
        tasks = [t for t in tasks if re.search(a.only, t['label'])]
    if a.list:
        for t in tasks:
            print(f"{'done' if done(t) else 'todo'}  {t['est_seconds']:>6}s  {t['label']}")
        todo = [t for t in tasks if not done(t)]
        print(f"{len(tasks)} entries, {len(todo)} to run, ~{sum(t['est_seconds'] for t in todo) / 3600:.1f} h estimated")
        return
    os.environ['REPRO'] = HERE
    os.environ['PATH'] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get('PATH', '')
    failed = []
    for i, t in enumerate(tasks, 1):
        if done(t) and not a.force:
            continue
        env = {k: os.path.expandvars(v) for k, v in t['env'].items()}
        cmd = [sys.executable if k == 0 and c == 'python' else c for k, c in enumerate(t['command'])]
        print(f"[{i}/{len(tasks)}] {t['label']}\n  " + ' '.join(f'{k}={shlex.quote(v)}' for k, v in env.items()) + ' '
              + ' '.join(shlex.quote(c) for c in cmd), flush=True)
        if a.dry_run:
            continue
        for o in t['outputs']:
            os.makedirs(os.path.dirname(os.path.join(HERE, o)) or HERE, exist_ok=True)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=HERE, env={**os.environ, **env})
        ok = rc == 0 and done(t)
        print(f"  {'ok' if ok else 'FAILED (rc=%d)' % rc}  {time.time() - t0:.0f}s", flush=True)
        if not ok:
            failed.append(t['label'])
    if failed:
        print(f'{len(failed)} entries failed:', *failed, sep='\n  ')
        sys.exit(1)


if __name__ == '__main__':
    main()
