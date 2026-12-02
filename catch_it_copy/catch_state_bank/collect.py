"""Collect raw actual catches; does not execute Basket or query a teacher."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--catch-motion', choices=['throw', 'bounce', 'roll'], required=True)
    p.add_argument('--attempts', type=int, default=300)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261202)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--egl-device-id', type=int, default=0)
    a = p.parse_args()
    if min(a.attempts, a.num_workers) < 1:p.error('Counts must be positive')
    if not a.checkpoint.is_file():p.error('Missing checkpoint')
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    workers = []
    try:
        offset = 0
        for i in range(min(a.attempts, a.num_workers)):
            count = a.attempts // a.num_workers + int(i < a.attempts % a.num_workers)
            folder = a.output / ('shard_%02d' % i)
            folder.mkdir()
            command = [sys.executable, '-m', 'catch_then_basket.bridge_run',
                '--checkpoint', str(a.checkpoint.resolve()), '--output', str(folder/'run'),
                '--save-catch-states', str(folder/'states'), '--catch-only', '--hide-basket',
                '--catch-motion', a.catch_motion, '--object', 'tennis_ball',
                '--episodes', str(count), '--seed', str(a.seed+offset),
                '--device', a.device, '--egl-device-id', str(a.egl_device_id)]
            offset += count
            log = (folder/'collect.log').open('w')
            try:
                proc = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], stdout=log, stderr=subprocess.STDOUT)
            except BaseException:
                log.close()
                raise
            workers.append((proc, log, folder))
            print('Started', i, 'attempts', count, 'log', folder/'collect.log', flush=True)
        failures = []
        for proc, log, folder in workers:
            code = proc.wait()
            log.close()
            if code:failures.append(str(folder/'collect.log'))
        # Metadata/manifest only: no pickle loads or model inference here.
        entries = []
        completed = 0
        for _, _, folder in workers:
            summary = folder/'run'/'summary.json'
            if summary.exists():
                data = json.loads(summary.read_text())
                completed += data['episodes']
                entries.extend(dict(r['catch_state'], seed=r['seed']) for r in data['records'] if r.get('catch_state'))
        manifest = dict(schema='student_real_catch_bank_v1', checkpoint=str(a.checkpoint.resolve()),
            catch_motion=a.catch_motion, object='tennis_ball', requested_attempts=a.attempts,
            completed_attempts=completed, saved_states=len(entries), entries=entries,
            failed_worker_logs=failures, complete=not failures and completed == a.attempts)
        (a.output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps({k:v for k,v in manifest.items() if k!='entries'}, ensure_ascii=False), flush=True)
        if failures:raise RuntimeError('Workers failed: '+', '.join(failures))
        if not entries:raise RuntimeError('No stable catches saved; inspect logs')
    finally:
        for proc, log, _ in workers:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            if not log.closed:log.close()

if __name__ == '__main__':main()
