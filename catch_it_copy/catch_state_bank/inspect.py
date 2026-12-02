"""Inspect trusted local state files, optionally verify exact physics restoration."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .state import load, restore_physics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--verify-physics', action='store_true', help='Reconstruct saved MuJoCo states without stepping')
    a = p.parse_args()
    paths = sorted(a.bank.rglob('state_*.pkl'))
    counts = Counter()
    verified = 0
    for path in paths:
        s = load(path)
        meta = s['metadata']
        counts[meta['catch_motion']] += 1
        if meta['capture_stage'] != 'raw_catch_before_handoff':raise ValueError('Unexpected capture stage')
        if meta['object'] != 'tennis_ball':raise ValueError('Unexpected object')
        if meta['catch_motion'] == 'roll' and meta['table_contact']:raise ValueError('Table-supported Roll snapshot')
        if a.verify_physics:
            restore_physics(s)
            verified += 1
    print(json.dumps(dict(states=len(paths), by_motion=dict(counts), physics_verified=verified), indent=2))
    if not paths:raise SystemExit('No state snapshots found')

if __name__ == '__main__':main()
