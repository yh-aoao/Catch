"""Replay identical Catch episodes for student/native-teacher/throw-head diagnosis."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .paired_audit import compare_records

BRANCHES=('student','teacher-auto','teacher-throw')

def summarize(output):
    branches={}
    for branch in BRANCHES:
        path=output/branch/'summary.json'
        if not path.is_file():raise FileNotFoundError('Missing branch output: '+str(path))
        data=json.loads(path.read_text())
        if data.get('basket_controller')!=branch:raise ValueError('Branch label mismatch')
        branches[branch]=data
    reference=branches['student']
    for branch,data in branches.items():
        for key in ('checkpoint_sha256','teacher_sha256','seed','catch_motion','object','basket_seconds','release_criteria'):
            if data.get(key)!=reference.get(key):raise ValueError('Comparison settings differ: '+key)
        if data['episodes']!=reference['episodes']:raise ValueError('Branch episode counts differ')
    result=compare_records({k:v['records'] for k,v in branches.items()})
    result['settings']={k:reference[k] for k in ('checkpoint_sha256','teacher_sha256','seed','catch_motion','object','basket_seconds','release_criteria')}
    result['branch_totals']={name:dict(episodes=v['episodes'],stable_catches=v['stable_catches'],active_releases=v['active_releases']) for name,v in branches.items()}
    result['protocol']='Deterministic replay; only exact matching handoff state/controller/delay/RNG fingerprints are paired. Teacher has privileged ball/goal observations. teacher-throw forces action-head routing, not physics.'
    (output/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','settings')},ensure_ascii=False,indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--teacher-checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=20)
    p.add_argument('--seed',type=int,default=20261130)
    p.add_argument('--catch-motion',choices=['throw','bounce'],default='throw')
    p.add_argument('--basket-seconds',type=float,default=60.)
    p.add_argument('--device',default='cuda:0');p.add_argument('--egl-device-id',type=int,default=0)
    p.add_argument('--viewer',action='store_true')
    p.add_argument('--summarize-only',action='store_true')
    a=p.parse_args()
    if a.summarize_only:summarize(a.output);return
    if a.episodes<1:p.error('--episodes must be positive')
    for key in ('checkpoint','teacher_checkpoint'):
        path=getattr(a,key)
        if path is None or not path.is_file():p.error('--'+key.replace('_','-')+' must name an existing file')
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    for branch in BRANCHES:
        command=[sys.executable,'-m','catch_then_basket.bridge_run',
            '--checkpoint',str(a.checkpoint.resolve()),'--teacher-checkpoint',str(a.teacher_checkpoint.resolve()),
            '--output',str(a.output/branch),'--basket-controller',branch,
            '--catch-motion',a.catch_motion,'--object','tennis_ball','--basket-after-catch','--release-anywhere',
            '--basket-seconds',str(a.basket_seconds),'--episodes',str(a.episodes),'--seed',str(a.seed),
            '--device',a.device,'--egl-device-id',str(a.egl_device_id)]
        if a.viewer:command.append('--viewer')
        print('Running branch:',branch,'log:',a.output/(branch+'.log'),flush=True)
        with (a.output/(branch+'.log')).open('w') as log:
            status=subprocess.run(command,cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT)
        if status.returncode:raise RuntimeError('{} failed (exit {}); inspect {}'.format(branch,status.returncode,a.output/(branch+'.log')))
    summarize(a.output)

if __name__=='__main__':main()
