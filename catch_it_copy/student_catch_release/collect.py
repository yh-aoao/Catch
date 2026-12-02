"""Collect Basket teacher labels only after the current student really catches a ball."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--teacher-checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--attempts',type=int,default=300);p.add_argument('--num-workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=20261201);p.add_argument('--device',default='cuda:0');p.add_argument('--egl-device-id',type=int,default=0)
    p.add_argument('--basket-seconds',type=float,default=60.)
    p.add_argument('--catch-motion',choices=['throw','bounce','roll'],default='throw')
    p.add_argument('--teacher-mode',choices=['auto','throw'],default='auto',help='auto: complete native carry/navigation/throw teacher; throw: legacy forced throw head')
    p.add_argument('--rollin',choices=['teacher','student'],default='teacher')
    p.add_argument('--keep-failed-student-labels',action='store_true')
    a=p.parse_args()
    if a.attempts<1 or a.num_workers<1:p.error('Counts must be positive')
    for path in (a.checkpoint,a.teacher_checkpoint):
        if not path.is_file():p.error('Missing checkpoint: '+str(path))
    if a.keep_failed_student_labels and a.rollin!='student':p.error('Failed labels are student-rollin only')
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    workers=[]
    try:
        for i in range(min(a.num_workers,a.attempts)):
            count=a.attempts//a.num_workers+int(i<a.attempts%a.num_workers)
            folder=a.output/('shard_%02d'%i);folder.mkdir()
            command=[sys.executable,'-m','catch_then_basket.bridge_run',
                '--checkpoint',str(a.checkpoint.resolve()),'--teacher-checkpoint',str(a.teacher_checkpoint.resolve()),
                '--output',str(folder/'run'),'--save-basket-data',str(folder/'demos'),
                '--basket-controller',('teacher-'+a.teacher_mode) if a.rollin=='teacher' else 'student',
                '--label-teacher-head',a.teacher_mode,
                '--episodes',str(count),'--seed',str(a.seed+i*100003),'--catch-motion',a.catch_motion,
                '--object','tennis_ball','--basket-after-catch',
                '--basket-seconds',str(a.basket_seconds),'--device',a.device,'--egl-device-id',str(a.egl_device_id)]
            if a.teacher_mode=='throw':command.append('--release-anywhere')
            if a.keep_failed_student_labels:command.append('--keep-failed-student-labels')
            log=(folder/'collect.log').open('w')
            try:process=subprocess.Popen(command,cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT)
            except BaseException:log.close();raise
            workers.append((process,log,folder))
            print('Started',i,'attempts',count,'log',folder/'collect.log',flush=True)
        failed=[]
        for process,log,folder in workers:
            status=process.wait();log.close()
            if status:failed.append(str(folder/'collect.log'))
        if failed:raise RuntimeError('Collection workers failed; inspect '+', '.join(failed))
        files=list(a.output.rglob('demo_*.npz'))
        print('Saved complete labeled trajectories:',len(files),'in',a.output,flush=True)
        if not files:raise RuntimeError('No successful demonstrations; inspect collection summaries before training')
    finally:
        for process,log,_ in workers:
            if process.poll() is None:process.terminate();process.wait()
            if not log.closed:log.close()

if __name__=='__main__':main()
