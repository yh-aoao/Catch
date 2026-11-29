"""Seen-parameter and held-out-identity Catch benchmark, reported separately."""
import argparse
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tasks',nargs='+',choices=['roll','bounce','throw'],default=['roll','bounce','throw'])
    p.add_argument('--split',choices=['both','seen','unseen'],default='both')
    p.add_argument('--unseen-set',choices=['real_v3','real_v2','legacy_v1'],default='real_v3',
                   help='Real object identities; legacy_v1 is only for reproducing the old synthetic-ball experiment')
    p.add_argument('--seeds',nargs=5,type=int,default=[51000,52000,53000,54000,55000],
                   help='Independent evaluation seeds, distinct from the earlier 41000..45000 report')
    p.add_argument('--episodes-per-seed',type=int,default=100)
    p.add_argument('--instances',type=int,default=4)
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--roll-checkpoint',type=Path,default=ROOT.parent/'11-22/roll_catch_best_reward_403.15.pth')
    p.add_argument('--bounce-checkpoint',type=Path,default=ROOT.parent/'11-23/bounce_catch_best_reward_16.15.pth')
    p.add_argument('--throw-checkpoint',type=Path,default=ROOT.parent/'11-19/throw_catch_best_reward_515.51.pth')
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if len(set(a.tasks))!=len(a.tasks) or len(set(a.seeds))!=5 or any(s<0 or s+a.episodes_per_seed>=2**32 for s in a.seeds):
        p.error('Use unique tasks and five distinct valid seeds')
    if min(a.episodes_per_seed,a.instances,a.jobs)<1 or a.episodes_per_seed%a.instances:
        p.error('Use positive counts and episodes-per-seed divisible by instances')
    for task in a.tasks:
        path=getattr(a,task+'_checkpoint').resolve()
        if not path.is_file():p.error('Missing checkpoint: '+str(path))
    if a.split in ('both','unseen'):
        assets=set()
        if 'roll' in a.tasks:assets.update(('peach','pear','chips_can') + (() if a.unseen_set=='real_v3' else ('tuna_fish_can',)))
        if 'throw' in a.tasks:assets.update(('tennis_ball','apple','tomato_soup_can') + (() if a.unseen_set=='real_v3' else ('banana',)))
        if 'bounce' in a.tasks and a.unseen_set!='real_v3':
            assets.add('softball')
            if a.unseen_set=='real_v2':assets.add('mini_soccer_ball')
        missing=[name for name in sorted(assets) if not (ROOT/'assets/ycb'/(name+'.xml')).is_file()]
        if missing:p.error('Missing assets/ycb resources: '+', '.join(missing)+
            '. Copy the asset directories and XML files from the local project before evaluating.')
    output=(a.output or ROOT/'evaluation_results'/datetime.now().strftime('catch_generalization_%Y%m%d_%H%M%S_%f')).resolve()
    splits=['seen','unseen'] if a.split=='both' else [a.split]
    if not a.dry_run:
        if output.exists() and not a.resume:p.error('Output exists; use --resume or select a new output')
        output.mkdir(parents=True,exist_ok=True)
        request=dict(tasks=a.tasks,splits=splits,seeds=a.seeds,episodes_per_seed=a.episodes_per_seed,unseen_set=a.unseen_set,
                     instances=a.instances,checkpoints={task:dict(
                         path=str(getattr(a,task+'_checkpoint').resolve()),
                         sha256=hashlib.sha256(getattr(a,task+'_checkpoint').read_bytes()).hexdigest()) for task in a.tasks})
        if a.resume:
            if not (output/'request.json').is_file() or json.loads((output/'request.json').read_text())!=request:
                p.error('Resume requires the original splits/tasks/seeds/models and counts')
        else:(output/'request.json').write_text(json.dumps(request,indent=2))
    for split in splits:
        cmd=[sys.executable,str(ROOT/'scripts/evaluate_four_tasks_multiseed.py'),
             '--tasks']+a.tasks+['--split',split,'--unseen-set',a.unseen_set,'--seeds']+list(map(str,a.seeds))+[
             '--episodes-per-seed',str(a.episodes_per_seed),'--instances',str(a.instances),
             '--jobs',str(a.jobs),'--output',str(output/split)]
        for task in a.tasks:cmd+=['--'+task+'-checkpoint',str(getattr(a,task+'_checkpoint').resolve())]
        if a.dry_run:cmd+=['--dry-run']
        elif a.resume and (output/split).exists():cmd+=['--resume']
        print('[generalization]',split,flush=True)
        subprocess.run(cmd,cwd=ROOT,check=True)
    if a.dry_run:return
    rows=[];per_seed=[]
    for split in splits:
        assert (output/split/'COMPLETE').is_file()
        rows.extend(dict(split=split,**r) for r in json.loads((output/split/'summary.json').read_text()))
        per_seed.extend(dict(split=split,**r) for r in json.loads((output/split/'per_seed.json').read_text()))
    for row in rows:
        rates=[r['success_rate'] for r in per_seed if (r['split'],r['task'],r['target'])==
               (row['split'],row['task'],row['target'])]
        assert len(rates)==5
        row['seed_rate_std']=statistics.stdev(rates)
    (output/'per_seed.json').write_text(json.dumps(per_seed,indent=2))
    with (output/'per_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['split','task','target','seed','successes','episodes','success_rate'])
        w.writeheader();w.writerows(per_seed)
    (output/'summary.json').write_text(json.dumps(rows,indent=2))
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['split','task','target','seeds_completed','successes','episodes','success_rate','seed_rate_std'])
        w.writeheader();w.writerows(rows)
    lines=['# Catch generalization','',
        'Seen parameters and unseen identities are separate tests; no combined score.',
        ('Real-object identity split: YCB scans plus a standard-size table-tennis ball; contact properties remain simulation priors.'
         if a.unseen_set in ('real_v2','real_v3') else 'Legacy synthetic-ball split: rubber/inflatable balls have no measured specimen correspondence.'),
        'Throw keeps its original timeout criterion.',
        'Physical parameters are sampled once per instance; four instances per seed by default. Launches vary per episode.', '',
        '|Split|Task|Target|Successes|Rate|Seed sample SD|','|---|---|---|---:|---:|---:|']
    for r in rows:lines.append('|{split}|{task}|{target}|{successes}/{episodes}|{success_rate:.1%}|{seed_rate_std:.1%}|'.format(**r))
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (output/'COMPLETE').write_text('All requested splits completed\n')
    print('Complete:',output/'REPORT.md',flush=True)


if __name__=='__main__':main()
