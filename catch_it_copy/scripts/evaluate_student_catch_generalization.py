"""Visual Bridge student unseen Catch evaluation; no teachers or training required."""
import argparse
import copy
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TARGETS={'throw':['tennis_ball','apple','tomato_soup_can'],
         'roll':['peach','pear','chips_can'],
         'bounce':['table_tennis_ball','padel_ball']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=list(TARGETS),default=list(TARGETS))
    p.add_argument('--objects',nargs='+',help='Target subset; requires exactly one task')
    p.add_argument('--seeds',nargs='+',type=int,default=[51000,52000,53000,54000,55000])
    p.add_argument('--episodes-per-seed',type=int,default=100,help='Completed episodes per target per seed')
    p.add_argument('--instances',type=int,default=4,help='Parallel camera environments; targets and seeds run sequentially')
    p.add_argument('--device',default='cpu',help='Student inference device, e.g. cuda:0')
    p.add_argument('--egl-device-id',type=int,default=0)
    p.add_argument('--physics',choices=['fixed','dr'],default='dr',help='Roll creation DR; Bounce fixed reference values by default; see --bounce-physics')
    p.add_argument('--bounce-physics',choices=['fixed','dr'],default='fixed')
    p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if min(a.episodes_per_seed,a.instances)<1 or a.egl_device_id<0:p.error('Episodes and instances must be positive; EGL device ID must be nonnegative')
    if len(set(a.seeds))!=len(a.seeds) or any(s<0 or s>2**31 for s in a.seeds) or len(set(a.tasks))!=len(a.tasks):p.error('Use distinct valid seeds and tasks')
    targets=copy.deepcopy(TARGETS)
    if a.objects:
        if len(a.tasks)!=1 or len(set(a.objects))!=len(a.objects) or set(a.objects)-set(targets[a.tasks[0]]):p.error('--objects requires one task and distinct valid target names')
        targets[a.tasks[0]]=a.objects
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'1')
    os.environ['MUJOCO_GL']='egl';os.environ['MUJOCO_EGL_DEVICE_ID']=str(a.egl_device_id)
    import torch
    from distillation_visual_bridge.core import Student,SCHEMA
    from distillation_visual_bridge.run import evaluate,seed_all
    from distillation.core import ActionAdapter
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if saved.get('schema')!=SCHEMA:raise ValueError('Expected visual Bridge checkpoint schema '+SCHEMA)
    c=copy.deepcopy(saved['config']);c['device']=a.device
    c['vision']['gl_backend']='egl';c['render_devices']=[a.egl_device_id];c.pop('render_task_devices',None)
    c['eval_num_envs']=a.instances;c['eval_episodes_per_object']=a.episodes_per_seed
    c['num_envs_per_task']=max(a.instances,8)
    catalogs={'roll':ROOT/'ycb_objects/calibration_data/object_benchmark_generalization_real_v3.json',
              'bounce':ROOT/'ycb_objects/calibration_data/object_benchmark_bounce_tt_padel_reference_v1.json'}
    for task in a.tasks:
        cfg=c['tasks'][task];cfg['objects']=targets[task];cfg['env_factory']='scripts.student_generalization_factory:make_catch'
        if task in catalogs:
            cfg['env_kwargs']['benchmark_catalog']=str(catalogs[task])
            mode=a.bounce_physics if task=='bounce' else a.physics
            cfg['env_kwargs']['benchmark_options']={'domain_randomization':'physical_dr_v1' if mode=='dr' else 'off'}
    # All learned weights and normalizers load strictly; only test identities/runtime differ.
    torch.set_num_threads(1);student=Student(c).to(a.device);student.load_state_dict(saved['student'],strict=True)
    paths=[Path(__file__).resolve(),ROOT/'scripts/student_generalization_factory.py']+list(catalogs.values())
    for folder in ('distillation_visual_bridge','distillation_visual_aux','distillation_four_task_future','ycb_objects','gym_dcmm'):
        paths.extend((ROOT/folder).rglob('*.py'))
    hashes={str(f.resolve().relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    request={'checkpoint':str(a.checkpoint.resolve()),'sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
             'iteration':saved.get('iteration'),'tasks':a.tasks,'targets':{t:targets[t] for t in a.tasks},
             'seeds':a.seeds,'episodes_per_target_per_seed':a.episodes_per_seed,'instances':a.instances,
             'roll_physics':a.physics,'bounce_physics':a.bounce_physics,
             'throw_physics':'creation size/mass DR and original damping range',
             'source_sha256':hashes,'config':c}
    total=sum(len(targets[t]) for t in a.tasks)*len(a.seeds)*a.episodes_per_seed
    print('Targets:',request['targets'],'counted episodes:',total,flush=True)
    if a.dry_run:return
    out=(a.output or ROOT/'evaluation_results'/datetime.now().strftime('student_catch_generalization_%Y%m%d_%H%M%S')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'request.json').write_text(json.dumps(request,indent=2))
    adapters={t:ActionAdapter(cfg) for t,cfg in c['tasks'].items()};all_results=[]
    for seed in a.seeds:
        c['evaluation_seed']=seed;seed_all(seed)
        folder=out/('seed_'+str(seed));folder.mkdir()
        result=evaluate(c,adapters,student,folder/'student_evaluation.json',tasks=a.tasks)
        all_results.append(result)
    rows=[]
    for task in a.tasks:
        for target in targets[task]:
            items=[r[task]['objects'][target] for r in all_results]
            n=sum(v['episodes'] for v in items);k=sum(v['successes'] for v in items)
            rows.append(dict(task=task,target=target,successes=k,episodes=n,success_rate=k/n,
                             seed_rate_std=statistics.stdev(v['success_rate'] for v in items) if len(items)>1 else None))
    (out/'summary.json').write_text(json.dumps(rows,indent=2))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# Student unseen Catch evaluation','','Roll and Throw use creation DR; Bounce uses '+a.bounce_physics+' reference parameters.',
           'Original task success criteria and visual recurrent student inference are preserved. No teacher inference.',
           'Seed protocol is the existing visual student evaluator; it is not the teacher evaluator episode-seed protocol.','',
           '|Task|Target|Success|Rate|','|---|---|---:|---:|']
    for r in rows:lines.append('|{task}|{target}|{successes}/{episodes}|{success_rate:.1%}|'.format(**r))
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n');(out/'COMPLETE').write_text('All requested seeds/targets completed\n')
    print('Complete:',out/'REPORT.md',flush=True)

if __name__=='__main__':main()
