import json,pathlib,collections,numpy as np
root=pathlib.Path(__file__).resolve().parent
p=root.parent/'bridge_full_4000_control_diagnosis_20261129'
summary={}
for f in sorted(p.glob('*_episodes.json')):
 mode=f.name[:-len('_episodes.json')];episodes=json.loads(f.read_text());traces=[]
 for ep in episodes:
  a=[json.loads(x) for x in (p/('{}_{:03d}.jsonl'.format(mode,ep['episode']))).read_text().splitlines()]
  phases={}
  for label,rs in [('carry',[r for r in a if not r['throw_ready']]),('throw_pre_release',[r for r in a if r['throw_ready'] and not r.get('released')]),('after_release',[r for r in a if r.get('released')])]:
   if rs:
    err=np.abs(np.array([r['student_action'] for r in rs])-np.array([r['teacher_action'] for r in rs]))
    phases[label]={'frames':len(rs),'action_mae_base_arm_hand':[float(err[:,i:j].mean()) for i,j in [(0,2),(2,8),(8,20)]],'mean_predicted_throw_probability':float(np.mean([r['predicted_throw_probability'] for r in rs]))}
  first_ready=next((r for r in a if r['throw_ready']),None)
  first_release=next((r for r in a if r.get('released')),None)
  goal=np.array([r['predicted_goal'] for r in a])-np.array([r['actual_goal'] for r in a])
  record=dict(episode=ep['episode'],seed=ep['seed'],hit=ep['hit'],reason=ep['reason'],purposeful_launch=ep['purposeful_launch'],reached_throw_phase=ep['reached_throw_phase'],phases=phases,goal_mean_euclidean_error_m=float(np.linalg.norm(goal,axis=1).mean()),phase_probability_on_first_ready=first_ready['predicted_throw_probability'] if first_ready else None,first_ready_step=first_ready['step'] if first_ready else None,first_release_step=first_release['step'] if first_release else None)
  traces.append(record)
 summary[mode]={'episodes':len(episodes),'hits':sum(x['hit'] for x in episodes),'ready':sum(x['reached_throw_phase'] for x in episodes),'reasons':dict(collections.Counter(x['reason'] for x in episodes)),'traces':traces}
(root/'control_analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print({k:{key:v[key] for key in ['episodes','hits','ready','reasons']} for k,v in summary.items()})
