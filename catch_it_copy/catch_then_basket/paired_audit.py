"""Fingerprint and compare catch handoffs without running any simulation."""
import hashlib
import json


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    if hasattr(value,'tolist'):return value.tolist()
    if value is None or isinstance(value,(str,int,float,bool)):return value
    raise TypeError('Unsupported controller state: '+type(value).__name__)


def fingerprint(env):
    import random
    import numpy as np
    import mujoco
    m,d=env.Dcmm.model,env.Dcmm.data
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(m,spec));mujoco.mj_getState(m,d,state,spec)
    payload=dict(integration_state=state,
        model=dict(xml=env.Dcmm.model_xml_string,body_mass=m.body_mass,body_inertia=m.body_inertia,
                   body_pos=m.body_pos,geom_size=m.geom_size,geom_friction=m.geom_friction,
                   geom_solref=m.geom_solref,geom_solimp=m.geom_solimp,geom_contype=m.geom_contype,
                   geom_conaffinity=m.geom_conaffinity,timestep=float(m.opt.timestep),integrator=int(m.opt.integrator)),
        controllers={k:vars(getattr(env.Dcmm,k)) for k in ('steer_pid','drive_pid','arm_pid','hand_pid')},
        targets={k:getattr(env.Dcmm,'target_'+k) for k in ('base_vel','arm_qpos','hand_qpos')},
        delay={k:dict(buffer=v.buffer,maxlen=v.maxlen) for k,v in env.action_buffer.items()},
        arm_model_state=dict(qpos=env.Dcmm.data_arm.qpos,qvel=env.Dcmm.data_arm.qvel),
        observation_history=dict(ee=env.prev_ee_pos3d,ball=env.prev_obj_pos3d),
        logic=dict(steps_per_policy=env.steps_per_policy,goal=env.basket_center,
                   throw_ready=env._throw_ready,last_action=env.last_action,start_time=env.start_time,
                   init_ctrl=env.init_ctrl,init_pos=env.init_pos),
        numpy_rng=np.random.get_state(),python_rng=random.getstate())
    return hashlib.sha256(json.dumps(plain(payload),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def compare_records(branches):
    by_name={name:{r['episode']:r for r in records} for name,records in branches.items()}
    common=set.intersection(*(set(v) for v in by_name.values()))
    valid=[];unmatched=[];catch_failures=[]
    for episode in sorted(common):
        records={name:data[episode] for name,data in by_name.items()}
        if not all(r.get('stable_catch') for r in records.values()):
            catch_failures.append(episode);continue
        hashes=[r.get('handoff',{}).get('paired_state_sha256') for r in records.values()]
        if not hashes[0] or len(set(hashes))!=1:
            unmatched.append(episode);continue
        valid.append(dict(episode=episode,seed=next(iter(records.values())).get('seed'),
            paired_state_sha256=hashes[0],results={name:dict(active_release=bool(r.get('release_anywhere')),
                reason=r.get('reason'),elapsed=r.get('basket_elapsed_seconds'),details=r.get('release_anywhere_details')) for name,r in records.items()}))
    n=len(valid)
    counts={name:sum(r['results'][name]['active_release'] for r in valid) for name in branches}
    matrix={}
    if 'student' in branches and 'teacher-auto' in branches:
        for row in valid:
            a=row['results']['student']['active_release'];b=row['results']['teacher-auto']['active_release']
            key=('both_success' if a and b else 'student_only' if a else 'teacher_only' if b else 'both_failed')
            matrix[key]=matrix.get(key,0)+1
    return dict(common_episodes=len(common),matched_catches=n,unmatched_state_episodes=unmatched,
        episodes_without_catch_in_all_branches=catch_failures,
        active_releases=counts,active_release_given_matched_catch={k:v/n if n else None for k,v in counts.items()},
        student_teacher_matrix=matrix,records=valid)
