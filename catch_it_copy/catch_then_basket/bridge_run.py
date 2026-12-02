"""Zero-shot Bridge student Catch→Basket; reuse the same model/data at handoff."""
import argparse, os, json, copy, random, hashlib, math
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=20);p.add_argument('--seed',type=int,default=20261130)
    p.add_argument('--catch-motion',choices=['throw','bounce','roll'],default='throw')
    p.add_argument('--object',choices=['tennis_ball']);p.add_argument('--device',default='cpu');p.add_argument('--egl-device-id',type=int,default=0)
    p.add_argument('--viewer',action='store_true');p.add_argument('--check-handoff',action='store_true')
    p.add_argument('--viewer-azimuth',type=float,default=135.,help='Initial camera azimuth in degrees (side/front default)')
    p.add_argument('--viewer-elevation',type=float,default=-20.)
    p.add_argument('--viewer-distance',type=float,default=4.5)
    p.add_argument('--catch-only',action='store_true',help='Stop at stable catching; do not switch to Basket')
    p.add_argument('--hide-basket',action='store_true',help='Catch-only control: remove hoop visibility and collisions')
    p.add_argument('--basket-after-catch',action='store_true',help='Hide hoop and disable its collisions during Catch; restore both at Basket handoff')
    p.add_argument('--release-anywhere',action='store_true',help='Goal-independent active release; no parking/phase gate')
    p.add_argument('--release-min-speed',type=float,default=.8)
    p.add_argument('--release-gap',type=float,default=.1)
    p.add_argument('--basket-seconds',type=float,help='Maximum simulated seconds after the Catch→Basket handoff')
    p.add_argument('--basket-controller',choices=['student','teacher-auto','teacher-throw'],default='student')
    p.add_argument('--teacher-checkpoint',type=Path,help='Pinned native Basket teacher for paired diagnosis')
    p.add_argument('--save-basket-data',type=Path,help='Save complete labeled Basket sequences after real catching')
    p.add_argument('--label-teacher-head',choices=['auto','throw'],help='Teacher label routing; defaults to executing teacher mode')
    p.add_argument('--keep-failed-student-labels',action='store_true',help='DAgger: also save teacher corrections on failed student rollouts')
    p.add_argument('--save-catch-states',type=Path,help='Save raw stable Catch state before any Basket handoff; requires catch-only')
    a=p.parse_args()
    a.object=a.object or 'tennis_ball'
    if a.catch_motion=='bounce' and a.object!='tennis_ball':p.error('Bounce→Basket requires tennis_ball exclusively')
    if a.save_catch_states is not None and (not a.catch_only or a.check_handoff):p.error('--save-catch-states requires --catch-only and no forced handoff')
    if a.release_anywhere and (a.catch_only or a.check_handoff):p.error('--release-anywhere requires an actual complete chain')
    if a.release_min_speed<=0 or a.release_gap<=0:p.error('Release thresholds must be positive')
    if not all(math.isfinite(v) for v in (a.viewer_azimuth,a.viewer_elevation,a.viewer_distance)) or a.viewer_distance<=0:p.error('Invalid viewer camera settings')
    if a.episodes<1:p.error('--episodes must be positive')
    if a.basket_seconds is not None and (not math.isfinite(a.basket_seconds) or a.basket_seconds<=0):p.error('--basket-seconds must be finite and positive')
    if a.basket_after_catch and (a.catch_only or a.hide_basket):p.error('--basket-after-catch is for complete chaining, not catch-only controls')
    if a.hide_basket and not a.catch_only:p.error('--hide-basket requires --catch-only')
    if a.check_handoff and a.catch_only:p.error('--check-handoff cannot be combined with --catch-only')
    if a.basket_controller!='student' and a.teacher_checkpoint is None:p.error('Teacher control requires --teacher-checkpoint')
    if a.teacher_checkpoint is not None and not a.teacher_checkpoint.is_file():p.error('Teacher checkpoint does not exist')
    if a.save_basket_data is not None and a.teacher_checkpoint is None:p.error('Data collection requires teacher checkpoint')
    if a.label_teacher_head is None:a.label_teacher_head='auto' if a.basket_controller=='teacher-auto' else 'throw'
    if a.save_basket_data is not None and a.basket_controller!='student' and a.label_teacher_head!=('auto' if a.basket_controller=='teacher-auto' else 'throw'):p.error('Executed teacher and label routing must match')
    if not a.checkpoint.is_file():p.error('Checkpoint does not exist: '+str(a.checkpoint))
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ['MUJOCO_GL']='glfw' if a.viewer else 'egl';os.environ['MUJOCO_EGL_DEVICE_ID']=str(a.egl_device_id)
    import numpy as np
    import torch, mujoco
    from .environment import CatchThenBasketEnv,physical_snapshot,snapshot_hash
    from distillation_visual_bridge.factories import make_basket
    from distillation_visual_bridge.core import Student,SCHEMA,robot_input,camera_specs,encode_depth
    from distillation_visual_bridge.environments import DepthCamera
    from distillation.core import ActionAdapter
    from gym_dcmm.envs.DcmmVecEnv import DcmmVecEnv
    from configs.env import DcmmCfg
    torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if ck['schema']!=SCHEMA:raise ValueError('Expected Bridge student')
    cfg=ck['config'];student=Student(cfg).to(a.device);student.load_state_dict(ck['student']);student.eval()
    teacher=None;teacher_hash=None
    if a.teacher_checkpoint is not None:
        from basket_mobile_bridge.policy import Policy,SCHEMA as TEACHER_SCHEMA
        teacher_hash=hashlib.sha256(a.teacher_checkpoint.read_bytes()).hexdigest()
        if teacher_hash!=cfg['tasks']['basket']['sha256']:raise ValueError('Teacher hash differs from the student training teacher')
        saved_teacher=torch.load(a.teacher_checkpoint,map_location='cpu',weights_only=False)
        if saved_teacher.get('schema')!=TEACHER_SCHEMA:raise ValueError('Expected Basket Bridge teacher')
        teacher=Policy().to(a.device);teacher.load_state_dict(saved_teacher['model'],strict=True);teacher.eval()
    kw={t:dict(cfg['env_kwargs'],**cfg['tasks'][t]['env_kwargs']) for t in (a.catch_motion,'basket')}
    opts=copy.deepcopy(kw['basket']['options'])
    if a.basket_seconds is not None:opts['episode_seconds']=a.basket_seconds
    basket=make_basket(opts)
    basket_seconds=float(opts.get('episode_seconds',15.))
    catch_owner=None
    if a.catch_motion in ('bounce','roll'):
        from .bounce_scene import make_bounce_scene,policy_interval,collision_radius
        if a.object not in cfg['tasks'][a.catch_motion]['objects']:p.error('Object is not in the checkpoint Bounce task')
        catch_owner,catch=make_bounce_scene(cfg,a.object,basket,motion=a.catch_motion)
        catch_step=catch_owner.step
    else:
        from ycb_objects.loader import load,compose,sphere_radius,remap_contacts
        tennis_resource=load('tennis_ball')
        class BridgeCatch(CatchThenBasketEnv):
            def _reset_object_throw_basket(self):
                # Fix the object identity and physical mass to the tennis asset.
                self.throw_generalization='off'
                xml=compose(super()._reset_object_throw_basket(),tennis_resource,collision='sphere')
                self.random_mass=float(tennis_resource[1])
                self.throw_randomization=dict(object='tennis_ball',shape='sphere',mass=self.random_mass,radius=sphere_radius(tennis_resource),sampling='fixed_tennis_asset')
                return xml
            def _get_contacts(self):
                result=super()._get_contacts()
                model=self.Dcmm.model
                ids=np.flatnonzero(model.geom_bodyid==model.body('object').id)
                return remap_contacts(result,np.asarray(self.Dcmm.data.contact.geom).reshape(-1,2),ids,self.object_id)
        previous_radius=DcmmCfg.basket_radius;previous_shapes=DcmmCfg.object_shape;DcmmCfg.object_shape=['sphere'];DcmmCfg.basket_radius=.3
        try:catch=BridgeCatch(dict(basket_arm_control='joint_velocity',basket_reward_version='basket_mobile_v1',basket_mobile_options=dict(target_x_range=[-.25,.25],target_y_range=[1.8,2.4])),kw['throw'])
        finally:DcmmCfg.basket_radius=previous_radius;DcmmCfg.object_shape=previous_shapes
        catch.throw_generalization='off'
        catch_step=lambda command:DcmmVecEnv.step(catch,command)
    specs=camera_specs(cfg['vision']);sensor=DepthCamera(catch,cfg['vision'])
    adapter=ActionAdapter(cfg['tasks'][a.catch_motion]);records=[];window=None
    checkpoint_hash=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    # Keep immutable originals: later episodes must not cache already-hidden masks.
    model=catch.Dcmm.model;descendants={model.body('basket_target').id}
    for body in range(model.nbody):
        if int(model.body_parentid[body]) in descendants:descendants.add(body)
    hoop_ids=np.flatnonzero(np.isin(model.geom_bodyid,list(descendants)))
    if not len(hoop_ids):raise ValueError('No basket geometry found')
    hoop_rgba=model.geom_rgba[hoop_ids].copy()
    hoop_contype=model.geom_contype[hoop_ids].copy()
    hoop_conaffinity=model.geom_conaffinity[hoop_ids].copy()
    def show_hoop(visible):
        model.geom_rgba[hoop_ids]=hoop_rgba
        model.geom_contype[hoop_ids]=hoop_contype if visible else 0
        model.geom_conaffinity[hoop_ids]=hoop_conaffinity if visible else 0
        if not visible:model.geom_rgba[hoop_ids,3]=0.
    table_ids=np.empty(0,dtype=int)
    if a.catch_motion=='roll':
        table_bodies={model.body('table_body').id}
        for body in range(model.nbody):
            if int(model.body_parentid[body]) in table_bodies:table_bodies.add(body)
        table_ids=np.flatnonzero(np.isin(model.geom_bodyid,list(table_bodies)))
        if not len(table_ids):raise ValueError('Roll scene has no table geometry')
    table_rgba=model.geom_rgba[table_ids].copy()
    table_contype=model.geom_contype[table_ids].copy()
    table_affinity=model.geom_conaffinity[table_ids].copy()
    def show_table(visible):
        model.geom_rgba[table_ids]=table_rgba
        model.geom_contype[table_ids]=table_contype if visible else 0
        model.geom_conaffinity[table_ids]=table_affinity if visible else 0
        if not visible:model.geom_rgba[table_ids,3]=0.
    def save():
        caught=sum(r['stable_catch'] for r in records);hits=sum(r['hit'] for r in records)
        released=sum(r.get('release_anywhere',False) for r in records)
        result=dict(basket_controller=a.basket_controller,teacher_sha256=teacher_hash,basket_seconds=basket_seconds,release_anywhere_mode=a.release_anywhere,active_releases=released,
            active_release_rate=released/len(records) if a.release_anywhere else None,
            active_release_given_catch=released/caught if a.release_anywhere and caught else None,
            release_criteria=dict(horizontal_speed=a.release_min_speed,relative_horizontal_speed=.5,no_contact_seconds=a.release_gap,clearance_m=.01,separation_gain_m=.05),checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=checkpoint_hash,iteration=ck.get('iteration'),seed=a.seed,catch_motion=a.catch_motion,object=a.object,throw_randomization=getattr(catch,'throw_randomization',None),
            diagnostic_forced_handoff=a.check_handoff,catch_only=a.catch_only,basket_hidden=a.hide_basket,basket_after_catch=a.basket_after_catch,episodes=len(records),stable_catches=caught,hits=hits,
            stable_catch_rate=None if a.check_handoff else caught/len(records),end_to_end_hit_rate=None if a.check_handoff or a.catch_only else hits/len(records),hit_given_catch=hits/caught if caught and not a.catch_only else None,
            notes='Same MuJoCo model/data at handoff; original caught ball physics retained; GRU and previous action reset; external stable-hold task scheduler; no Basket holding/braking assistance.',records=records)
        (a.output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    try:
      for ep in range(a.episodes):
        # Prepare native logical state BEFORE the episode, never reset after catching.
        episode_seed=a.seed+ep
        np.random.seed(episode_seed);random.seed(episode_seed)
        basket.reset(seed=episode_seed)
        original_basket_dcmm=basket.Dcmm
        original_basket_steps=basket.steps_per_policy
        original_contact_method=basket._get_contacts
        original_flight_method=basket._basket_check_flight
        original_ids={k:getattr(basket,k) for k in ('object_id','hand_start_id','floor_id','base_id','table_geom_id') if hasattr(basket,k)}
        np.random.seed(episode_seed);random.seed(episode_seed)
        if window is not None:
            if not window.is_running():raise KeyboardInterrupt
            with window.lock():
                obs,_=(catch_owner or catch).reset(seed=episode_seed)
        else:
            obs,_=(catch_owner or catch).reset(seed=episode_seed)
        catch_hand_pid=catch.Dcmm.hand_pid
        catch.hold_detector.elapsed=0.
        expected_policy_seconds=(policy_interval(catch) if a.catch_motion in ('bounce','roll') else catch.steps_per_policy*catch.Dcmm.model.opt.timestep)
        max_chain_steps=math.ceil((float(catch.env_time)+basket_seconds)/expected_policy_seconds)+10
        catch.basket_center=basket.basket_center.copy()
        if not np.isclose(catch.basket_cfg.basket_radius,.3):raise ValueError('Catch scene must use a 0.6 m diameter basket')
        catch.Dcmm.model.body_pos[catch.Dcmm.model.body('basket_target').id]=basket.basket_center
        show_table(True)
        show_hoop(not (a.hide_basket or a.basket_after_catch or a.catch_motion=='roll'))
        mujoco.mj_forward(catch.Dcmm.model,catch.Dcmm.data)
        reset_state_sha256=snapshot_hash(physical_snapshot(catch))
        hidden=None;prev=np.zeros(20,np.float32);phase='catch';transition=None;info={};hit=False;ready=False;intentional=False
        release_metric=None;demo_rows=[];state_entry=None
        max_hold=0.;contact_steps=0;min_contact_speed=None;stable_caught=False;native_hold_seen=False
        if a.viewer and window is None:
            import mujoco.viewer
            window=mujoco.viewer.launch_passive(catch.Dcmm.model,catch.Dcmm.data)
            with window.lock():
                window.cam.lookat[:]=[0.,1.2,.7]
                window.cam.azimuth=a.viewer_azimuth
                window.cam.elevation=a.viewer_elevation
                window.cam.distance=a.viewer_distance
            window.sync()
        try:
          for step in range(max_chain_steps):
            depth=np.concatenate([encode_depth(sensor.capture_metres(s['name']),s['near'],s['far']) for s in specs],axis=0)
            prop=(robot_input(obs,catch.Dcmm.data.qpos[15:21],catch.Dcmm.data.qvel[14:20]) if phase=='catch' else obs[:36])
            ctx=np.zeros(10,np.float32);ctx[0]=phase=='basket'
            def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=a.device)[None,None]
            if phase=='basket' and a.save_basket_data is not None:
                label_obs=np.asarray(obs,np.float32).copy();label_obs[-1]=float(not basket._throw_ready) if a.label_teacher_head=='auto' else 0.
                with torch.no_grad():label=teacher.act(torch.as_tensor(label_obs,device=a.device)[None])[0].cpu().numpy()
                demo_rows.append(dict(depth=depth.copy(),proprio=np.asarray(prop,np.float32).copy(),previous=prev.copy(),target=label.copy(),time=np.float64(basket.Dcmm.data.time),teacher_phase=int(label_obs[-1]>.5)))
            if phase=='basket' and teacher is not None and a.basket_controller!='student':
                teacher_obs=np.asarray(obs,np.float32).copy()
                if teacher_obs.shape!=(66,):raise ValueError('Native teacher needs 66D observations')
                teacher_obs[-1]=0. if a.basket_controller=='teacher-throw' else float(not basket._throw_ready)
                with torch.no_grad():prev=teacher.act(torch.as_tensor(teacher_obs,device=a.device)[None])[0].cpu().numpy()
            else:
                with torch.no_grad():action,hidden,_=student(tensor(depth),tensor(prop),tensor(prev),tensor(ctx),hidden)
                prev=action[0,0].cpu().numpy()
            if phase=='catch':
                before_step_time=float(catch.Dcmm.data.time)
                obs,_,done,trunc,info=catch_step(adapter.action_dict(prev))
                measure=catch.hold_measurements()
                native_hold_success=bool(a.catch_motion=='bounce' and info.get('success') and info.get('terminated_reason')=='controlled_hold')
                table_touch=bool(a.catch_motion=='roll' and any(int(g) in table_ids for g in catch.contacts.get('object_contacts',[])))
                stable=catch.hold_detector.update(float(catch.Dcmm.data.time)-before_step_time,
                    measure['touching'],measure['relative_speed'],measure['palm_distance'],(not done or native_hold_success) and not table_touch)
                native_hold_seen|=native_hold_success
                if native_hold_success and not stable:
                    # Native Bounce may finish its .35m/s hold before our stricter .30m/s detector.
                    # Continue physics until this shared detector succeeds or a real failure occurs.
                    done=False;catch.terminated=False;catch.terminated_reason=None
                max_hold=max(max_hold,catch.hold_detector.elapsed)
                contact_steps+=int(measure['touching'])
                if measure['touching']:min_contact_speed=measure['relative_speed'] if min_contact_speed is None else min(min_contact_speed,measure['relative_speed'])
                if stable:stable_caught=True
                if stable and a.catch_only:
                    if a.save_catch_states is not None:
                        from catch_state_bank.state import save as save_catch_state
                        state_entry=save_catch_state(a.save_catch_states,ep,catch,
                            dict(seed=episode_seed,catch_motion=a.catch_motion,object=a.object,
                                 checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=checkpoint_hash,
                                 iteration=ck.get('iteration'),config=copy.deepcopy(cfg),
                                 stable_hold_seconds=catch.hold_detector.elapsed,
                                 hold_measurements=measure,table_contact=table_touch,
                                 capture_stage='raw_catch_before_handoff',table_removed=False,
                                 basket_hidden=bool(a.hide_basket or a.catch_motion=='roll'),
                                 physics_timestep=float(catch.Dcmm.model.opt.timestep),
                                 policy_seconds=expected_policy_seconds),obs,prev,hidden)
                    done=True;trunc=False;info['terminated_reason']='stable_catch'
                    break
                if stable or (a.check_handoff and step==0):
                    before=physical_snapshot(catch)
                    if a.catch_motion=='roll':show_table(False)
                    if a.basket_after_catch or a.catch_motion=='roll':show_hoop(True)
                    model_id=id(catch.Dcmm.model);data_id=id(catch.Dcmm.data)
                    # Attach the native Bridge logic to the SAME live robot/model/data.
                    basket.Dcmm=catch.Dcmm
                    if a.catch_motion in ('bounce','roll'):
                        # Bounce uses BoundedHandPID (different state/API and torque
                        # limits). Basket was trained with the native standard PID.
                        # Switch only the controller; preserve qpos/qvel/ctrl/act.
                        basket.Dcmm.hand_pid=copy.deepcopy(original_basket_dcmm.hand_pid)
                        # Retain Bounce's fine solver step; maintain the trained policy interval.
                        ticks=expected_policy_seconds/basket.Dcmm.model.opt.timestep
                        if not np.isclose(ticks,round(ticks)):raise ValueError('Nonintegral Bridge physics ticks')
                        basket.steps_per_policy=int(round(ticks))
                        basket._get_contacts=catch._get_contacts
                        for key in original_ids:setattr(basket,key,getattr(catch,key))
                        basket.radius=collision_radius(catch)
                    else:
                        for attr in ('object_id','hand_start_id'):
                            if getattr(basket,attr)!=getattr(catch,attr):raise ValueError('Incompatible geometry indexing: '+attr)
                        basket.radius=float(catch.Dcmm.model.geom('object').size[0])
                    # Both motion routes use the tennis asset's separate collision sphere.
                    basket._get_contacts=catch._get_contacts
                    basket.mass=float(catch.Dcmm.model.body('object').mass[0])
                    basket.start_time=float(basket.Dcmm.data.time);basket.steps=0
                    basket._initial_ball=basket.Dcmm.data.qpos[37:40].copy();basket._initial_base_xy=basket.Dcmm.data.body('arm_base').xpos[:2].copy()
                    basket._navigation_best=basket._navigation_distance();basket._last_touch=None
                    basket.prev_ee_pos3d=basket._get_relative_ee_pos3d().copy();basket.prev_obj_pos3d=basket._get_relative_object_pos3d().copy()
                    basket._reset_targets()
                    after=physical_snapshot(catch)
                    changed=[k for k in before if not np.array_equal(before[k],after[k])]
                    if changed or id(basket.Dcmm.model)!=model_id or id(basket.Dcmm.data)!=data_id:
                        raise RuntimeError('Physical handoff changed '+str(changed))
                    transition=dict(step=step+1,sim_time=float(basket.Dcmm.data.time),basket_appeared=(a.basket_after_catch or a.catch_motion=='roll'),table_removed=(a.catch_motion=='roll'),physics_preserved=True,before=snapshot_hash(before),after=snapshot_hash(after),
                        catch_hand_controller=type(catch_hand_pid).__name__,basket_hand_controller=type(basket.Dcmm.hand_pid).__name__,
                        ball_mass=basket.mass,ball_radius=basket.radius,policy_seconds=expected_policy_seconds,physics_timestep=float(basket.Dcmm.model.opt.timestep),basket_physics_ticks=basket.steps_per_policy)
                    if a.release_anywhere:
                        from .release_metric import ActiveRelease,install_release_check
                        release_metric=ActiveRelease(a.release_min_speed,a.release_gap)
                        install_release_check(basket,release_metric)
                    phase='basket';hidden=None;prev=np.zeros(20,np.float32);obs=basket.observation();done=trunc=False
                    if a.teacher_checkpoint is not None:
                        from .paired_audit import fingerprint
                        transition['paired_state_sha256']=fingerprint(basket)
                        transition['arm_qpos']=basket.Dcmm.data.qpos[15:21].tolist()
                        transition['hand_qpos']=basket.Dcmm.data.qpos[21:37].tolist()
                        transition['ball_velocity']=basket.Dcmm.data.qvel[36:39].tolist()
                        transition['base_velocity']=basket.Dcmm.data.qvel[:2].tolist()
                        transition['ball_local']=(basket.Dcmm.data.body('link6').xmat.reshape(3,3).T@(basket.Dcmm.data.qpos[37:40]-basket.Dcmm.data.body('link6').xpos)).tolist()
                    if a.check_handoff:
                        basket.step(np.zeros(20,np.float32))
                        break
            else:
                before_step_time=float(basket.Dcmm.data.time)
                if a.release_anywhere:
                    # Skip Bridge's premature-release termination and curriculum gates.
                    from basket_autonomous.environment import AutonomousTeacherEnv
                    obs,_,done,trunc,info=AutonomousTeacherEnv.step(basket,prev)
                else:
                    obs,_,done,trunc,info=basket.step(prev)
                if a.release_anywhere and a.teacher_checkpoint is not None:
                    # Same native arrival detector for every paired branch, without
                    # restoring the premature-release termination gate.
                    from basket_mobile_bridge.environment import ready_to_throw
                    distance=float(np.linalg.norm(basket.basket_center[:2]-basket.Dcmm.data.body('arm_base').xpos[:2]))
                    if not basket._throw_ready and not (done or trunc):
                        reached=ready_to_throw(info,distance,basket._navigation_distance())
                        basket._handoff_stable=basket._handoff_stable+float(basket.Dcmm.data.time-before_step_time) if reached else 0.
                        if basket._handoff_stable>=.12:
                            basket._throw_ready=True;basket._handoff_distance=distance
                    obs[-1]=float(not basket._throw_ready)
                    ready|=bool(basket._throw_ready)
                elapsed_step=float(basket.Dcmm.data.time)-before_step_time
                # Native simulation exits its inner loop on collision/release
                # failures. Such terminal steps may legitimately be shorter.
                if done or trunc:
                    if elapsed_step < -1e-8 or elapsed_step > expected_policy_seconds+1e-8:
                        raise RuntimeError('Invalid terminal Basket policy duration')
                elif not np.isclose(elapsed_step,expected_policy_seconds,atol=1e-8):
                    raise RuntimeError('Basket policy timing changed')
                if release_metric and release_metric.success and (basket.basket_robot_collision or basket.basket_arm_self_collision):
                    release_metric.success=False;release_metric.details=None
                hit|=bool(info.get('basket_region_hit'));ready|=bool(info.get('reached_throw_phase'));intentional|=bool(basket._ever_intentional_launch)
            if window:
                window.sync()
                if not window.is_running():raise KeyboardInterrupt
            if done or trunc:break
          if done and phase=='catch' and not info.get('terminated_reason') and not catch.terminated_reason:
              contacts=catch.contacts.get('object_contacts',[])
              bodies=sorted(set(catch.Dcmm.model.body(int(catch.Dcmm.model.geom_bodyid[int(g)])).name for g in contacts))
              info['terminated_reason']='object_collision:'+','.join(bodies) if bodies else 'failure_unspecified'
          r=dict(episode=ep,seed=a.seed+ep,steps=step+1,max_chain_steps=max_chain_steps,
            basket_elapsed_seconds=float(basket.Dcmm.data.time-basket.start_time) if transition else None,
            stable_catch=stable_caught and not a.check_handoff,reset_state_sha256=reset_state_sha256,
            release_anywhere=bool(release_metric and release_metric.success),release_anywhere_details=release_metric.details if release_metric else None,
            catch_state=({k:state_entry[k] for k in ('path','sha256','episode')} if state_entry else None),handoff=transition,native_bounce_hold_reached=native_hold_seen,bounce_physics=getattr(catch,'bounce_v2_episode',None),hit=hit,reached_throw_phase=ready,purposeful_launch=intentional,legacy_catch_success=bool(info.get('success',False)) if phase=='catch' else None,
            terminated=bool(done),truncated=bool(trunc),any_hand_contact=bool(catch.step_touch),object_contacts=[dict(id=int(g),name=mujoco.mj_id2name(catch.Dcmm.model,mujoco.mjtObj.mjOBJ_GEOM,int(g)),body=catch.Dcmm.model.body(int(catch.Dcmm.model.geom_bodyid[int(g)])).name) for g in catch.contacts.get('object_contacts',[])],final_phase=phase,max_stable_hold_seconds=max_hold,catch_contact_steps=contact_steps,min_contact_relative_speed=min_contact_speed,
            reason=info.get('terminated_reason') or (catch.terminated_reason if phase=='catch' else basket.terminated_reason) or ('timeout' if trunc else 'failure_unspecified' if done else 'step_limit'))
          if a.save_basket_data is not None and demo_rows:
              keep=r['hit'] or r['release_anywhere'] or (a.keep_failed_student_labels and a.basket_controller=='student')
              if keep:
                  from student_catch_release.data import save_episode
                  metadata=dict(r,executing_controller=a.basket_controller,label_teacher_head=a.label_teacher_head,teacher_phase_sequence=[row['teacher_phase'] for row in demo_rows],teacher_phase_frames=dict(carry=sum(row['teacher_phase']==1 for row in demo_rows),throw=sum(row['teacher_phase']==0 for row in demo_rows)),
                      student_sha256=checkpoint_hash,teacher_sha256=teacher_hash,catch_motion=a.catch_motion,
                      object=a.object,collection_seed=a.seed,vision=cfg['vision'],model=cfg['model'],
                      release_criteria=dict(horizontal_speed=a.release_min_speed,relative_horizontal_speed=.5,no_contact_seconds=a.release_gap,clearance_m=.01,separation_gain_m=.05))
                  r['demonstration']=save_episode(a.save_basket_data,ep,demo_rows,metadata)
          records.append(r)
          with (a.output/'episodes.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
          save();print(json.dumps(r),flush=True)
        finally:
          catch.Dcmm.hand_pid=catch_hand_pid
          basket.Dcmm=original_basket_dcmm
          basket.steps_per_policy=original_basket_steps
          basket._get_contacts=original_contact_method
          basket._basket_check_flight=original_flight_method
          for key,value in original_ids.items():setattr(basket,key,value)
    finally:
      if window:window.close()
      sensor.close();(catch_owner or catch).close();basket.close()

if __name__=='__main__':main()
