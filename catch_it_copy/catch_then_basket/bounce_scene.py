"""Build the checkpoint native Bounce/Roll environment, adding only the fixed hoop."""
import copy
import xml.etree.ElementTree as ET
from types import MethodType
import numpy as np
import mujoco
from .environment import CatchThenBasketEnv, StableHold


def make_bounce_scene(config, object_name, basket, motion="bounce"):
    if motion not in ("bounce", "roll"):raise ValueError("Unsupported native catch motion")
    if object_name != 'tennis_ball':
        raise ValueError('Native Catch→Basket supports tennis_ball exclusively')
    from distillation_visual_bridge.factories import make_catch
    options=dict(config['env_kwargs'],**config['tasks'][motion]['env_kwargs'])
    options.update(task='Catching',object_motion=motion,viewer=False,render_mode=None,
                   render_per_step=False,imshow_cam=False,
                   test_object='ycb:tennis_ball',bounce_ball_mode='fixed',bounce_ball_weights=None)
    options.update({motion+'_ball_mode':'fixed',motion+'_ball_weights':None})
    wrapped=make_catch(**options)
    env=wrapped.unwrapped
    env.render=lambda:np.empty(0,np.float32)
    # Append a fixed body before the first reset. No moving body/DOF is added.
    root=ET.fromstring(env.Dcmm.model_xml_string)
    donor=ET.fromstring(basket.Dcmm.model_xml_string).find("./worldbody/body[@name='basket_target']")
    if donor is None:raise ValueError('Native Basket scene has no hoop')
    world=root.find('./worldbody')
    old=world.find("body[@name='basket_target']")
    if old is not None:world.remove(old)
    world.append(copy.deepcopy(donor))
    previous=env.Dcmm.model
    xml=ET.tostring(root,encoding='unicode');model=mujoco.MjModel.from_xml_string(xml)
    if (model.nq,model.nv,model.nu)!=(previous.nq,previous.nv,previous.nu):
        raise ValueError('Adding hoop changed moving state dimensions')
    for attr in ('object_id','hand_start_id','floor_id','base_id','table_geom_id'):
        if hasattr(env,attr):
            gid=int(getattr(env,attr))
            if gid>=0 and model.geom_bodyid[gid]!=previous.geom_bodyid[gid]:
                raise ValueError('Adding hoop changed geometry ownership: '+attr)
    model.vis.global_.offwidth=previous.vis.global_.offwidth
    model.vis.global_.offheight=previous.vis.global_.offheight
    env.Dcmm.model_xml_string=xml;env.Dcmm.model=model;env.Dcmm.data=mujoco.MjData(model)
    env.basket_cfg=copy.copy(basket.basket_cfg)
    env.hold_detector=StableHold(seconds=.3,relative_speed=.3,palm_distance=.18)
    env.hold_measurements=MethodType(CatchThenBasketEnv.hold_measurements,env)
    return wrapped,env


def policy_interval(env):
    return env.steps_per_policy*env.Dcmm.model.opt.timestep*getattr(env,'_bounce_physics_substeps',1)


def collision_radius(env):
    model=env.Dcmm.model
    bid=model.body('object').id
    ids=np.flatnonzero((model.geom_bodyid==bid)&((model.geom_contype!=0)|(model.geom_conaffinity!=0)))
    spheres=[i for i in ids if model.geom_type[i]==mujoco.mjtGeom.mjGEOM_SPHERE]
    if len(spheres)!=1:raise ValueError('Chaining currently requires one analytical collision sphere')
    return float(model.geom_size[spheres[0],0])
