"""Goal-independent release metric; no simulator or policy dependency."""
import math


class ActiveRelease:
    def __init__(self,min_speed=.8,gap=.1,min_relative_speed=.5,min_separation_gain=.05):
        if min(min_speed,gap,min_relative_speed,min_separation_gain)<=0:
            raise ValueError('Release thresholds must be positive')
        self.min_speed=min_speed;self.gap=gap;self.min_relative_speed=min_relative_speed
        self.min_separation_gain=min_separation_gain
        self.last_touch=None;self.blocked=False;self.success=False;self.details=None

    def update(self,time,touch,position,velocity,palm_position,palm_velocity,clearance,external_contact=False):
        distance=math.dist(position,palm_position)
        if touch:
            self.last_touch=dict(time=float(time),position=list(position),velocity=list(velocity),
                speed=math.hypot(*velocity[:2]),relative_speed=math.hypot(velocity[0]-palm_velocity[0],velocity[1]-palm_velocity[1]),distance=distance)
            self.blocked=bool(external_contact)
            return self.success
        self.blocked|=bool(external_contact)
        r=self.last_touch
        if r is None or self.blocked:return self.success
        separated=float(time)-r['time']
        gain=distance-r['distance']
        if (separated+1e-9>=self.gap and r['speed']>=self.min_speed
            and r['relative_speed']>=self.min_relative_speed and clearance>=.01
            and gain>=self.min_separation_gain and math.dist(position,r['position'])>=.05):
            self.success=True
            self.details=dict(release_time=r['time'],confirmed_time=float(time),
                horizontal_speed=r['speed'],relative_horizontal_speed=r['relative_speed'],
                no_contact_seconds=separated,separation_gain=gain,clearance=float(clearance))
        return self.success


def install_release_check(env,metric):
    """Instance-only flight hook: no goal/parking gate; retain real collision failures."""
    import numpy as np
    import mujoco
    from types import MethodType
    from gym_dcmm.utils.roll_rewards import hand_collision_ids
    def check(self,previous):
        if self._initializing:return
        m,d=self.Dcmm.model,self.Dcmm.data
        hands=set(hand_collision_ids(m,self.hand_start_id).tolist())
        contacts=set(map(int,self._get_contacts()['object_contacts']))
        touch=bool(contacts&hands)
        point=d.qpos[37:40].copy();palm=d.body('link6').xpos
        twist=np.zeros(6)
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,m.body('link6').id,twist,0)
        palm_velocity=twist[3:]+np.cross(twist[:3],point-palm)
        objects=np.flatnonzero((m.geom_bodyid==m.body('object').id)&((m.geom_contype!=0)|(m.geom_conaffinity!=0)))
        clearance=min((mujoco.mj_geomDistance(m,d,int(o),int(h),1.,None) for o in objects for h in hands),default=1.)
        success=metric.update(d.time,touch,point,d.qvel[36:39],palm,palm_velocity,clearance,bool(contacts-hands))
        if success:
            self.terminated=True;self.terminated_reason='active_release_anywhere'
        elif self.floor_id in contacts or point[2]<self.radius*.8:
            self.terminated=True;self.terminated_reason='ball_on_floor'
    env._basket_check_flight=MethodType(check,env)
