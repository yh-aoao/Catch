"""Evaluation-only YCB Throw targets; nominal asset masses plus small creation DR."""
import xml.etree.ElementTree as ET
import numpy as np
from ycb_objects.loader import load, compose, remap_contacts
from ycb_objects.benchmark_randomization import scale_object_visuals

OBJECTS = ('tennis_ball', 'apple', 'tomato_soup_can', 'banana')


def make_throw_unseen(name, **kwargs):
    if name not in OBJECTS:
        raise ValueError('Unknown held-out Throw target: '+name)
    from gym_dcmm.envs.DcmmVecEnv import DcmmVecEnv
    from configs.env import DcmmCfg
    resource = load(name)
    scale = float(np.random.uniform(.95, 1.05))
    mass_scale = float(np.random.uniform(.9, 1.1))
    damping = float(np.random.uniform(*DcmmCfg.object_damping))

    class UnseenThrow(DcmmVecEnv):
        def _reset_object_throw(self):
            xml = compose(super()._reset_object_throw(), resource,
                          collision='sphere' if name=='tennis_ball' else 'mesh')
            root = ET.fromstring(scale_object_visuals(xml, scale))
            body = root.find(".//body[@name='object']")
            for geom in body.findall('geom'):
                if geom.get('mass') is not None:
                    geom.set('mass', str(float(geom.get('mass'))*mass_scale))
            marker = body.find("geom[@name='object']")
            marker.set('size', str(float(marker.get('size'))*scale))
            if name=='tennis_ball':
                sphere = body.find("geom[@name='object_collision_sphere']")
                radius = float(sphere.get('size'))*scale
                sphere.set('size',str(radius))
                inertial = body.find('inertial')
                mass = resource[1]*mass_scale
                inertial.set('pos','0 0 0')
                inertial.set('quat','1 0 0 0')
                inertial.set('mass',str(mass))
                inertial.set('diaginertia',' '.join([str(.55*mass*radius**2)]*3))
            body.find('joint').set('damping', str(damping))
            self.random_mass = resource[1]*mass_scale
            self.throw_randomization = dict(shape=name, version='ycb_unseen_throw_v1',
                sampling='environment_creation', size_scale=scale, mass_scale=mass_scale,
                mass=self.random_mass, damping=damping,
                collision='sphere' if name=='tennis_ball' else 'source convex decomposition',
                note='YCB nominal asset mass; size +/-5%, mass +/-10%; original Throw damping range; no specimen calibration')
            return ET.tostring(root, encoding='unicode')

        def _get_contacts(self):
            result = super()._get_contacts()
            model = self.Dcmm.model
            ids = np.flatnonzero(model.geom_bodyid==model.body('object').id)
            return remap_contacts(result, np.asarray(self.Dcmm.data.contact.geom).reshape(-1,2), ids, self.object_id)

    kwargs.update(throw_generalization='off', object_motion='throw', object_eval=False)
    return UnseenThrow(**kwargs)
