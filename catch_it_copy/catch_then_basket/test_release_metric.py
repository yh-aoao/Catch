"""Pure metric checks; no MuJoCo environment or model evaluation."""
import unittest
from .release_metric import ActiveRelease

class Checks(unittest.TestCase):
    def seed(self,velocity=(1.,0.,0.),palm_velocity=(0.,0.,0.)):
        m=ActiveRelease();m.update(0.,True,(0.,0.,1.),velocity,(0.,0.,1.),palm_velocity,0.)
        return m
    def finish(self,m,**kw):
        args=dict(time=.11,touch=False,position=(.12,0.,1.),velocity=(1.,0.,0.),palm_position=(0.,0.,1.),palm_velocity=(0.,0.,0.),clearance=.02)
        args.update(kw);return m.update(**args)
    def test_active(self):self.assertTrue(self.finish(self.seed()))
    def test_drop(self):self.assertFalse(self.finish(self.seed((0.,0.,-1.)),position=(0.,0.,.8)))
    def test_base_carry(self):self.assertFalse(self.finish(self.seed((1.,0.,0.),(1.,0.,0.))))
    def test_gap(self):self.assertFalse(self.finish(self.seed(),time=.05))
    def test_external_impact(self):self.assertFalse(self.finish(self.seed(),external_contact=True))
    def test_recontact(self):
        m=self.seed();self.finish(m,time=.08,touch=True)
        self.assertFalse(self.finish(m,time=.11,position=(.24,0.,1.)))
    def test_clearance(self):self.assertFalse(self.finish(self.seed(),clearance=.001))

if __name__=='__main__':unittest.main()
