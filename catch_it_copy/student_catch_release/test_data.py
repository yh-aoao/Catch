"""Pure dataset tests; no student/teacher inference or simulation."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from .data import SCHEMA,validate,save_episode,load_episode,split_groups,frame_weights


def fixture():
    a=dict(depth=np.zeros((3,2,160,160),np.float16),proprio=np.zeros((3,36),np.float32),
           previous=np.zeros((3,20),np.float32),target=np.zeros((3,20),np.float32),time=np.array([1.,1.04,1.08]))
    m=dict(schema=SCHEMA,handoff=dict(physics_preserved=True),release_anywhere_details=dict(release_time=1.04))
    return a,m

class Checks(unittest.TestCase):
    def test_roundtrip(self):
        a,m=fixture();rows=[{k:v[i] for k,v in a.items()} for i in range(3)]
        with tempfile.TemporaryDirectory() as d:
            p=save_episode(d,0,rows,m);b,n=load_episode(p)
            self.assertEqual(n['schema'],SCHEMA)
            for k in a:np.testing.assert_array_equal(a[k],b[k])
            with self.assertRaises(FileExistsError):save_episode(d,0,rows,m)
    def test_previous_action_reset(self):
        a,m=fixture();a['previous'][0,1]=.2
        with self.assertRaises(ValueError):validate(a,m)
    def test_nan(self):
        a,m=fixture();a['proprio'][0,0]=np.nan
        with self.assertRaises(ValueError):validate(a,m)
    def test_timestamp(self):
        a,m=fixture();a['time'][1]=a['time'][0]
        with self.assertRaises(ValueError):validate(a,m)
    def test_group_split_no_leak(self):
        groups=['a','a','b','c','c','d'];train,val=split_groups(groups,123,.25)
        self.assertFalse({groups[i] for i in train}&{groups[i] for i in val})
        self.assertEqual((train,val),split_groups(groups,123,.25))
    def test_need_multiple_states(self):
        with self.assertRaises(ValueError):split_groups(['a','a'],123,.2)
    def test_auto_phase_weights(self):
        a,m=fixture();m.update(label_teacher_head='auto',teacher_phase_sequence=[1,1,0],release_anywhere_details=None)
        w=frame_weights(a,m)
        self.assertAlmostEqual(float(w[:2].sum()),float(w[2]),places=6)
        self.assertAlmostEqual(float(w.mean()),1.,places=6)
    def test_auto_phase_shape(self):
        a,m=fixture();m.update(label_teacher_head='auto',teacher_phase_sequence=[1])
        with self.assertRaises(ValueError):frame_weights(a,m)
    def test_weights_normalized(self):
        a,m=fixture();a['time']=np.array([0.,1.,1.04]);w=frame_weights(a,m)
        self.assertAlmostEqual(float(w.mean()),1.,places=6);self.assertGreater(w[-1],w[0])

if __name__=='__main__':unittest.main()
