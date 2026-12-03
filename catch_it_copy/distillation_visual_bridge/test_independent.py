"""Isolation, weighting, Focus replay and resume-contract tests for single tasks."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
from .core import Replay, Student, TASKS, active_tasks
from .run import Collector, optimize, validate
from .runtime import validate_resume
from .release_replay import ReleaseReplay
from .test_sampling import AllObjectsTests
from .test_release_replay import ReleaseReplayTests

class IndependentTests(unittest.TestCase):
    def setUp(self):
        fixture=AllObjectsTests();fixture.setUp()
        self.config=fixture.c
        self.episodes=fixture.replay().data

    def populate(self, replay):
        for key in replay.data:
            for e in self.episodes[key]:replay.add_episode(key,copy.deepcopy(e))

    def test_replay_isolated_weights_and_backward(self):
        for task in TASKS:
            with self.subTest(task=task):
                c=copy.deepcopy(self.config);c['training_tasks']=[task]
                validate(c);r=Replay(c);self.populate(r)
                b=r.sample(1,'cpu')
                self.assertEqual(set(b['task_id'].tolist()),{TASKS.index(task)})
                self.assertAlmostEqual(b['weights'].sum().item(),1.,places=6)
                self.assertEqual(len(b['weights']),len(c['tasks'][task]['objects']))
                model=Student(c)
                terms=optimize(model,torch.optim.Adam(model.parameters(),lr=1e-4),b,c)
                self.assertTrue(all(np.isfinite(v) for v in terms.values()))
                self.assertAlmostEqual(terms['imitation_loss'],terms['imitation/'+task],places=5)
                restored=Replay(c);restored.load_state_dict(r.state_dict())
                self.assertEqual(restored.sizes,r.sizes)

    def test_focus_basket_preserves_two_plus_two(self):
        fixture=ReleaseReplayTests();fixture.setUp();fixture.populate()
        c=copy.deepcopy(fixture.c);c['training_tasks']=['basket']
        r=ReleaseReplay(c)
        for e in fixture.r.data['basket/tennis_ball']:r.add_episode('basket/tennis_ball',copy.deepcopy(e))
        for e in fixture.r.success:r._add_success(copy.deepcopy(e))
        b=r.sample(1,'cpu')
        self.assertEqual(len(b['weights']),4)
        self.assertEqual(b['basket_demo'].sum().item(),2)
        self.assertEqual(b['weights'].sum().item(),1.)
        self.assertEqual(set(b['task_id'].tolist()),{3})
        model=Student(c)
        metrics=optimize(model,torch.optim.Adam(model.parameters()),b,c)
        for k in ('basket_phase_loss','basket_throw_precision_loss','basket_key_precision_loss'):
            self.assertIn(k,metrics);self.assertTrue(np.isfinite(metrics[k]))

    def test_focus_catch_does_not_wait_for_basket_successes(self):
        fixture=ReleaseReplayTests();fixture.setUp()
        c=copy.deepcopy(fixture.c);c['training_tasks']=['roll']
        r=ReleaseReplay(c)
        for key in r.data:
            for e in fixture.r.data[key]:r.add_episode(key,copy.deepcopy(e))
        self.assertTrue(r.ready())
        b=r.sample(1,'cpu')
        self.assertEqual(b['basket_demo'].sum().item(),0)
        self.assertAlmostEqual(b['weights'].sum().item(),1.,places=6)

    def test_collector_opens_only_selected_task(self):
        c=copy.deepcopy(self.config);c['training_tasks']=['roll']
        class FakePool:
            def __init__(self,*args,**kwargs):self.processes=[]
            def close(self):pass
        with patch('distillation_visual_bridge.run.Pool',side_effect=FakePool) as pool:
            collector=Collector(c,Student(c),{}, {}, Replay(c))
            self.assertEqual(set(collector.pools),{'roll'})
            self.assertEqual(pool.call_count,1)
            self.assertEqual(pool.call_args.args[0],'roll');collector.close()

    def test_cannot_resume_another_task_or_unified_run(self):
        c=copy.deepcopy(self.config);c['training_tasks']=['throw']
        metadata={'teacher_hashes':{},'source_asset_sha256':{}}
        saved=dict(schema='test',config=copy.deepcopy(c),metadata=metadata)
        validate_resume(saved,c,metadata,'test')
        for selected in (['roll'],list(TASKS)):
            other=copy.deepcopy(c);other['training_tasks']=selected
            with self.assertRaises(ValueError):validate_resume(saved,other,metadata,'test',True)
        for selected in ([],['throw','roll'],['throw','throw']):
            with self.assertRaises(ValueError):active_tasks(dict(training_tasks=selected))

if __name__=='__main__':unittest.main()
