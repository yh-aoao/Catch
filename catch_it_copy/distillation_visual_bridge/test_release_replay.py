import copy
import random
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from .core import Student, losses
from .release_replay import ReleaseReplay, REPLAY_DEFAULTS, WINDOW_DEFAULTS, throw_window
from .run import Collector, optimize, validate
from distillation.core import ActionAdapter
from .test_sampling import AllObjectsTests as Fixtures


class ReleaseReplayTests(unittest.TestCase):
    def setUp(self):
        fixture=Fixtures();fixture.setUp()
        self.c=copy.deepcopy(fixture.c)
        self.c.update(basket_release_training=True,basket_rollin='episode',
            basket_phase_weight=.1,basket_throw_precision_weight=1.,
            basket_carry_precision_weight=10.,
            basket_release_replay=dict(REPLAY_DEFAULTS,minimum_success_episodes=2),
            basket_release_window=dict(WINDOW_DEFAULTS))
        self.r=ReleaseReplay(self.c)
        original=fixture.replay()
        for key,episodes in original.data.items():
            for episode in episodes:
                e=copy.deepcopy(episode)
                e.update(teacher_executed=torch.ones(2),release_confirmed=torch.zeros(2))
                self.r.add_episode(key,e)

    def rows(self,teacher=True,release=True):
        episode=copy.deepcopy(self.r.data['basket/tennis_ball'][0])
        return [dict({k:v[i].numpy().copy() for k,v in episode.items() if k in self.r.keys},
                     teacher_executed=float(teacher),release_confirmed=float(release and i==1))
                for i in range(2)]

    def populate(self):
        for _ in range(4):
            self.r.add('basket','tennis_ball',self.rows(),successful_teacher=True)
        for _ in range(2):
            self.r.add('basket','tennis_ball',self.rows(teacher=False),successful_teacher=False)

    def test_only_teacher_hits_qualify_and_sampling_weights(self):
        self.assertFalse(self.r.ready())
        self.r.add('basket','tennis_ball',self.rows(),successful_teacher=False)
        self.assertEqual(len(self.r.success),0)
        with self.assertRaises(ValueError):
            self.r.add('basket','tennis_ball',self.rows(teacher=False),successful_teacher=True)
        with self.assertRaises(ValueError):
            self.r.add('basket','tennis_ball',self.rows(release=False),successful_teacher=True)
        self.populate();self.assertTrue(self.r.ready())
        batch=self.r.sample(1,'cpu')
        self.assertEqual(torch.bincount(batch['task_id']).tolist(),[5,7,5,4])
        self.assertEqual(int(batch['basket_demo'].sum()),2)
        for task in range(4):
            self.assertAlmostEqual(float(batch['weights'][batch['task_id']==task].sum()),.25,places=6)
        validate(self.c)

    def test_window_does_not_mark_slip_or_navigation(self):
        phase=torch.cat([torch.zeros(4),torch.ones(36)])
        release=torch.zeros(40);release[25]=1
        window=throw_window(phase,release,WINDOW_DEFAULTS)
        expected=torch.zeros(40);expected[4:14]=1;expected[20:28]=1
        torch.testing.assert_close(window,expected)
        window=throw_window(phase,torch.zeros_like(release),WINDOW_DEFAULTS)
        expected[20:28]=0
        torch.testing.assert_close(window,expected)
        self.assertEqual(float(throw_window(torch.zeros(40),release,WINDOW_DEFAULTS).sum()),0.)

    def test_success_capacity_failure_isolation_and_checkpoint_roundtrip(self):
        self.populate()
        self.r.settings=dict(self.r.settings,success_capacity_frames=8)
        for _ in range(5):self.r.add('basket','tennis_ball',self.rows(),successful_teacher=True)
        self.assertEqual(self.r.success_frames,8)
        for _ in range(5):self.r.add('basket','tennis_ball',self.rows(teacher=False))
        self.assertEqual(self.r.success_frames,8)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'replay.pth';torch.save(self.r.state_dict(),path)
            saved=torch.load(path,weights_only=True)
        restored=ReleaseReplay(self.c);restored.load_state_dict(saved)
        self.assertEqual(restored.statistics(),self.r.statistics())
        random.seed(123);a=self.r.sample(1,'cpu')
        random.seed(123);b=restored.sample(1,'cpu')
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_window_has_tenfold_priority_and_chunk_additivity(self):
        self.populate();batch=self.r.sample(1,'cpu')
        # Extend the tiny fixture without introducing hidden-state/model dependencies.
        for key,value in list(batch.items()):
            if value.ndim>=2 and value.shape[1]==2:
                batch[key]=value[:,0:1].expand(-1,12,*value.shape[2:]).clone()
        batch['valid'].fill_(1);batch['basket_phase'].fill_(1)
        batch['basket_throw_window'].zero_();batch['basket_throw_window'][:,0]=1
        batch['target'].zero_()
        config=dict(self.c,ablation='none',basket_phase_weight=0.,basket_carry_precision_weight=0.)
        model=Student(config);lengths=batch['valid'].sum(1)
        basket=int(torch.nonzero(batch['task_id']==3)[0])
        key=torch.zeros(21,12,20);key[basket,0]=.4
        background=torch.zeros_like(key);background[basket,11]=.4
        a=losses(model,batch,0,12,key,None,config,lengths)
        b=losses(model,batch,0,12,background,None,config,lengths)
        torch.testing.assert_close(a['basket_throw_precision_loss'],10*b['basket_throw_precision_loss'])
        left=losses(model,batch,0,5,key[:,:5],None,config,lengths)
        right=losses(model,batch,5,12,key[:,5:],None,config,lengths)
        torch.testing.assert_close(a['basket_throw_precision_loss'],left['basket_throw_precision_loss']+right['basket_throw_precision_loss'])
        torch.testing.assert_close(a['basket_throw_precision_loss'],a['basket_key_precision_loss']+a['basket_background_precision_loss'])

    def test_real_21_sequence_optimizer_update(self):
        self.populate();model=Student(self.c)
        result=optimize(model,torch.optim.Adam(model.parameters(),lr=1e-4),self.r.sample(1,'cpu'),self.c)
        self.assertEqual(result['basket_demo_sequences'],2.)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in result.values()))
        self.assertIsNotNone(model.basket_head[-1].weight.grad)
        self.assertIsNotNone(model.basket_phase_head[-1].weight.grad)

    def test_collector_records_complete_teacher_execution_and_release(self):
        collector=Collector.__new__(Collector)
        collector.config=self.c;collector.calibrating=False;collector.teacher_fraction=1.
        collector.student=type('Student',(),{'eval':lambda self:None})()
        packet={k:np.zeros((1,*shape),np.float32) for k,shape in dict(
            proprio=(36,),context=(10,),object_target=(6,),object_valid=(6,),
            world_position=(3,),basket_target=(3,)).items()}
        packet.update(depth=np.zeros((1,2,160,160),np.uint8),basket_valid=np.ones(1,np.float32),
            basket_phase=np.zeros(1,np.float32),teacher_obs=np.zeros((1,66),np.float32),object_name=np.array(['tennis_ball']))
        packet['context'][0,0]=1.
        class Pool:
            obs=packet
            steps=0
            def step_async(self,action):pass
            def step_wait(self):
                self.steps+=1;done=self.steps==2
                self.obs=copy.deepcopy(packet);self.obs['basket_phase'].fill(1.)
                return self.obs,np.zeros(1),np.array([done]),[dict(module_hand_contact=True,
                    released=done,purposeful_launch=done,basket_region_hit=done)]
        collector.pools={'basket':Pool()};collector.pending={'basket':[[]]}
        collector.previous={'basket':np.zeros((1,20),np.float32)}
        collector.hidden={'basket':torch.zeros(1,1,256)};collector.basket_episode_teacher=None
        collector.adapters={'basket':ActionAdapter(self.c['tasks']['basket'])}
        collector.teachers={'basket':type('Teacher',(),{'predict':lambda self,obs:np.zeros((1,20),np.float32)})()}
        collector.replay=self.r
        with patch('distillation_visual_bridge.run.student_step',return_value=(np.zeros((1,20),np.float32),collector.hidden['basket'])):
            collector.collect(2)
        self.assertEqual(len(self.r.success),1)
        episode=self.r.success[0]
        torch.testing.assert_close(episode['teacher_executed'],torch.ones(2))
        torch.testing.assert_close(episode['release_confirmed'],torch.tensor([0.,1.]))
        self.assertEqual(collector.pending['basket'],[[]])


if __name__=='__main__':unittest.main()
