"""Optional complete-episode Basket demonstrations; no deployment inputs added."""
from collections import deque
import random
import numpy as np
import torch
from .core import Replay, TASKS

REPLAY_DEFAULTS = dict(ordinary_episodes=2, success_episodes=2,
                       success_capacity_frames=4096, minimum_success_episodes=8)
WINDOW_DEFAULTS = dict(start_steps=10, before_release_steps=5,
                       after_release_steps=2, background_weight=.1)


def throw_window(phase, release_confirmed, settings):
    """Future release events are labels computed after completion, never inputs."""
    result = torch.zeros_like(phase, dtype=torch.float32)
    throwing = torch.nonzero(phase >= .5).flatten()
    if not len(throwing):
        return result
    start = int(throwing[0])
    result[start:start + settings['start_steps']] = 1
    released = torch.nonzero((release_confirmed > .5) & (phase >= .5)).flatten()
    if len(released):
        release = int(released[0])
        begin = max(0, release - settings['before_release_steps'])
        end = release + settings['after_release_steps'] + 1
        result[begin:end] = 1
    return result * (phase >= .5)


class ReleaseReplay(Replay):
    keys = Replay.keys + ('basket_throw_window',)

    def __init__(self, config):
        super().__init__(config)
        self.settings = config['basket_release_replay']
        self.window = config['basket_release_window']
        self.success = deque()
        self.success_frames = 0

    def add(self, task, obj, rows, successful_teacher=False):
        episode = {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in Replay.keys}
        for key in ('teacher_executed', 'release_confirmed'):
            episode[key] = torch.from_numpy(np.stack([r[key] for r in rows]))
        episode['successful_teacher'] = bool(successful_teacher)
        self.add_episode(task + '/' + obj, episode)
        if successful_teacher:
            if task != 'basket':
                raise ValueError('Only Basket demonstrations belong in success replay')
            self._add_success(episode)

    def add_episode(self, key, episode):
        for name in ('teacher_executed', 'release_confirmed'):
            if name not in episode or len(episode[name]) != len(episode['depth']):
                raise ValueError('Release replay lacks complete execution metadata: ' + name)
        episode['basket_throw_window'] = throw_window(
            episode['basket_phase'], episode['release_confirmed'], self.window)
        super().add_episode(key, episode)

    def _add_success(self, episode):
        if (not episode.get('successful_teacher') or
                not bool((episode['context'][:, 0] == 1).all()) or
                not bool((episode['teacher_executed'] > .5).all()) or
                not bool(((episode['release_confirmed'] > .5) &
                          (episode['basket_phase'] >= .5)).any())):
            raise ValueError('Success replay requires a complete teacher-only, valid-release hit')
        length = len(episode['depth'])
        capacity = self.settings['success_capacity_frames']
        if length > capacity:
            raise ValueError('Successful demonstration exceeds replay capacity')
        while self.success_frames + length > capacity:
            self.success_frames -= len(self.success.popleft()['depth'])
        self.success.append(episode)
        self.success_frames += length

    def ready(self):
        return super().ready() and ('basket' not in self.tasks or len(self.success) >= self.settings['minimum_success_episodes'])

    def sample(self, per_object, device):
        if not self.ready():
            raise RuntimeError('Release replay needs all conditions and successful teacher demonstrations')
        if type(per_object) is not int or per_object < 1:
            raise ValueError('Need positive episodes per object')
        entries = []
        demonstration = []
        for index, (task, obj) in enumerate(self.groups):
            if task != 'basket':
                selected = [random.choice(self.data[task + '/' + obj]) for _ in range(per_object)]
                entries.extend((index, e) for e in selected)
                demonstration.extend([False] * len(selected))
                continue
            successes = random.sample(list(self.success), self.settings['success_episodes'])
            excluded = {id(e) for e in successes}
            ordinary = [e for e in self.data[task + '/' + obj] if id(e) not in excluded]
            if len(ordinary) < self.settings['ordinary_episodes']:
                # Early warmup may not contain enough distinct ordinary episodes yet.
                ordinary = list(self.data[task + '/' + obj])
            count = self.settings['ordinary_episodes']
            normal = (random.sample(ordinary, count) if len(ordinary) >= count else
                      [random.choice(ordinary) for _ in range(count)])
            entries.extend((index, e) for e in successes + normal)
            demonstration.extend([True] * len(successes) + [False] * len(normal))
        length = max(len(e['depth']) for _, e in entries)
        batch = {}
        for key in self.keys + ('future_target', 'future_valid'):
            example = entries[0][1][key]
            value = torch.zeros(len(entries), length, *example.shape[1:], dtype=example.dtype)
            for i, (_, e) in enumerate(entries):
                value[i, :len(e[key])] = e[key]
            batch[key] = value.to(device)
        valid = torch.zeros(len(entries), length, device=device)
        task_ids = [TASKS.index(self.groups[index][0]) for index, _ in entries]
        for i, (_, e) in enumerate(entries):
            valid[i, :len(e['depth'])] = 1
        # Equal task weights: 25% in a joint run, 100% for an independent student.
        weights = [1 / (len(self.tasks) * task_ids.count(t)) for t in task_ids]
        batch.update(valid=valid, weights=torch.tensor(weights, device=device),
                     task_id=torch.tensor(task_ids, device=device),
                     group_id=torch.tensor([i for i, _ in entries], device=device),
                     basket_demo=torch.tensor(demonstration, device=device))
        return batch

    def statistics(self):
        return dict(basket_success_episodes=len(self.success),
                    basket_success_frames=self.success_frames)

    def state_dict(self):
        return dict(ordinary=super().state_dict(), basket_success=list(self.success))

    def load_state_dict(self, saved):
        if set(saved) != {'ordinary', 'basket_success'}:
            raise ValueError('Expected a release-replay checkpoint; start a new experiment')
        super().load_state_dict(saved['ordinary'])
        self.success.clear()
        self.success_frames = 0
        for episode in saved['basket_success']:
            episode['basket_throw_window'] = throw_window(
                episode['basket_phase'], episode['release_confirmed'], self.window)
            self._add_success(episode)
