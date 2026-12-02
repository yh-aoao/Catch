"""Exact MuJoCo state archives; pickle files must only come from trusted runs.

Capture happens BEFORE task switching, target/PID resets, or scene removal.
Restore into the same catch environment implementation; Basket initialization is
intentionally a separate future training operation, not an implicit reset here.
"""
import copy
import hashlib
import os
import pickle
import random
from pathlib import Path
import tempfile

SCHEMA = 'student_real_catch_state_v1'
CONTROLLERS = ('steer_pid', 'drive_pid', 'arm_pid', 'hand_pid')
TARGETS = ('target_base_vel', 'target_arm_qpos', 'target_hand_qpos', 'steer_ang', 'drive_vel')


def _plain_state(value):
    import numpy as np
    if value is None or isinstance(value, (bool, int, float, str, bytes, np.ndarray, np.generic)):
        return True
    if isinstance(value, (tuple, list)):
        return all(_plain_state(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, (str, int, float, tuple)) and _plain_state(v) for k, v in value.items())
    return False


def _binary_model(model):
    import mujoco
    import numpy as np
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return buffer.tobytes()


def save(directory, episode, env, metadata, observation, previous_action, hidden):
    import mujoco
    import numpy as np
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ('state_%06d.pkl' % episode)
    if path.exists():
        raise FileExistsError(path)
    model, data = env.Dcmm.model, env.Dcmm.data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    physics = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, physics, spec)
    # Named plain attributes preserve task history without serializing live GL,
    # viewer, simulator pointers, or environment instances.
    env_fields = {k: copy.deepcopy(v) for k, v in vars(env).items() if _plain_state(v)}
    dcmm_fields = {k: copy.deepcopy(v) for k, v in vars(env.Dcmm).items() if _plain_state(v)}
    dcmm_fields.update({k: copy.deepcopy(getattr(env.Dcmm, k)) for k in TARGETS if hasattr(env.Dcmm, k)})
    controllers = {k: copy.deepcopy(getattr(env.Dcmm, k)) for k in CONTROLLERS}
    hidden_cpu = None if hidden is None else hidden.detach().cpu().clone()
    import torch
    saved = dict(torch_rng=torch.get_rng_state(), schema=SCHEMA, metadata=copy.deepcopy(metadata),
        mujoco_version=mujoco.__version__, numpy_version=np.__version__,
        env_class=type(env).__module__ + '.' + type(env).__qualname__,
        model_mjb=_binary_model(model), model_xml=env.Dcmm.model_xml_string,
        state_spec=int(spec), physics=physics,
        env_fields=env_fields, skipped_env_fields=sorted(set(vars(env))-set(env_fields)),
        dcmm_fields=dcmm_fields, controllers=controllers,
        action_buffer=copy.deepcopy(env.action_buffer),
        hold_detector=copy.deepcopy(env.hold_detector),
        arm_qpos=env.Dcmm.data_arm.qpos.copy(), arm_qvel=env.Dcmm.data_arm.qvel.copy(),
        observation=copy.deepcopy(observation), previous_action=previous_action.copy(),
        student_hidden=hidden_cpu, numpy_rng=np.random.get_state(), python_rng=random.getstate())
    blob = pickle.dumps(saved, protocol=4)
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as f:
        temp = Path(f.name)
        f.write(blob)
    try:
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():temp.unlink()
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(blob).hexdigest(),
                episode=episode, **metadata)


def load(path):
    # Local trusted pickle only: never load a downloaded/untrusted state bank.
    with Path(path).open('rb') as f:
        state = pickle.load(f)
    if state.get('schema') != SCHEMA:
        raise ValueError('Unsupported catch-state schema')
    return state


def restore_physics(state):
    """Rebuild exact saved model and integration state without stepping time."""
    import mujoco
    import numpy as np
    if state['mujoco_version'] != mujoco.__version__:
        raise ValueError('Use the same MuJoCo version as collection')
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'state.mjb'
        path.write_bytes(state['model_mjb'])
        model = mujoco.MjModel.from_binary_path(str(path))
    data = mujoco.MjData(model)
    spec = mujoco.mjtState(state['state_spec'])
    mujoco.mj_setState(model, data, state['physics'], spec)
    mujoco.mj_forward(model, data)
    mujoco.mj_setState(model, data, state['physics'], spec)
    actual = np.empty_like(state['physics'])
    mujoco.mj_getState(model, data, actual, spec)
    if not np.array_equal(actual, state['physics']):
        raise RuntimeError('Integration state failed exact restoration')
    return model, data


def restore_into(env, state):
    """Restore an already constructed matching Catch env, including servo history.

    Caller must close/recreate existing depth renderers after model replacement.
    Does not reset physics, PID, delays, RNG, goal, or episode clock.
    Basket task logic must be prepared explicitly by the later trainer.
    """
    import mujoco
    import numpy as np
    name = type(env).__module__ + '.' + type(env).__qualname__
    if name != state['env_class']:
        raise ValueError('Restore into matching Catch environment class: ' + state['env_class'])
    model, data = restore_physics(state)
    if (model.nq, model.nv, model.nu) != (env.Dcmm.model.nq, env.Dcmm.model.nv, env.Dcmm.model.nu):
        raise ValueError('Environment dimensions differ')
    env.Dcmm.model = model
    env.Dcmm.data = data
    env.Dcmm.model_xml_string = state['model_xml']
    for k, v in state['env_fields'].items():setattr(env, k, copy.deepcopy(v))
    for k, v in state['dcmm_fields'].items():setattr(env.Dcmm, k, copy.deepcopy(v))
    for k, v in state['controllers'].items():setattr(env.Dcmm, k, copy.deepcopy(v))
    env.action_buffer = copy.deepcopy(state['action_buffer'])
    env.hold_detector = copy.deepcopy(state['hold_detector'])
    env.Dcmm.data_arm.qpos[:] = state['arm_qpos']
    env.Dcmm.data_arm.qvel[:] = state['arm_qvel']
    mujoco.mj_forward(env.Dcmm.model_arm, env.Dcmm.data_arm)
    env.Dcmm.data_arm.qvel[:] = state['arm_qvel']
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    import torch
    torch.set_rng_state(state['torch_rng'])
    return copy.deepcopy(state['observation'])
