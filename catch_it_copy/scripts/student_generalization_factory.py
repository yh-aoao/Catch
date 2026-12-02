"""Evaluation-only factory for held-out identities; training factories stay unchanged."""
def make_catch(throw_shape=None, **kwargs):
    if kwargs['object_motion']=='throw':
        from ycb_objects.throw_unseen import make_throw_unseen
        return make_throw_unseen(throw_shape, **kwargs)
    from gym_dcmm.envs.object_benchmark import make_object_benchmark
    return make_object_benchmark(**kwargs)
