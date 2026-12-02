"""Complete Basket sequences beginning at the actual Catch handoff."""
import json
import hashlib
from pathlib import Path
import numpy as np

SCHEMA='student_catch_release_demo_v1'
KEYS=('depth','proprio','previous','target','time')

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save_episode(directory,episode,rows,metadata):
    if not rows:return None
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/('demo_%06d.npz'%episode)
    if path.exists():raise FileExistsError(path)
    arrays={k:np.stack([r[k] for r in rows]) for k in KEYS}
    meta=dict(metadata,schema=SCHEMA)
    validate(arrays,meta)
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,**arrays,metadata=np.asarray(json.dumps(meta,ensure_ascii=False)))
    temp.replace(path)
    return str(path)


def validate(arrays,meta):
    if meta.get('schema')!=SCHEMA:raise ValueError('Unknown demonstration schema')
    n=len(arrays['time'])
    if n<1:raise ValueError('Empty episode')
    for key in KEYS:
        a=arrays[key]
        if len(a)!=n or not np.isfinite(a).all():raise ValueError('Nonfinite/mismatched '+key)
    if arrays['proprio'].shape!=(n,36) or arrays['previous'].shape!=(n,20) or arrays['target'].shape!=(n,20):raise ValueError('Invalid action/proprioception dimensions')
    if arrays['depth'].ndim!=4 or arrays['depth'].shape[1:]!=(2,160,160):raise ValueError('Expected two 160x160 depth views')
    if (arrays['depth']<0).any() or (arrays['depth']>1).any():raise ValueError('Depth must use fixed [0,1] normalization')
    if np.abs(arrays['previous']).max()>1.00001 or np.abs(arrays['target']).max()>1.00001:raise ValueError('Expected normalized actions')
    if arrays['previous'][0].any():raise ValueError('Basket sequence must begin at the zero-previous-action handoff')
    if n>1 and (np.diff(arrays['time'])<=0).any():raise ValueError('Simulation timestamps must increase')
    if not meta.get('handoff',{}).get('physics_preserved'):raise ValueError('No verified physical handoff')


def load_episode(path):
    with np.load(path,allow_pickle=False) as f:
        a={k:f[k].copy() for k in KEYS};meta=json.loads(str(f['metadata'].item()))
    validate(a,meta)
    return a,meta


def group_id(meta):
    handoff=meta['handoff']
    value=handoff.get('paired_state_sha256') or handoff.get('after')
    if not value:raise ValueError('Missing handoff identity')
    return value


def split_groups(groups,seed,validation_fraction):
    if not 0<validation_fraction<1:raise ValueError('Validation fraction must be in (0,1)')
    unique=sorted(set(groups))
    if len(unique)<2:raise ValueError('Need at least two different successful catch states')
    rng=np.random.default_rng(seed);rng.shuffle(unique)
    count=max(1,min(len(unique)-1,int(round(len(unique)*validation_fraction))))
    validation=set(unique[:count])
    return [i for i,g in enumerate(groups) if g not in validation],[i for i,g in enumerate(groups) if g in validation]


def frame_weights(arrays,meta,key_weight=3.):
    w=np.ones(len(arrays['time']),np.float32)
    phases=meta.get('teacher_phase_sequence')
    if meta.get('label_teacher_head')=='auto' and phases is not None:
        phases=np.asarray(phases)
        if phases.shape!=(len(w),) or not np.isin(phases,[0,1]).all():raise ValueError('Invalid teacher phase sequence')
        # Equal total frame weight for navigation/carry and throw when both exist.
        unique=np.unique(phases)
        for phase in unique:
            mask=phases==phase
            w[mask]=len(w)/(len(unique)*mask.sum())
    details=meta.get('release_anywhere_details')
    if details:
        t=float(details['release_time']);key=(arrays['time']>=t-.20)&(arrays['time']<=t+.10)
        w[key]*=key_weight
    return w/w.mean()
