"""Continue a Bridge student by training ONLY its Basket head on real-catch teacher labels.

The frozen CNN/GRU runs complete post-catch sequences from h=0 once; training
then uses cached recurrent features. No simulator or teacher is needed here.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from .data import load_episode,digest,group_id,split_groups,frame_weights

RESUME_SCHEMA='student_catch_release_head_resume_v1'


def atomic_save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)


def group_mean(x):
    return sum(x[...,a:b].mean(-1) for a,b in ((0,2),(2,8),(8,20)))/3


def head_loss(head,features,target,weights,mse_weight):
    logits=head(features)
    bce=group_mean(2*F.binary_cross_entropy_with_logits(2*logits,(target+1)/2,reduction='none'))
    mse=group_mean((logits.tanh()-target).square())
    return ((bce+mse_weight*mse)*weights).mean(),(mse*weights).mean()


@torch.no_grad()
def encode_sequence(student,arrays,device,chunk):
    hidden=None;parts=[];capture=[]
    hook=student.basket_head.register_forward_pre_hook(lambda module,args:capture.append(args[0].detach()))
    try:
        for begin in range(0,len(arrays['time']),chunk):
            end=min(len(arrays['time']),begin+chunk)
            def tensor(key):return torch.as_tensor(arrays[key][begin:end],device=device)[None]
            context=torch.zeros(1,end-begin,10,device=device);context[...,0]=1.
            _,hidden,_=student(tensor('depth'),tensor('proprio'),tensor('previous'),context,hidden)
            if len(capture)!=1:raise RuntimeError('Unexpected Basket head invocation')
            parts.append(capture.pop().squeeze(0).float().cpu().numpy())
        return np.concatenate(parts)
    finally:hook.remove()


@torch.no_grad()
def validate(head,episodes,indices,device):
    values=[]
    for i in indices:
        e=episodes[i];total=0.
        for begin in range(0,len(e['features']),256):
            x=torch.as_tensor(e['features'][begin:begin+256],device=device)
            y=torch.as_tensor(e['target'][begin:begin+256],device=device)
            w=torch.as_tensor(e['weight'][begin:begin+256],device=device)
            total+=float((group_mean((head(x).tanh()-y).square())*w).sum())
        values.append(total/len(e['features']))
    return float(np.mean(values))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-checkpoint',type=Path,required=True)
    p.add_argument('--datasets',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path)
    p.add_argument('--device',default='cuda:0');p.add_argument('--updates',type=int,default=3000)
    p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--batch-episodes',type=int,default=8);p.add_argument('--frames-per-episode',type=int,default=16)
    p.add_argument('--feature-chunk',type=int,default=16);p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--save-every',type=int,default=500);p.add_argument('--seed',type=int,default=123)
    p.add_argument('--validation-fraction',type=float,default=.2)
    p.add_argument('--mse-weight',type=float,default=1.);p.add_argument('--anchor-weight',type=float,default=1e-4)
    p.add_argument('--key-weight',type=float,default=3.)
    p.add_argument('--include-student-failures',action='store_true')
    a=p.parse_args()
    if min(a.updates,a.batch_episodes,a.frames_per_episode,a.feature_chunk,a.eval_every,a.save_every)<1:p.error('Counts must be positive')
    if a.learning_rate<=0 or min(a.mse_weight,a.anchor_weight)<0 or a.key_weight<1:p.error('Invalid learning rate/loss weights')
    torch.set_num_threads(1);torch.manual_seed(a.seed);random.seed(a.seed)
    rng=np.random.default_rng(a.seed);device=torch.device(a.device)
    from distillation_visual_bridge.core import Student,SCHEMA
    initial=torch.load(a.init_checkpoint,map_location='cpu',weights_only=False)
    if initial.get('schema')!=SCHEMA:raise ValueError('Expected Bridge student checkpoint')
    config=initial['config'];init_hash=digest(a.init_checkpoint)
    student=Student(config).to(device);student.load_state_dict(initial['student'],strict=True)
    student.eval()
    for param in student.parameters():param.requires_grad_(False)
    for param in student.basket_head.parameters():param.requires_grad_(True)
    baseline={k:v.detach().cpu().clone() for k,v in student.state_dict().items()}
    anchor={k:v.detach().clone() for k,v in student.basket_head.named_parameters()}
    paths=sorted(set(f.resolve() for folder in a.datasets for f in folder.rglob('demo_*.npz')))
    if not paths:raise ValueError('No demo_*.npz files found')
    manifest=[]
    for path in paths:
        arrays,meta=load_episode(path)
        if meta['teacher_sha256']!=config['tasks']['basket']['sha256']:raise ValueError('Wrong label teacher: '+str(path))
        if meta['vision']!=config['vision'] or meta['model']!=config['model']:raise ValueError('Incompatible visual/model contract: '+str(path))
        if meta.get('object')!='tennis_ball' or meta.get('label_teacher_head') not in ('throw','auto'):raise ValueError('Expected tennis-ball auto/throw teacher labels')
        success=bool(meta.get('release_anywhere') or meta.get('hit'))
        if not success and not (a.include_student_failures and meta.get('executing_controller')=='student'):continue
        manifest.append(dict(path=str(path),sha256=digest(path),group=group_id(meta),frames=len(arrays['time']),success=success,controller=meta['executing_controller'],label_teacher_head=meta['label_teacher_head']))
    if not manifest:raise ValueError('No usable demonstrations after filtering')
    label_modes=sorted({item['label_teacher_head'] for item in manifest})
    if len(label_modes)>1:raise ValueError('Do not mix forced-throw and full-auto demonstrations in this run')
    print('Teacher label routing:',label_modes[0],flush=True)
    train_indices,val_indices=split_groups([e['group'] for e in manifest],a.seed,a.validation_fraction)
    data_hash=hashlib.sha256(json.dumps(sorted((e['sha256'],e['group']) for e in manifest)).encode()).hexdigest()
    contract=dict(initial_sha256=init_hash,dataset_sha256=data_hash,learning_rate=a.learning_rate,
        batch_episodes=a.batch_episodes,frames_per_episode=a.frames_per_episode,seed=a.seed,
        validation_fraction=a.validation_fraction,mse_weight=a.mse_weight,anchor_weight=a.anchor_weight,
        key_weight=a.key_weight,include_student_failures=a.include_student_failures,trainable='basket_head_only')
    resume_saved=None
    if a.resume:
        resume_saved=torch.load(a.resume,map_location='cpu',weights_only=False)
        if resume_saved.get('schema')!=RESUME_SCHEMA or resume_saved['contract']!=contract:raise ValueError('Specialization resume contract differs')
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=bool(a.resume))
    cache=a.output/'features';cache.mkdir(exist_ok=True)
    episodes=[]
    for i,item in enumerate(manifest):
        path=Path(item['path']);cache_file=cache/('features_'+item['sha256']+'.npz')
        arrays,meta=load_episode(path)
        if cache_file.exists():
            with np.load(cache_file,allow_pickle=False) as f:
                if str(f['initial_sha256'].item())!=init_hash:raise ValueError('Feature cache was created by another initial model')
                features=f['features'].copy()
        else:
            features=encode_sequence(student,arrays,device,a.feature_chunk)
            tmp=cache_file.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,features=features,initial_sha256=np.asarray(init_hash))
            tmp.replace(cache_file)
        episodes.append(dict(features=features,target=arrays['target'].astype(np.float32),weight=frame_weights(arrays,meta,a.key_weight)))
        if (i+1)%20==0 or i+1==len(manifest):print('Encoded sequences {}/{}'.format(i+1,len(manifest)),flush=True)
    for i,item in enumerate(manifest):item['split']='train' if i in train_indices else 'validation'
    (a.output/'dataset_manifest.json').write_text(json.dumps(dict(contract=contract,sequences=manifest),indent=2))
    optimizer=torch.optim.Adam(student.basket_head.parameters(),lr=a.learning_rate)
    start=0;best=float('inf')
    if a.resume:
        saved=resume_saved
        student.load_state_dict(saved['student'],strict=True);optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key,value in state.items():
                if torch.is_tensor(value) and key!='step':state[key]=value.to(device)
        start=saved['update'];best=saved['best'];rng.bit_generator.state=saved['rng']
        if a.updates<=start:raise ValueError('--updates must exceed the saved update')
    def check_frozen():
        for key,value in student.state_dict().items():
            if not key.startswith('basket_head.') and not torch.equal(value.detach().cpu(),baseline[key]):
                raise RuntimeError('Frozen state changed: '+key)
    def package(update):
        check_frozen();out=dict(initial)
        out['student']={k:v.detach().cpu().clone() for k,v in student.state_dict().items()}
        info=dict(contract=contract,update=update,source_iteration=initial.get('iteration'),
                  train_sequences=len(train_indices),validation_sequences=len(val_indices),frozen_state_verified=True,
                  scope='Only Basket head changed; other task functions unchanged for identical input/history. Closed-loop release success not measured by this trainer.')
        out['specialization']=info;out['metadata']=copy.deepcopy(initial['metadata']);out['metadata']['catch_release_specialization']=info
        return out
    def save(update,val):
        nonlocal best
        value=package(update);atomic_save(a.output/'student_last.pth',value)
        if val<best:best=val;atomic_save(a.output/'student_best.pth',value)
        atomic_save(a.output/'resume_last.pth',dict(schema=RESUME_SCHEMA,student=value['student'],optimizer=optimizer.state_dict(),
            contract=contract,update=update,best=best,rng=rng.bit_generator.state))
        if update%a.save_every==0 or update==a.updates:atomic_save(a.output/('student_%06d.pth'%update),value)
    initial_val=validate(student.basket_head,episodes,val_indices,device)
    if not a.resume:save(0,initial_val)
    print('Head-only updates; train={} val={} initial_val_mse={:.6f}'.format(len(train_indices),len(val_indices),initial_val),flush=True)
    for update in range(start+1,a.updates+1):
        chosen=rng.choice(train_indices,size=a.batch_episodes,replace=True)
        x=[];y=[];w=[]
        for i in chosen:
            e=episodes[int(i)];indices=rng.integers(len(e['features']),size=a.frames_per_episode)
            x.append(e['features'][indices]);y.append(e['target'][indices]);w.append(e['weight'][indices])
        def tensor(values):return torch.as_tensor(np.concatenate(values),device=device)
        optimizer.zero_grad(set_to_none=True)
        loss,mse=head_loss(student.basket_head,tensor(x),tensor(y),tensor(w),a.mse_weight)
        penalty=sum((v-anchor[k]).square().mean() for k,v in student.basket_head.named_parameters())
        total=loss+a.anchor_weight*penalty;total.backward()
        torch.nn.utils.clip_grad_norm_(student.basket_head.parameters(),1.);optimizer.step()
        if update%a.eval_every==0 or update%a.save_every==0 or update==a.updates:
            val=validate(student.basket_head,episodes,val_indices,device)
            record=dict(update=update,loss=float(total.detach()),train_action_mse=float(mse.detach()),validation_action_mse=val)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            save(update,val);print(json.dumps(record),flush=True)
    check_frozen()

if __name__=='__main__':main()
