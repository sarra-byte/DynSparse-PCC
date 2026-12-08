"""Dependency-aware global L1 structured pruning for the supplied PCGCv2 architecture.
CPU inference only. Preserve latent width, scalar classifiers and spatial operations.
"""
import math
import torch
import MinkowskiEngine as ME
from autoencoder import Encoder, Decoder, InceptionResNet

@torch.no_grad()
def prune_global_l1(model, ratio, mode):
    if not 0 <= ratio < 1 or mode not in ('mask','physical'):
        raise ValueError('Invalid ratio or mode')
    if not isinstance(model.encoder, Encoder) or not isinstance(model.decoder, Decoder):
        raise TypeError('Unsupported architecture')
    layers = {n:m for n,m in model.named_modules() if isinstance(m,(ME.MinkowskiConvolution, ME.MinkowskiGenerativeConvolutionTranspose, ME.MinkowskiConvolutionTranspose))}
    ins={n:torch.arange(m.in_channels) for n,m in layers.items()}
    outs={n:torch.arange(m.out_channels) for n,m in layers.items()}
    groups=[]
    # A group owns a logical feature axis; producer/consumer slices share indices.
    def group(width, producers, consumers):
        groups.append((width,producers,consumers))
    def chain(a,b):
        group(layers[a].out_channels,[(a,0)],[(b,0)])
    def stage(prefix, idx, producer, consumers):
        block=getattr(getattr(model,prefix),f'block{idx}')
        w=layers[producer].out_channels
        if w%2 or len(block)!=3: raise ValueError('Unexpected residual stage')
        all_consumers=[(n,0) for n in consumers]
        branches=[[],[]]
        for j,b in enumerate(block):
            if not isinstance(b,InceptionResNet): raise TypeError('Unexpected block')
            p=f'{prefix}.block{idx}.{j}.'
            chain(p+'conv0_0',p+'conv0_1'); chain(p+'conv1_0',p+'conv1_1'); chain(p+'conv1_1',p+'conv1_2')
            all_consumers += [(p+'conv0_0',0),(p+'conv1_0',0)]
            branches[0].append((p+'conv0_1',0)); branches[1].append((p+'conv1_2',0))
        for h in range(2):
            off=h*(w//2)
            groups.append((w//2,[(producer,off)]+branches[h],[(n,o+off) for n,o in all_consumers]))
    e='encoder.'; d='decoder.'
    chain(e+'conv0',e+'down0')
    for i in range(3):
        stage('encoder',i,e+f'down{i}',[e+f'conv{i+1}'])
        if i<2: chain(e+f'conv{i+1}',e+f'down{i+1}')
        chain(d+f'up{i}',d+f'conv{i}')
        stage('decoder',i,d+f'conv{i}',[d+f'conv{i}_cls']+([d+f'up{i+1}'] if i<2 else []))
    # Raw filter L1; average over tied producers, never use consumer weights.
    candidates=[]; total=0; covered_out=set(); covered_in=set()
    for g,(w,pp,cc) in enumerate(groups):
        scores=[]
        for n,o in pp:
            m=layers[n]; assert 0<=o and o+w<=m.out_channels
            for j in range(o,o+w):
                if (n,j) in covered_out: raise RuntimeError('Duplicate producer axis')
                covered_out.add((n,j))
            scores.append(m.kernel[...,o:o+w].abs().reshape(-1,w).sum(0).double())
        for n,o in cc:
            assert 0<=o and o+w<=layers[n].in_channels
            for j in range(o,o+w):
                if (n,j) in covered_in: raise RuntimeError('Duplicate consumer axis')
                covered_in.add((n,j))
        s=torch.stack(scores).mean(0)
        if not torch.isfinite(s).all(): raise ValueError('Nonfinite L1 score')
        candidates.extend((float(v),g,j) for j,v in enumerate(s)); total+=w
    # Fail closed if architecture has unexpected convolution axes.
    protected_out={'encoder.conv3','decoder.conv0_cls','decoder.conv1_cls','decoder.conv2_cls'}
    protected_in={'encoder.conv0','decoder.up0'}
    if covered_out != {(n,j) for n,m in layers.items() if n not in protected_out for j in range(m.out_channels)} or covered_in != {(n,j) for n,m in layers.items() if n not in protected_in for j in range(m.in_channels)}:
        raise RuntimeError('Unexpected convolution topology')
    drops=[set() for _ in groups]; target=math.floor(total*ratio)
    removed=0
    for _,g,j in sorted(candidates):
        if removed==target: break
        if len(drops[g])>=groups[g][0]-1: continue
        drops[g].add(j); removed+=1
    if removed!=target: raise ValueError('Requested ratio exceeds feasible budget')
    for (_,pp,cc),drop in zip(groups,drops):
        for n,o in pp:
            outs[n]=outs[n][~torch.tensor([int(j)-o in drop for j in outs[n]],dtype=torch.bool)]
        for n,o in cc:
            ins[n]=ins[n][~torch.tensor([int(j)-o in drop for j in ins[n]],dtype=torch.bool)]
    for n in list(layers):
        m=layers.pop(n); ii,oo=ins[n],outs[n]
        if len(ii)==m.in_channels and len(oo)==m.out_channels: continue
        if mode=='mask':
            im=torch.ones(m.in_channels,dtype=torch.bool); im[ii]=False
            om=torch.ones(m.out_channels,dtype=torch.bool); om[oo]=False
            m.kernel[...,im,:]=0; m.kernel[...,om]=0
            if m.bias is not None: m.bias[...,om]=0
        else:
            # Same convolution class and kernel generator preserve stride, dilation,
            # region and generative transpose semantics. Copy in bounded slices.
            new=type(m)(len(ii),len(oo),kernel_size=m.kernel_generator.kernel_size,stride=m.kernel_generator.kernel_stride,dilation=m.kernel_generator.kernel_dilation,kernel_generator=m.kernel_generator,bias=m.bias is not None,dimension=3)
            if tuple(new.kernel.shape)!=(*m.kernel.shape[:-2],len(ii),len(oo)) or new.is_transpose!=m.is_transpose:
                raise RuntimeError('Unexpected convolution layout')
            for dst,src in enumerate(ii.tolist()): new.kernel[...,dst,:].copy_(m.kernel[...,src,:].index_select(-1,oo))
            if m.bias is not None: new.bias.copy_(m.bias.index_select(-1,oo))
            parent,attr=n.rsplit('.',1); obj=model
            for part in parent.split('.'): obj=getattr(obj,part)
            setattr(obj,attr,new.eval())
    return dict(eligible_channels=total,selected_removed_channels=removed,physical_removed_channels=removed if mode=='physical' else 0,masked_channels=removed if mode=='mask' else 0)
