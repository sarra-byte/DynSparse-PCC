"""Internal channel pruning for upstream PCGCv2. CPU, inference only."""
import math
import torch
import MinkowskiEngine as ME
from autoencoder import InceptionResNet


def score(a,b):
    return a.kernel.detach().abs().reshape(-1,a.out_channels).sum(0) * b.kernel.detach().abs().reshape(-1,b.in_channels,b.out_channels).sum((0,2))


def narrow(m, ins, outs, k):
    n=ME.MinkowskiConvolution(len(ins),len(outs),kernel_size=k,stride=1,bias=m.bias is not None,dimension=3)
    with torch.no_grad():
        expected=(*m.kernel.shape[:-2],len(ins),len(outs))
        if expected != tuple(n.kernel.shape): raise RuntimeError('Unexpected Minkowski kernel layout')
        # Copy one input channel at a time, preserving exact weights and order.
        for dst,src in enumerate(ins.tolist()):
            n.kernel[...,dst,:].copy_(m.kernel[...,src,:].index_select(-1,outs))
        if m.bias is not None: n.bias.copy_(m.bias.index_select(-1,outs))
    return n.eval()


@torch.no_grad()
def prune(model, ratio, mode):
    if not 0 <= ratio < 1: raise ValueError('ratio must be in [0,1)')
    total=removed=0
    # Snapshot blocks only: do not retain every replaced convolution.
    modules = [(name, block) for name, block in model.named_modules() if isinstance(block,InceptionResNet)] if mode=='physical' else list(model.named_modules())
    for name, block in modules:
        if not isinstance(block,InceptionResNet): continue
        names=['conv0_0','conv0_1','conv1_0','conv1_1','conv1_2']
        layers={n:getattr(block,n) for n in names}
        ins={n:torch.arange(m.in_channels) for n,m in layers.items()}
        outs={n:torch.arange(m.out_channels) for n,m in layers.items()}
        for a,b in [('conv0_0','conv0_1'),('conv1_0','conv1_1'),('conv1_1','conv1_2')]:
            c=layers[a].out_channels; drop=min(c-1,int(math.floor(c*ratio)))
            scores=score(layers[a],layers[b]); ranked=sorted(range(c),key=lambda i:(-float(scores[i]),i))
            keep=torch.tensor(sorted(ranked[:c-drop]),dtype=torch.long)
            outs[a]=keep; ins[b]=keep; total+=c; removed+=drop
        for n,k in zip(names,[3,3,1,3,1]):
            m=layers.pop(n) if mode=='physical' else layers[n]
            if mode=='mask':
                im=torch.ones(m.in_channels,dtype=torch.bool); im[ins[n]]=False
                om=torch.ones(m.out_channels,dtype=torch.bool); om[outs[n]]=False
                m.kernel[...,im,:]=0; m.kernel[...,om]=0
                if m.bias is not None: m.bias[...,om]=0
            elif mode=='physical' and (len(ins[n])!=m.in_channels or len(outs[n])!=m.out_channels):
                setattr(block,n,narrow(m,ins[n],outs[n],k))
            elif mode not in ('physical','mask'): raise ValueError(mode)
            if mode=='physical': del m
    if not total: raise RuntimeError('No eligible InceptionResNet blocks found')
    return dict(eligible_channels=total,selected_removed_channels=removed,physical_removed_channels=removed if mode=='physical' else 0,masked_channels=removed if mode=='mask' else 0)


def geometry_score(x):
    """Exploratory scene-level proxy: occupancy in the bounding box of coarse cells."""
    c=x.C[:,1:].long(); coarse=torch.unique(c//8,dim=0)
    # Mean fine voxel occupancy per occupied coarse cell; not a validated complexity predictor.
    return float(len(c))/max(1,len(coarse))/512.0
