#!/usr/bin/env python3
"""Read-only structural analysis of PCGCv2 saved reconstructions (Python >=3.8)."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

RATIOS = (0.0625, 0.125, 0.25, 0.5)
FEATURES = ('density_count', 'surface_variation', 'planarity', 'roughness', 'linearity')
D1, D2 = 'mseF,PSNR (p2point)', 'mseF,PSNR (p2plane)'

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def load(p):
    from plyfile import PlyData
    v = PlyData.read(str(p))['vertex'].data
    x = np.column_stack([v[c] for c in ('x','y','z')]).astype(np.float64)
    if len(x)<33 or not np.isfinite(x).all(): raise ValueError('Invalid/small PLY: '+str(p))
    return x

def anchors(x,n,seed):
    return x[np.random.default_rng(seed).choice(len(x),min(n,len(x)),replace=False)]

def describe(x,q,k,r):
    if len(x)<k+1: raise ValueError("Too few points for k")
    tree=cKDTree(x); result={f:[] for f in FEATURES}
    for start in range(0,len(q),2048):
        a=q[start:start+2048]; _,idx=tree.query(a,k=k+1)
        # q is sampled from x; discard one zero-distance self neighbor.
        z=x[idx[:,1:]]; z=z-z.mean(axis=1,keepdims=True)
        cov=np.einsum('nki,nkj->nij',z,z)/k
        l=np.maximum(np.linalg.eigvalsh(cov),0); lo,mid,hi=l.T
        good=hi>0; den=np.where(good,hi,np.nan)
        result['density_count'].append(tree.query_ball_point(a,r,return_length=True)-1)
        result['surface_variation'].append(lo/np.where(good,l.sum(axis=1),np.nan))
        result['planarity'].append((mid-lo)/den)
        result['roughness'].append(np.sqrt(lo))
        result['linearity'].append((hi-mid)/den)
    return {f:np.concatenate(v) for f,v in result.items()}

def stats(x,features):
    d={'points':len(x)}
    for f,v in features.items():
        v=v[np.isfinite(v)]
        for name,fn in [('mean',np.mean),('median',np.median),('std',np.std),('p10',lambda a:np.percentile(a,10)),('p90',lambda a:np.percentile(a,90))]:
            d[f+'_'+name]=float(fn(v)) if len(v) else np.nan
    for g in (32,64,128):
        # Common original-relative cubic grid; do not clip outliers.
        inside=((x>=0)&(x<=1)).all(axis=1); ij=np.floor(x*g).astype(np.int64); ij[x==1]=g-1
        d['occupancy_'+str(g)]=len(np.unique(ij[inside],axis=0))/g**3
        d['outside_'+str(g)]=int((~inside).sum())
    return d

def locate(root,stem,method,ratio):
    tag='dense' if method=='Dense' else f'{ratio*100:g}pct'
    folder={'Dense':'dense','Interface':'physic','Global L1':'global_l1_physic'}[method]
    base=root/'results'/(stem+'-'+tag)/folder
    cfg=json.loads((base/'config.json').read_text())
    legacy = (stem == 'longdress_vox10_1300' and method == 'Interface' and cfg.get('mode') == 'static')
    if not legacy and cfg.get('mode') != ('dense' if method=='Dense' else 'physic'):
        raise ValueError('Wrong mode: '+str(base))
    if legacy:
        # Static alone is not proof of physical pruning. Require recorded structure.
        st = pd.read_csv(base/'pruning_structure.csv')
        expected = {0.0625:18, 0.125:63, 0.25:135, 0.5:270}[ratio]
        if (len(st)!=7 or set(st.rate)!=set(range(1,8)) or
            not np.isclose(st.ratio,ratio).all() or
            not (st.eligible_channels==540).all() or
            not (st.selected_removed_channels==expected).all() or
            not (st.physical_removed_channels==expected).all() or
            not (st.masked_channels==0).all() or
            not ((st.params>0)&(st.params<st.original_params)).all()):
            raise ValueError('Legacy physical pruning not verified: '+str(base))
        print('Verified legacy static physical pruning:',base,flush=True)
    if method!='Dense' and (cfg.get('method','interface')!=('global_l1' if method=='Global L1' else 'interface') or not np.isclose(float(cfg['ratio']),ratio)): raise ValueError('Wrong method/ratio: '+str(base))
    out=root/'output'/(stem+'-'+tag)/folder
    # Canonical reorganized output first; never mix files from two runs.
    p=Path(cfg['outdir']); p=p if p.is_absolute() else root/p
    def complete(d): return all((d/f'r{i}_dec.ply').is_file() for i in range(1,8))
    if complete(out) and complete(p) and out.resolve()!=p.resolve():
        if any(sha(out/f'r{i}_dec.ply')!=sha(p/f'r{i}_dec.ply') for i in range(1,8)):
            raise ValueError('Conflicting canonical and historical reconstructions: '+str(base))
    elif not complete(out) and complete(p): out=p
    raw=pd.read_csv(base/'raw.csv'); raw.columns=raw.columns.str.strip()
    if 'repeat' in raw.columns: raise ValueError('Expected aggregated raw.csv: '+str(base))
    if raw.rate.duplicated().any() or set(raw.rate)!=set(range(1,8)): raise ValueError('Missing/duplicate rates: '+str(base))
    if not (raw.repeats_completed==3).all() or int(cfg['repeats'])!=3: raise ValueError('Incomplete repeats: '+str(base))
    for c in (D1,D2,'bpp','output_points'):
        if not np.isfinite(pd.to_numeric(raw[c],errors='coerce')).all(): raise ValueError('Invalid '+c+': '+str(base))
    return cfg,out,raw.set_index('rate'),base

def verify(cfg,ref,digest):
    if cfg.get('input_sha256')!=digest: raise ValueError('Original SHA256 mismatch or missing hash')
    for key in ('res','rho','scaling_factor','checkpoint_sha256'):
        if key not in cfg or key not in ref or cfg[key]!=ref[key]: raise ValueError('Incompatible '+key)
    if not cfg['checkpoint_sha256'] or set(cfg['checkpoint_sha256'])!=set(map(str,range(1,8))): raise ValueError('Missing checkpoint hashes')

def saveplot(fig,path):
    fig.tight_layout(); fig.savefig(str(path)+'.png',dpi=200); fig.savefig(str(path)+'.pdf'); plt.close(fig)

def plots(out,df,local,originals):
    fs=list(FEATURES)+['points','occupancy_32','occupancy_64','occupancy_128']
    dest=out/'figures'
    for name in ('01_originals','02_structure','03_local_sensitivity','04_quality','05_correlations'):
        (dest/name).mkdir(parents=True,exist_ok=True)
    def page(pdf,fig,path):
        fig.tight_layout(); pdf.savefig(fig); fig.savefig(path,dpi=180); plt.close(fig)
    with PdfPages(dest/'01_originals.pdf') as pdf:
        fig,axes=plt.subplots(3,3,figsize=(15,10))
        for f,ax in zip(fs,axes.flat):
            col=f+'_mean' if f in FEATURES else f
            ax.bar(originals.index.str.split('_').str[0],originals[col]); ax.set_title(col); ax.tick_params(axis='x',rotation=45); ax.grid(axis='y',alpha=.2)
        page(pdf,fig,dest/'01_originals'/'comparison.png')
    with PdfPages(dest/'02_structure.pdf') as structural, PdfPages(dest/'03_local_sensitivity.pdf') as sensitivity, PdfPages(dest/'04_quality.pdf') as quality:
        for scene,g in df.groupby('scene'):
            orig=originals.loc[scene]
            for method in ('Interface','Global L1'):
                h=g[g.method.isin(['Dense',method])]
                for delta in (False,True):
                    fig,axes=plt.subplots(3,3,figsize=(15,10)); fig.suptitle(f'{scene} | {method} | '+('Change vs Dense' if delta else 'Original and reconstructions'))
                    for f,ax in zip(fs,axes.flat):
                        col=f+'_mean' if f in FEATURES else f
                        ax.axhline(0 if delta else orig[col],color='gray',ls=':',label='Zero change' if delta else 'Original')
                        for (m,r),v in h.groupby(['method','ratio']):
                            v=v.sort_values('rate'); ax.plot(v.rate,v['delta_vs_dense_'+col if delta else col],marker='o',label=f'{m} {r*100:g}%')
                        ax.set(title=col,xlabel='Checkpoint',xticks=range(1,8)); ax.grid(alpha=.2)
                    axes.flat[0].legend(fontsize=7); page(structural,fig,dest/'02_structure'/f'{scene}_{method.replace(" ","_")}_{"delta" if delta else "absolute"}.png')
                fig,axes=plt.subplots(2,3,figsize=(15,8)); fig.suptitle(f'{scene} | {method} | Extra local distance: high minus low feature band')
                for f,ax in zip(FEATURES,axes.flat):
                    j=local[(local.scene==scene)&(local.method==method)&(local.feature==f)]
                    for r,v in j.groupby('ratio'):
                        w=v.pivot(index='rate',columns='band',values='extra_error_mean')
                        if {'high','low'}<=set(w.columns): ax.plot(w.index,w.high-w.low,marker='o',label=f'{r*100:g}%')
                    ax.axhline(0,color='gray',ls=':'); ax.set(title=f,xlabel='Checkpoint',ylabel='Normalized distance contrast',xticks=range(1,8)); ax.grid(alpha=.2)
                axes.flat[-1].axis('off'); handles,labels=axes.flat[0].get_legend_handles_labels()
                if handles: axes.flat[-1].legend(handles,labels,loc='center')
                page(sensitivity,fig,dest/'03_local_sensitivity'/f'{scene}_{method.replace(" ","_")}.png')
            fig,axes=plt.subplots(1,2,figsize=(13,5)); fig.suptitle(scene)
            for metric,ax in zip(('psnr_d1','psnr_d2'),axes):
                for (m,r),v in g.groupby(['method','ratio']):
                    v=v.sort_values('rate'); ax.plot(v.bpp,v[metric],marker='o',label=f'{m} {r*100:g}%')
                ax.set(xlabel='Bits/point',ylabel=metric+' (dB)'); ax.grid(alpha=.2)
            axes[0].legend(fontsize=7); page(quality,fig,dest/'04_quality'/f'{scene}.png')
    pr=df[df.method!='Dense']; correlations=[]
    for (m,r,rate),g in pr.groupby(['method','ratio','rate']):
        for f in fs:
            col=f+'_mean' if f in FEATURES else f
            for target in ('loss_d1','loss_d2'):
                a=g[['scene',target]].join(originals[[col]],on='scene').dropna()
                rho=np.nan
                if len(a)>=3 and a[col].nunique()>1 and a[target].nunique()>1: rho=float(spearmanr(a[col],a[target])[0])
                correlations.append(dict(method=m,ratio=r,rate=rate,feature=col,target=target,n_scenes=len(a),spearman_rho=rho))
    pd.DataFrame(correlations).to_csv(out/'correlations.csv',index=False)
    with PdfPages(dest/'05_correlations.pdf') as pdf:
        for target in ('loss_d1','loss_d2'):
            fig,axes=plt.subplots(3,3,figsize=(15,10)); fig.suptitle(f'R7 | 50% | {target} | exploratory')
            for f,ax in zip(fs,axes.flat):
                col=f+'_mean' if f in FEATURES else f
                for m,g in pr[(pr.rate==7)&(pr.ratio==.5)].groupby('method'):
                    v=g.join(originals[[col]].rename(columns={col:'original_feature'}),on='scene'); ax.scatter(v.original_feature,v[target],label=m)
                    for _,row in v.iterrows(): ax.annotate(row.scene.split('_')[0],(row.original_feature,row[target]),fontsize=7)
                ax.set(xlabel=col,ylabel=target+' (dB)'); ax.grid(alpha=.2)
            axes.flat[0].legend(fontsize=7); page(pdf,fig,dest/'05_correlations'/f'{target}.png')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--dataset',type=Path,default=Path('Dataset/testdata')); p.add_argument('--scenes',nargs='+'); p.add_argument('--out',type=Path,default=Path('results/structural_analysis')); p.add_argument('--samples',type=int,default=20000); p.add_argument('--k',type=int,default=32); p.add_argument('--radius',type=float,default=.01); p.add_argument('--seed',type=int,default=42); p.add_argument('--check-only',action='store_true'); a=p.parse_args()
    if a.scenes is None:
        a.scenes=sorted(p.parent.parent.name[:-6] for p in (a.root/'results').glob('*-dense/dense/config.json'))
        print('Detected scenes:', ', '.join(a.scenes),flush=True)
    if not a.scenes or len(set(a.scenes))!=len(a.scenes) or a.samples<100 or a.k<3 or a.radius<=0: p.error('Invalid scenes or parameters')
    root=a.root.resolve(); dataset=(root/a.dataset).resolve(); out=(root/a.out).resolve()
    if out.exists() and not a.check_only: p.error('Output already exists; choose a new --out (no overwrite)')
    plans=[]; errors=[]
    for scene in a.scenes:
        try:
            matches=list(dataset.rglob(scene+'.ply'))
            if len(matches)!=1: raise ValueError('Expected exactly one original: '+str(matches))
            orig=matches[0]; digest=sha(orig); ref,_,_,_=locate(root,scene,'Dense',0)
            runs=[]
            for m,r in [('Dense',0)]+[(m,r) for m in ('Interface','Global L1') for r in RATIOS]:
                cfg,folder,raw,base=locate(root,scene,m,r); verify(cfg,ref,digest)
                for rate in range(1,8):
                    ply=folder/f'r{rate}_dec.ply'
                    if not ply.is_file(): raise ValueError('Missing reconstruction: '+str(ply))
                    runs.append((m,r,rate,ply,raw.loc[rate],base,cfg.get('energy_protocol_revision','legacy')))
            plans.append((scene,orig,digest,runs))
        except Exception as e: errors.append(f'{scene}: {e}')
    if errors: raise SystemExit('Preflight failed; no analysis written:\n'+'\n'.join(errors))
    if a.check_only:
        print(f'Preflight OK: {len(plans)} scenes, {sum(len(v[3]) for v in plans)} reconstructions'); return
    out.mkdir(parents=True); (out/'figures').mkdir(); (out/'settings.json').write_text(json.dumps({**vars(a),'root':str(root),'dataset':str(dataset),'out':str(out),'normalization':'original bounding box minimum and maximum side; common transform for all reconstructions','ply_policy':'saved reconstruction per rate, not replicate average'},default=str,indent=2))
    originals=[]; rows=[]; local=[]; audit=[]
    for scene,orig,digest,runs in plans:
        print('Analyzing',scene,flush=True); x=load(orig); origin=x.min(axis=0); scale=float(np.ptp(x,axis=0).max())
        if scale<=0: raise ValueError('Degenerate original')
        x=(x-origin)/scale; q=anchors(x,a.samples,a.seed); fx=describe(x,q,a.k,a.radius); sx=stats(x,fx); originals.append(dict(scene=scene,original_sha256=digest,scale=scale,sample_count=len(q),**sx)); xt=cKDTree(x)
        bands={}
        for f,v in fx.items():
            valid=np.isfinite(v)
            if valid.sum()<4: continue
            low,high=np.quantile(v[valid],[.25,.75])
            if low<high: bands[f]={'low':valid&(v<=low),'high':valid&(v>=high)}
        dense={}
        for m,r,rate,ply,raw,base,protocol in runs:
            y=(load(ply)-origin)/scale
            if len(y)<a.k+1 or len(x)<a.k+1: raise ValueError('Too few points for k')
            if float(len(y))!=float(raw.output_points): raise ValueError('Saved PLY point count differs from CSV median: '+str(ply))
            sy=stats(y,describe(y,anchors(y,a.samples,a.seed),a.k,a.radius)); err=cKDTree(y).query(q,k=1)[0]; reverse=xt.query(anchors(y,a.samples,a.seed),k=1)[0]
            rec=dict(scene=scene,method=m,ratio=r,rate=rate,bpp=float(raw.bpp),psnr_d1=float(raw[D1]),psnr_d2=float(raw[D2]),forward_rmse=float(np.sqrt(np.mean(err**2))),reverse_rmse=float(np.sqrt(np.mean(reverse**2))),**sy)
            if m=='Dense': dense[rate]=(rec,err)
            d,de=dense[rate]; rec.update(loss_d1=d['psnr_d1']-rec['psnr_d1'],loss_d2=d['psnr_d2']-rec['psnr_d2'],delta_bpp=rec['bpp']-d['bpp'])
            for key in sy: rec['delta_vs_dense_'+key]=sy[key]-d[key]; rec['delta_vs_original_'+key]=sy[key]-sx[key]
            rows.append(rec); audit.append(dict(scene=scene,method=m,ratio=r,rate=rate,ply=str(ply),ply_sha256=sha(ply),csv=str(base/'raw.csv'),csv_sha256=sha(base/'raw.csv'),config=str(base/'config.json'),config_sha256=sha(base/'config.json'),energy_protocol=protocol,source_mode=json.loads((base/'config.json').read_text()).get('mode'),point_count_checked=True))
            if m!='Dense':
                for f,bb in bands.items():
                    for band,mask in bb.items():
                        local.append(dict(scene=scene,method=m,ratio=r,rate=rate,feature=f,band=band,n=int(mask.sum()),original_feature_mean=float(fx[f][mask].mean()),dense_error_mean=float(de[mask].mean()),pruned_error_mean=float(err[mask].mean()),extra_error_mean=float((err[mask]-de[mask]).mean())))
            print(f'  {m} {r*100:g}% R{rate}',flush=True)
        # Incremental output: completed scenes only; no silent missing values.
        pd.DataFrame(originals).to_csv(out/'original_features.csv',index=False); pd.DataFrame(rows).to_csv(out/'reconstruction_features.csv',index=False); pd.DataFrame(local,columns=['scene','method','ratio','rate','feature','band','n','original_feature_mean','dense_error_mean','pruned_error_mean','extra_error_mean']).to_csv(out/'local_sensitivity.csv',index=False); pd.DataFrame(audit).to_csv(out/'audit.csv',index=False)
    df=pd.DataFrame(rows); loc=pd.DataFrame(local,columns=['scene','method','ratio','rate','feature','band','n','original_feature_mean','dense_error_mean','pruned_error_mean','extra_error_mean']); plots(out,df,loc,pd.DataFrame(originals).set_index('scene')); (out/'COMPLETE.txt').write_text(f'{len(plans)} scenes; {len(rows)} reconstructions analyzed.\n'); print('Complete:',out)

if __name__=='__main__': main()
