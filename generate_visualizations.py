#!/usr/bin/env python3
import argparse,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from plyfile import PlyData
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
FEATURES=('density_count','surface_variation','planarity','roughness','linearity')
labels=['Nombre de voisins','Variation de surface','Planéité','Rugosité','Linéarité']

# Historical V3 audit and means (not used to draw maps).
RECORDS = [('longdress_vox10_1300', 'Original', 'Dataset/testdata/8iVFB/longdress_vox10_1300.ply', 'd0be3142fa91df1624ae549dab6c83d28025296df3dc740161add4b57db1d70f', 857966, [378.80685, 0.03011556009105348, 0.7724533071848431, 0.0003650542156875505, 0.17032620335042362]), ('longdress_vox10_1300', 'Dense', 'output/longdress_vox10_1300-dense/dense/r7_dec.ply', '8ae7e0c1fd0cb2f472d36d75f089fcd511f560801644f374a1751956c37bafc1', 857966, [378.313, 0.028736862568685143, 0.7755229704960448, 0.0003565913339040292, 0.1701535537843476]), ('longdress_vox10_1300', 'Interface', 'output/longdress_vox10_1300-50pct/physic/r7_dec.ply', 'e5a61f38428ab126d5403d77f4b6af2958159a76fd5cfae7fed47f5eeedb8684', 857966, [390.99205, 0.04968628730659998, 0.6786333794973177, 0.0004436681395784923, 0.22712798832531772]), ('longdress_vox10_1300', 'Global L1', 'output/longdress_vox10_1300-50pct/global_l1_physic/r7_dec.ply', '006a7661559ea9c8fd5290d89fb9ad4b9fff401a56fe63598333b0460147785a', 857966, [323.29905, 0.09961132354455586, 0.3571868564021678, 0.0006663857115962846, 0.46655020945765663]), ('loot_vox10_1200', 'Original', 'Dataset/testdata/8iVFB/loot_vox10_1200.ply', '89be277285694bfd97d55ea83c7ced6506b4bcc84f643d8a1f73e568074d0fa1', 805285, [371.0851, 0.029210976272807433, 0.769966076600685, 0.00036157463010840987, 0.17464285553332995]), ('loot_vox10_1200', 'Dense', 'output/loot_vox10_1200-dense/dense/r7_dec.ply', 'ccdc4b1843248f3ecdff19ac2ec6eb5c1cee6c2ebf04c72145fcdeab407068e1', 805285, [370.58045, 0.028210595279349944, 0.774764725926712, 0.00035461701457652374, 0.17183969599107737]), ('loot_vox10_1200', 'Interface', 'output/loot_vox10_1200-50pct/physic/r7_dec.ply', 'dd621cb6f4461fc981e41519e3a44ea87952646aee25c13d303e342ef7361a81', 805285, [382.67975, 0.04746260636235616, 0.6874527373662174, 0.00043903753158990044, 0.22263749450393572]), ('loot_vox10_1200', 'Global L1', 'output/loot_vox10_1200-50pct/global_l1_physic/r7_dec.ply', '3b4487b5d5623a1636d12ccd63dfeb428659e007ab74e317802d2b74d47bd1ba', 805285, [320.9772, 0.1025764566359027, 0.35192687632226033, 0.0006750385646726446, 0.4658772721462713])]

CURVES = [('longdress_vox10_1300', 'Dense', 1, 411.98895, 0.04317348653326566, 0.7435538312400765, 0.0004085589169472727, 0.1728105395989119), ('longdress_vox10_1300', 'Dense', 2, 387.82825, 0.033978998093258224, 0.7598075966887227, 0.00037635580288866195, 0.17548248345383097), ('longdress_vox10_1300', 'Dense', 3, 382.3752, 0.030374895250020184, 0.7724214127200569, 0.00036269655096647353, 0.17001221847645237), ('longdress_vox10_1300', 'Dense', 4, 380.14725, 0.02936134898574721, 0.7750424522982178, 0.00035836101144464945, 0.1693869509562714), ('longdress_vox10_1300', 'Dense', 5, 378.60375, 0.029061260337582922, 0.7748323207617493, 0.0003579166128937141, 0.17022143858060948), ('longdress_vox10_1300', 'Dense', 6, 378.53855, 0.028845471083433633, 0.7775816908628729, 0.0003572030823421311, 0.16783072396971369), ('longdress_vox10_1300', 'Dense', 7, 378.313, 0.028736862568685143, 0.7755229704960448, 0.0003565913339040292, 0.1701535537843476), ('longdress_vox10_1300', 'Interface', 1, 552.13465, 0.10117668786216555, 0.5517225673736922, 0.0005526947688962942, 0.2346958199644874), ('longdress_vox10_1300', 'Interface', 2, 468.8164, 0.09442509026328783, 0.5651527167511171, 0.0005619073976582395, 0.24671449591810482), ('longdress_vox10_1300', 'Interface', 3, 431.6806, 0.06946185327031147, 0.6223702136638746, 0.0004915470886433163, 0.24455472654221702), ('longdress_vox10_1300', 'Interface', 4, 402.39885, 0.05784270144274253, 0.6530731078102088, 0.0004620089502299689, 0.2367659859119288), ('longdress_vox10_1300', 'Interface', 5, 387.34365, 0.04952719268151534, 0.6742951317926787, 0.00044803909665788684, 0.23268815058829906), ('longdress_vox10_1300', 'Interface', 6, 383.9228, 0.05148366119218661, 0.6636585022430858, 0.0004538068793393853, 0.2397036971449868), ('longdress_vox10_1300', 'Interface', 7, 390.99205, 0.04968628730659998, 0.6786333794973177, 0.0004436681395784923, 0.22712798832531772), ('longdress_vox10_1300', 'Global L1', 1, 411.98895, 0.04317348653326566, 0.7435538312400765, 0.0004085589169472727, 0.1728105395989119), ('longdress_vox10_1300', 'Global L1', 2, 388.10405, 0.03496049114429395, 0.7549692398813947, 0.00038073699576407814, 0.17860643346824434), ('longdress_vox10_1300', 'Global L1', 3, 394.6202, 0.03379996241544558, 0.7679090344583847, 0.0003747988252646678, 0.16765442963364954), ('longdress_vox10_1300', 'Global L1', 4, 394.9956, 0.035189186472630155, 0.7582602929332326, 0.00037692631788304473, 0.1748260512859842), ('longdress_vox10_1300', 'Global L1', 5, 422.28505, 0.08711463590271105, 0.5110841206207251, 0.0005691917776409426, 0.3269381938358467), ('longdress_vox10_1300', 'Global L1', 6, 463.25115, 0.12714172102130125, 0.37511436263014847, 0.0006818912746814191, 0.38243287022802486), ('longdress_vox10_1300', 'Global L1', 7, 323.29905, 0.09961132354455586, 0.3571868564021678, 0.0006663857115962846, 0.46655020945765663), ('loot_vox10_1200', 'Dense', 1, 395.5869, 0.03911483334602253, 0.7523611899042769, 0.00039799713889128875, 0.17227416632050963), ('loot_vox10_1200', 'Dense', 2, 377.5207, 0.03184302302833365, 0.7667998696759386, 0.0003698050686173286, 0.17260707519293494), ('loot_vox10_1200', 'Dense', 3, 374.1726, 0.02918893062715969, 0.7743865168894541, 0.0003589569482861013, 0.17035444953116255), ('loot_vox10_1200', 'Dense', 4, 371.62195, 0.028377023204593052, 0.77606556241556, 0.0003547585596094802, 0.1702434760786592), ('loot_vox10_1200', 'Dense', 5, 371.31955, 0.028282031650046436, 0.773722811933645, 0.00035524428092396275, 0.17278468432296318), ('loot_vox10_1200', 'Dense', 6, 371.0843, 0.02817461883141, 0.7743734900061737, 0.00035414616041454813, 0.1723377543791129), ('loot_vox10_1200', 'Dense', 7, 370.58045, 0.028210595279349944, 0.774764725926712, 0.00035461701457652374, 0.17183969599107737), ('loot_vox10_1200', 'Interface', 1, 503.83495, 0.09483863442963546, 0.5699766982182431, 0.0005461053049093996, 0.2345085708474996), ('loot_vox10_1200', 'Interface', 2, 453.79445, 0.08381073138267979, 0.5962740798757024, 0.0005409378454994552, 0.23866032536513448), ('loot_vox10_1200', 'Interface', 3, 419.03715, 0.06368851983628301, 0.6460034036264087, 0.00047799756617045077, 0.2320748499992843), ('loot_vox10_1200', 'Interface', 4, 399.32065, 0.05353927624689656, 0.6784290218651273, 0.0004485151623963757, 0.21913048012215317), ('loot_vox10_1200', 'Interface', 5, 379.9992, 0.045193298189547974, 0.6970941940513791, 0.00043066153727115816, 0.21750988724132725), ('loot_vox10_1200', 'Interface', 6, 378.9816, 0.04830688958512938, 0.6779074699061414, 0.00044072263129629486, 0.23086139303385217), ('loot_vox10_1200', 'Interface', 7, 382.67975, 0.04746260636235616, 0.6874527373662174, 0.00043903753158990044, 0.22263749450393572), ('loot_vox10_1200', 'Global L1', 1, 395.5869, 0.03911483334602253, 0.7523611899042769, 0.00039799713889128875, 0.17227416632050963), ('loot_vox10_1200', 'Global L1', 2, 379.6873, 0.033940524340665607, 0.7586293303550865, 0.0003779501712440176, 0.1765561189372502), ('loot_vox10_1200', 'Global L1', 3, 381.42775, 0.031627326355408575, 0.7716097665552519, 0.0003682336987181069, 0.1682476230795455), ('loot_vox10_1200', 'Global L1', 4, 382.19015, 0.03260931529417347, 0.7653652976677325, 0.0003688286270758297, 0.17270933000504), ('loot_vox10_1200', 'Global L1', 5, 402.82255, 0.08514976790530168, 0.5167454662089677, 0.0005667169827699215, 0.32514123236503445), ('loot_vox10_1200', 'Global L1', 6, 447.0787, 0.12486788059996617, 0.37562173005217275, 0.0006831970403425705, 0.3876084557523954), ('loot_vox10_1200', 'Global L1', 7, 320.9772, 0.1025764566359027, 0.35192687632226033, 0.0006750385646726446, 0.4658772721462713)]

def main():
 p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--out',type=Path,default=Path('visualizations_article_presentation')); p.add_argument('--check-only',action='store_true'); args=p.parse_args(); root=args.root.resolve(); out=root/args.out
 for scene,m,rel,h,n,expected in RECORDS:
  path=root/rel
  with path.open('rb') as f:
   if f.read(3)!=b'ply': raise ValueError(f'Git LFS pointer or invalid PLY: {path}')
  if hashlib.sha256(path.read_bytes()).hexdigest()!=h: raise ValueError(f'Historical SHA256 mismatch: {path}')
  print('SHA256 OK:',rel,flush=True)
 if args.check_only: return
 if out.exists(): raise FileExistsError(out)
 all_states={}; rows=[]; geometry={}
 for scene,m,rel,h,n,expected in RECORDS:
  v=PlyData.read(str(root/rel))['vertex'].data; y=np.column_stack([v[k] for k in ('x','y','z')]).astype(float)
  if len(y)!=n or not np.isfinite(y).all(): raise ValueError(rel)
  if m=='Original': base=y.min(0); scale=(y.max(0)-base).max()
  q0=(y-base)/scale; geometry[scene,m]=q0; q=anchors(q0,20000,42); d=describe(q0,q,32,.01)
  means=[float(np.nanmean(d[k])) for k in FEATURES]
  if not np.allclose(means,expected,rtol=1e-10,atol=1e-12): raise ValueError(f'Historical means mismatch: {scene} {m}: {means} vs {expected}')
  all_states.setdefault(scene,[]).append((m,q,d)); rows.append([scene,m,rel,h,n,*means]); print('Means OK:',scene,m,flush=True)
 out.mkdir(parents=True,exist_ok=False)
 for scene,states in all_states.items():
  tag=scene.split('_')[0]
  f,ax=plt.subplots(5,4,figsize=(11,12),constrained_layout=True)
  for i,(k,label) in enumerate(zip(FEATURES,labels)):
   lo,hi=np.nanpercentile(np.concatenate([d[k] for _,q,d in states]),[1,99]);
   for j,(m,q,d) in enumerate(states):
    order=np.argsort(q[:,2]); im=ax[i,j].scatter(q[order,0],q[order,1],c=d[k][order],s=.45,cmap='viridis',vmin=lo,vmax=hi,linewidths=0);ax[i,j].set_aspect('equal');ax[i,j].set_xticks([]);ax[i,j].set_yticks([])
    if i==0:ax[i,j].set_title(m+(' 50 %' if m in ['Interface','Global L1'] else ''))
    if j==0:ax[i,j].set_ylabel(label)
   f.colorbar(im,ax=ax[i,:],shrink=.75)
  f.savefig(out/f'maps_{tag}.jpg',dpi=180);plt.close(f)
 with (out/'structure_means.csv').open('w',newline='') as f:
  w=csv.writer(f); w.writerow(['scene','method','ply','sha256','points',*FEATURES]); w.writerows(rows)
 # Courbes issues des moyennes V3 archivées, sans recalcul R1-R6.
 with (out/'structure_curves_archive.csv').open('w',newline='') as f:
  w=csv.writer(f); w.writerow(['scene','method','rate',*FEATURES]); w.writerows(CURVES)
 for scene,states in all_states.items():
  tag=scene.split('_')[0]; dest=out/'presentation'/tag; dest.mkdir(parents=True)
  fig,axes=plt.subplots(2,3,figsize=(11,6),constrained_layout=True)
  for i,(k,label,ax) in enumerate(zip(FEATURES,labels,axes.flat)):
   def curve(b):
    b.axhline(next(r[5+i] for r in rows if r[0]==scene and r[1]=='Original'),color='gray',ls=':',label='Original')
    for m,c in [('Dense','black'),('Interface','#0072B2'),('Global L1','#D55E00')]:
     rr=sorted((r for r in CURVES if r[0]==scene and r[1]==m),key=lambda r:r[2]); b.plot([r[2] for r in rr],[r[3+i] for r in rr],'o-',color=c,label=m)
    b.set(title=label,xlabel='Checkpoint',xticks=range(1,8)); b.grid(alpha=.2)
   curve(ax)
   f,b=plt.subplots(figsize=(4,3.5),constrained_layout=True); curve(b); b.legend(fontsize=8); f.savefig(dest/(k+'_curve.pdf')); plt.close(f)
   f,axs=plt.subplots(1,3,figsize=(8,4),constrained_layout=True)
   lo,hi=np.nanpercentile(np.concatenate([d[k] for _,q,d in states[1:]]),[2,98])
   for b,(m,q,d) in zip(axs,states[1:]):
    order=np.argsort(q[:,2]); im=b.scatter(q[order,0],q[order,1],c=d[k][order],s=.7,cmap='viridis',vmin=lo,vmax=hi,linewidths=0); b.set_aspect('equal'); b.axis('off'); b.set_title(m)
   f.colorbar(im,ax=list(axs),orientation='horizontal',shrink=.75,label=label); f.savefig(dest/(k+'_maps.png'),dpi=250); plt.close(f)
  axes.flat[-1].axis('off'); handles,leg=axes.flat[0].get_legend_handles_labels(); axes.flat[-1].legend(handles,leg,loc='center'); fig.savefig(out/f'structure_{tag}_50.pdf'); plt.close(fig)
  xyz=geometry[scene,'Original']; limits=[(xyz[:,i].min()-.02,xyz[:,i].max()+.02) for i in (0,1)]
  for m,name in [('Dense','dense'),('Interface','interface'),('Global L1','global')]:
   x=geometry[scene,m]; order=np.argsort(x[:,2]); f,b=plt.subplots(figsize=(3,5)); b.scatter(x[order,0],x[order,1],s=.15,c='#777777',linewidths=0); b.set_aspect('equal'); b.set_xlim(*limits[0]); b.set_ylim(*limits[1]); b.axis('off'); f.savefig(dest/(name+'.png'),dpi=300,bbox_inches='tight'); plt.close(f)
 print('Figures:',out)

if __name__=='__main__': main()
