from generer_ablation1 import *
from scipy.spatial import cKDTree
RATIOS = (.0625, .125, .25, .5)
FEATURES=('density_count','surface_variation','planarity','roughness','linearity')
LABELS=('Nombre de voisins','Variation de surface','Planéité','Rugosité','Linéarité')
def load_ply(p):
 with p.open('rb') as f:
  n=0
  while True:
   b=f.readline();n+=1
   if b.startswith(b'format') and b'ascii' not in b:raise ValueError('PLY ASCII requis : '+str(p))
   if b.strip()==b'end_header':break
   if not b:raise ValueError(p)
 return np.loadtxt(p,skiprows=n,usecols=(0,1,2))
def describe(x,q):
 tree=cKDTree(x);res={k:[] for k in FEATURES}
 for i in range(0,len(q),2048):
  a=q[i:i+2048];_,idx=tree.query(a,k=33);z=x[idx[:,1:]];z-=z.mean(1,keepdims=True);lo,mid,hi=np.maximum(np.linalg.eigvalsh(np.einsum('nki,nkj->nij',z,z)/32),0).T;den=np.where(hi>0,hi,np.nan)
  for k,v in zip(FEATURES,[tree.query_ball_point(a,.01,return_length=True)-1,lo/np.where(hi>0,lo+mid+hi,np.nan),(mid-lo)/den,np.sqrt(lo),(hi-mid)/den]):res[k].append(v)
 return {k:np.concatenate(v) for k,v in res.items()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--out',type=Path,default=DEFAULT);p.add_argument('--ply-root',type=Path);p.add_argument('--ratios', nargs='+', type=float, choices=RATIOS, default=RATIOS);p.add_argument('--numeric-only', action='store_true');a=p.parse_args();out=a.out/'article_par_scene';d,src=collect(a.results,out)
 cols=['enc_seconds','dec_seconds','enc_energy_J','dec_energy_J','GMAC_enc','GMAC_dec']
 for scene,g in d.groupby('scene'):
  dest=out/scene;dest.mkdir(exist_ok=True);g=g[(g.ratio==0)|g.ratio.isin(a.ratios)];g.to_csv(dest/'mesures.csv',index=False);g[['scene','method','ratio','rate']+cols].to_csv(dest/'phases.csv',index=False)
  for r in a.ratios:
   tag=f'{r*100:g}'.replace('.','_');f,axs=plt.subplots(2,3,figsize=(11,6));f.suptitle(scene+' — '+tag+' %')
   for ax,c in zip(axs.flat,METRICS):
    for m,t in select(g,r).groupby('method'):line(ax,t,'rate',c,m)
    ax.set(ylabel=METRICS[c],xlabel='Checkpoint',xticks=range(1,8));ax.legend(fontsize=8)
   save(f,dest,'comparaison_'+tag)
   for c in ('D1','D2'):
    f,ax=plt.subplots(figsize=(6,4));ax.set_title(scene+' — '+tag+' %')
    for m,t in select(g,r).groupby('method'):line(ax,t,'bpp',c,m)
    ax.set(xlabel='Débit (bit/point)',ylabel=METRICS[c]);ax.legend();save(f,dest,'RD_'+c+'_'+tag)
   f,axs=plt.subplots(3,2,figsize=(10,8));f.suptitle(scene+' — '+tag+' %')
   for ax,c in zip(axs.flat,cols):
    for m,t in select(g,r).groupby('method'):line(ax,t,'rate',c,m)
    ax.set(ylabel=c,xlabel='Checkpoint',xticks=range(1,8));ax.legend(fontsize=8)
   save(f,dest,'phases_'+tag)
 if a.numeric_only:
  print('Figures numériques terminées :',out);return
 def v3(name):
  matches=[n for n in src if n.endswith('/structural_analysis_v3/'+name)];assert len(matches)==1,matches;t=read(src,matches[0]);t.to_csv(out/name,index=False);return t
 o=v3('original_features.csv');r=v3('reconstruction_features.csv');l=v3('local_sensitivity.csv');audit=v3('audit.csv');contr=l.pivot(index=['scene','method','ratio','rate','feature'],columns='band',values='extra_error_mean').reset_index();contr['contrast']=contr.high-contr.low;contr.to_csv(out/'contrastes.csv',index=False)
 for scene in sorted(d.scene.unique()):
  tag=scene.split('_')[0];orig=o[o.scene==scene].iloc[0]
  for kind in ('structure','sens'):
   f,axs=plt.subplots(2,3,figsize=(11,6))
   for ax,k,label in zip(axs.flat,FEATURES,LABELS):
    if kind=='structure':
     ax.axhline(orig[k+'_mean'],color='gray',ls=':',label='Original')
     for m,g in select(r[r.scene==scene],.5).groupby('method'):line(ax,g,'rate',k+'_mean',m)
    else:
     for m,g in contr[(contr.scene==scene)&(contr.ratio==.5)&(contr.feature==k)].groupby('method'):line(ax,g,'rate','contrast',m)
     ax.axhline(0,color='gray',ls=':')
    ax.set(title=label,xlabel='Checkpoint',xticks=range(1,8))
   axs.flat[-1].axis('off');h,lab=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(h,lab,loc='center');save(f,out/scene,kind+'_'+tag+'_50')
 if a.ply_root is None:print('Figures 18–22 non générées : fournir --ply-root (PLY réels).');return
 manifest=pd.read_csv(Path(__file__).with_name('visualisation_audit.csv'));lookup={}
 for path in a.ply_root.rglob('*.ply'):
  h=hashlib.sha256(path.read_bytes()).hexdigest();lookup[h]=path
 stats=[];cf,ca=plt.subplots(2,3,figsize=(11,7))
 for si,scene in enumerate(['longdress_vox10_1300','loot_vox10_1200']):
  orig=o[o.scene==scene].iloc[0];z=manifest[(manifest.scene==scene)&(manifest.ratio!=.25)];states={}
  for v in z.itertuples():
   h=orig.original_sha256 if v.method=='Original' else v.sha256
   if h not in lookup:raise FileNotFoundError(f'{scene} {v.method} {v.ratio}: SHA256 {h}')
   states[v.method,v.ratio]=load_ply(lookup[h])
  x=states['Original',0];b=x.min(0);scale=(x.max(0)-b).max();keys=[('Original',0),('Dense',0),('Interface',.5),('Global L1',.5)];maps=[]
  for m,ratio in keys:
   y=(states[m,ratio]-b)/scale;q=y[np.random.default_rng(42).choice(len(y),min(20000,len(y)),replace=False)];desc=describe(y,q);expected=orig if m=='Original' else r[(r.scene==scene)&(r.method==m)&(r.ratio==ratio)&(r.rate==7)].iloc[0]
   for k in FEATURES:np.testing.assert_allclose(np.nanmean(desc[k]),expected[k+'_mean'],rtol=1e-10,atol=1e-12)
   maps.append((q,desc))
  f,axs=plt.subplots(5,4,figsize=(11,12),constrained_layout=True)
  for i,(k,label) in enumerate(zip(FEATURES,LABELS)):
   lo,hi=np.nanpercentile(np.concatenate([v[k] for q,v in maps]),[1,99])
   for j,(q,v) in enumerate(maps):
    order=np.argsort(q[:,2]);ax=axs[i,j];im=ax.scatter(q[order,0],q[order,1],c=v[k][order],s=.45,cmap='viridis',vmin=lo,vmax=hi,linewidths=0);ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
    if i==0:ax.set_title(keys[j][0]);
    if j==0:ax.set_ylabel(label)
   f.colorbar(im,ax=axs[i,:],shrink=.75)
  f.savefig(out/('maps_'+scene.split('_')[0]+'.jpg'),dpi=180);plt.close(f)
  f,axs=plt.subplots(2,3,figsize=(10,7))
  for i,ratio in enumerate((.5,.125)):
   for j,m in enumerate(METHODS):
    y=states[m,0 if m=='Dense' else ratio];ax=axs[i,j];ax.scatter(y[::5,0],y[::5,1],s=.15,c='gray',rasterized=True);ax.set_aspect('equal');ax.axis('off');ax.set_title(f'{m} {ratio*100:g}%' if m!='Dense' else m)
  f.savefig(out/('reconstruction_'+scene.split('_')[0].capitalize()+'.jpg'),dpi=180);plt.close(f)
  distances=[cKDTree(states[m,0 if m=='Dense' else .5]).query(x)[0] for m in METHODS];hi=max(v.max() for v in distances)
  for j,(m,v) in enumerate(zip(METHODS,distances)):
   ax=ca[si,j];im=ax.scatter(x[::5,0],x[::5,1],c=v[::5],s=.15,cmap='jet',vmin=0,vmax=hi,rasterized=True);ax.set_aspect('equal');ax.axis('off');ax.set_title(scene.split('_')[0]+' — '+m);cf.colorbar(im,ax=ax,shrink=.65);stats.append(dict(scene=scene,method=m,mean=v.mean(),rmse=np.sqrt(np.mean(v*v)),max=v.max()))
 cf.savefig(out/'C2C.jpg',dpi=180);plt.close(cf);pd.DataFrame(stats).to_csv(out/'C2C_statistics.csv',index=False)
 print('Figures numériques et PLY terminées :',out)
if __name__=='__main__':main()
