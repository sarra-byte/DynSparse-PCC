from pathlib import Path
import argparse, zipfile, re, hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RATIOS=(.125,.25,.5)
METHODS=('Dense','Interface','Global L1')
COLORS=dict(zip(METHODS,['#555555','#0072B2','#D55E00']))
METRICS={'D1':'PSNR D1 (dB)','D2':'PSNR D2 (dB)','GMAC':'Calcul (GMAC)','latency_codec_s':'Latence (s)','mem_peak_MiB':'RSS (MiB)','energy_codec_J':'Énergie CPU (J)'}
DEFAULT=Path('results/Résultats-de-comparaison-obtenu/comparaison_de_methodes')
def args():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--out',type=Path,default=DEFAULT);return p.parse_args()
def sources(root):
 if root.is_file():
  z=zipfile.ZipFile(root);return {n:lambda n=n:z.open(n) for n in z.namelist() if n.endswith('.csv')}
 return {p.relative_to(root).as_posix():lambda p=p:p.open('rb') for p in root.rglob('*.csv')}
def read(src,n):
 with src[n]() as f:return pd.read_csv(f)
def collect(root,out):
 src=sources(root); frames=[]; reps=[]; audit=[]
 for n in sorted(src):
  m=re.search(r'([^/]+)-(dense|[0-9.]+pct)/(dense|physic|global_l1_physic)/raw\.csv$',n)
  if not m:continue
  scene,ratio,mode=m.groups(); ratio=0. if ratio=='dense' else float(ratio[:-3])/100
  method={'dense':'Dense','physic':'Interface','global_l1_physic':'Global L1'}[mode]
  if (ratio==0)!=(method=='Dense'):raise ValueError(n)
  d=read(src,n); r=read(src,n.replace('raw.csv','repetitions.csv')); s=read(src,n.replace('raw.csv','pruning_structure.csv'))
  assert len(d)==7 and set(d.rate)==set(range(1,8)) and len(r)==21 and not r.duplicated(['rate','repeat']).any(),n
  cols=['mseF,PSNR (p2point)','mseF,PSNR (p2plane)','bpp','enc_seconds','dec_seconds','enc_energy_J','dec_energy_J','energy_codec_J','latency_codec_s','mem_peak_MiB','sparse_conv_macs_enc','sparse_conv_macs_dec','sparse_conv_macs_codec']
  med=r.groupby('rate')[cols].median(); original=d.set_index('rate')[cols]; np.testing.assert_allclose(med,original,rtol=1e-9,atol=1e-9,equal_nan=True,err_msg=n)
  d=d.merge(s.drop(columns=['mode','ratio']),on='rate',validate='one_to_one');
  for t in (d,r):t['scene']=scene;t['method']=method;t['ratio']=ratio;t['source']=n
  frames.append(d);reps.append(r);audit.append({'source':n,'rows':len(r),'median_verified':True})
 d=pd.concat(frames,ignore_index=True).rename(columns={'mseF,PSNR (p2point)':'D1','mseF,PSNR (p2plane)':'D2'}); assert len(d)==378 and not d.duplicated(['scene','method','ratio','rate']).any(); assert d.scene.nunique()==6
 for suffix in ('enc','dec','codec'):d['GMAC_'+suffix]=d['sparse_conv_macs_'+suffix]/1e9
 d['GMAC']=d.GMAC_codec;out.mkdir(parents=True,exist_ok=True);d.to_csv(out/'mesures.csv',index=False);pd.concat(reps).to_csv(out/'repetitions.csv',index=False);pd.DataFrame(audit).to_csv(out/'audit_sources.csv',index=False);return d,src
def select(d,r):return d[(d.ratio==r)|((d.method=='Dense')&(d.ratio==0))]
def save(f,out,name):
 f.tight_layout();f.savefig(out/(name+'.pdf'),bbox_inches='tight');f.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(f)
def line(ax,g,x,y,m,label=None):
 g=g.sort_values('rate');ax.plot(g[x],g[y],marker='o',ms=3,ls='--' if m=='Dense' else '-',color=COLORS[m],label=label or m);ax.grid(alpha=.2)
def main():
 a=args();out=a.out/'cahier_par_scene';d,_=collect(a.results,out)
 pairs=[('energy_codec_J','D1','qualite_energie_D1'),('energy_codec_J','D2','qualite_energie_D2'),('energy_codec_J','latency_codec_s','latence_energie'),('GMAC','D1','qualite_calcul_D1'),('GMAC','D2','qualite_calcul_D2')]
 for scene,d_scene in d.groupby('scene'):
  dest=out/scene;dest.mkdir(exist_ok=True)
  d_scene.to_csv(dest/'mesures.csv',index=False)
  for x,y,name in pairs:
   f,axs=plt.subplots(1,3,figsize=(12,3.5));f.suptitle(scene)
   for ax,r in zip(axs,RATIOS):
    for m,t in select(d_scene,r).groupby('method'):line(ax,t,x,y,m)
    ax.set(title=f'{r*100:g} %',xlabel=METRICS[x],ylabel=METRICS[y]);ax.legend(fontsize=8)
   save(f,dest,name)
 base=d[d.method=='Dense'].set_index(['scene','rate']);p=d[d.method!='Dense'].copy();p=p.join(base[list(METRICS)+['params']],on=['scene','rate'],rsuffix='_dense')
 for c in ['GMAC','latency_codec_s','mem_peak_MiB','energy_codec_J','params']:p['gain_'+c]=100*(1-p[c]/p[c+'_dense'])
 for c in ['D1','D2']:p['perte_'+c]=p[c+'_dense']-p[c]
 for c in ['latency_codec_s','energy_codec_J']:p['ecart_'+c]=p['gain_'+c]-p['gain_GMAC']
 p=p[p.ratio.isin(RATIOS)];cols=['perte_D1','perte_D2','gain_GMAC','gain_latency_codec_s','gain_energy_codec_J','gain_mem_peak_MiB','gain_params','ecart_latency_codec_s','ecart_energy_codec_J']
 for scene,q in p.groupby('scene'):
  dest=out/scene;q.to_csv(dest/'ablation_appariee.csv',index=False)
  for name,cs in [('ablation_generale',cols[:7]),('ecarts_theorie_materiel',cols[7:])]:
   f,axs=plt.subplots(len(cs),3,figsize=(13,2.7*len(cs)),squeeze=False);f.suptitle(scene)
   for i,c in enumerate(cs):
    for j,r in enumerate(RATIOS):
     ax=axs[i,j]
     for m,g in q[q.ratio==r].groupby('method'):line(ax,g,'rate',c,m)
     ax.axhline(0,color='gray',lw=.7);ax.set(title=f'{r*100:g} %',ylabel=c,xlabel='Checkpoint',xticks=range(1,8));ax.legend(fontsize=8)
   save(f,dest,name)
 print('Cahier terminé :',out)
if __name__=='__main__':main()
