
import pandas as pd, matplotlib.pyplot as plt, numpy as np
from pathlib import Path
p=Path(__file__).parent
x=pd.read_csv(p/'mesures.csv'); x=x[x.ratio.isin([0,.125,.25,.5])]; assert len(x)==294
metrics={'D1':'PSNR D1 (dB)','D2':'PSNR D2 (dB)','GMAC':'GMAC','latency_codec_s':'Latence (s)','mem_peak_MiB':'Pic RSS (MiB)','energy_codec_J':'Énergie CPU (J)'}
colors={'Dense':'#333333','Interface':'#0072B2','Global L1':'#D55E00'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(f,n):
 f.savefig(p/(n+'.pdf'),bbox_inches='tight');f.savefig(p/(n+'.png'),dpi=180,bbox_inches='tight');plt.close(f)
def line(a,d,k,m,xx='rate',label=None):
 d=d.sort_values(xx);a.plot(d[xx],d[k],color=colors[m],ls='--' if m=='Dense' else '-',marker='o' if m!='Dense' else None,ms=3,label=label or m);a.grid(alpha=.2)
g=x.groupby(['method','ratio','rate'],as_index=False)[list(metrics)+['bpp','params']].mean();g.to_csv(p/'moyennes_six_scenes.csv',index=False)
for r in [.125,.25,.5]:
 tag=str(r*100).rstrip('0').rstrip('.').replace('.','_'); f,aa=plt.subplots(2,3,figsize=(10,5.8),layout='constrained')
 for a,(k,l) in zip(aa.flat,metrics.items()):
  for m in colors: line(a,g[(g.method==m)&(g.ratio==(0 if m=='Dense' else r))],k,m)
  a.set(xlabel='Checkpoint',ylabel=l,xticks=range(1,8));a.set_xticklabels(['R'+str(i) for i in range(1,8)])
 aa[0,0].legend(fontsize=8);f.suptitle(f'Ratio nominal {r*100:g} % — moyenne des six scènes');save(f,'comparaison_'+tag)
 for k in ['D1','D2']:
  f,aa=plt.subplots(2,3,figsize=(10,6),layout='constrained')
  for a,s in zip(aa.flat,sorted(x.scene.unique())):
   for m in colors: line(a,x[(x.scene==s)&(x.method==m)&(x.ratio==(0 if m=='Dense' else r))],k,m,'bpp')
   a.set(title=s.capitalize(),xlabel='Débit mesuré (bit/point)',ylabel=metrics[k])
  aa[0,0].legend(fontsize=8);f.suptitle(f'{k} — ratio nominal {r*100:g} %');save(f,'RD_'+k+'_'+tag)
f,aa=plt.subplots(2,3,figsize=(10,6),layout='constrained')
for a,(k,l) in zip(aa.flat,metrics.items()):
 d=g[g.rate==7];a.axhline(d[d.method=='Dense'][k].iloc[0],color=colors['Dense'],ls='--',label='Dense')
 for m in ['Interface','Global L1']:line(a,d[d.method==m],k,m,'ratio')
 a.set(ylabel=l,xlabel='Ratio nominal (%)',xticks=[.125,.25,.5],xticklabels=['12,5','25','50'])
aa[0,0].legend(fontsize=8);f.suptitle('R7 — moyenne des six scènes');save(f,'synthese_R7')
# scene-specific tradeoffs at R7, relative to dense
f,aa=plt.subplots(2,3,figsize=(11,6),layout='constrained');d=x[x.rate==7]
for a,s in zip(aa.flat,sorted(x.scene.unique())):
 b=d[(d.scene==s)&(d.method=='Dense')].iloc[0]
 for m in ['Interface','Global L1']:
  z=d[(d.scene==s)&(d.method==m)].sort_values('ratio');a.plot(100*(1-z.latency_codec_s/b.latency_codec_s),z.D1-b.D1,'o-',color=colors[m],label=m)
  for _,v in z.iterrows():a.annotate(f'{v.ratio*100:g}%',(100*(1-v.latency_codec_s/b.latency_codec_s),v.D1-b.D1),fontsize=7,xytext=(3,4),textcoords='offset points')
 a.axhline(0,color='gray',ls='--');a.axvline(0,color='gray',ls=':');a.set(title=s.capitalize(),xlabel='Réduction de latence (%)',ylabel='Variation D1 (dB)');a.grid(alpha=.2)
aa[0,0].legend(fontsize=8);f.suptitle('Compromis qualité–latence à R7 par scène');save(f,'compromis_R7')
