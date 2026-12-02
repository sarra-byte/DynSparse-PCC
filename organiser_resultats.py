
import argparse,json,shutil
from pathlib import Path
import pandas as pd
import numpy as np

def repair(root):
    diag=pd.read_csv(root/'diagnostics.csv')
    for name in ('raw.csv','summary.csv','repetitions.csv','statistics.csv'):
        p=root/name
        if not p.exists(): continue
        d=pd.read_csv(p); changed=0
        for target in ('mseF (p2point)','mseF (p2plane)'):
            cols=[k for k in diag if ' '.join(k.split())==target]
            if not cols: continue
            v=pd.to_numeric(diag[cols[0]],errors='coerce')
            for k in cols[1:]:
                other=pd.to_numeric(diag[k],errors='coerce'); both=v.notna()&other.notna()
                if not np.allclose(v[both],other[both]): raise ValueError('Conflicting MSE')
                v=v.combine_first(other)
            q=diag.assign(value=v)
            if q.duplicated(['rate','repeat']).any(): raise ValueError('Duplicate cycles')
            if name=='repetitions.csv':
                values=q.set_index(['rate','repeat']).value.reindex(pd.MultiIndex.from_frame(d[['rate','repeat']])).to_numpy(); pairs=[(target,values)]
            elif name=='statistics.csv':
                g=q.groupby('rate').value; pairs=[(target+'_'+stat,d.rate.map(g.agg(stat))) for stat in ('mean','median','std','count')]
            else: pairs=[(target,d.rate.map(q.groupby('rate').value.median()))]
            for col,values in pairs:
                if col not in d: continue
                values=pd.Series(values,index=d.index); mask=d[col].isna()&values.notna(); changed+=int(mask.sum()); d.loc[mask,col]=values[mask]
        if changed:
            tmp=p.with_suffix('.tmp'); d.to_csv(tmp,index=False); tmp.replace(p)
        print(p, 'recovered cells:',changed)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',default='results'); p.add_argument('--destination',default='results'); a=p.parse_args()
    src=Path(a.source).resolve(); dst=Path(a.destination).resolve(); plans={}
    for f in sorted(src.rglob('config.json')):
        c=json.loads(f.read_text()); mode=c.get('mode')
        if mode not in ('dense','mask','static','physic') or c.get('allocation','uniform')!='uniform' or c.get('scope','both')!='both': continue
        tag='dense' if mode=='dense' else f"{100*c['ratio']:g}pct"; dest=dst/(Path(c['filedir']).stem+'-'+tag)/('physic' if mode=='static' else mode)
        if f.parent==dest: continue
        if not (f.parent/'raw.csv').exists() or not (f.parent/'diagnostics.csv').exists(): continue
        if dest in plans: raise ValueError('Multiple historical runs for '+str(dest))
        plans[dest]=f.parent
    for dest,source in plans.items():
        if dest.exists(): raise FileExistsError(str(dest)+' already exists; no overwrite')
    for dest,source in plans.items():
        shutil.copytree(source,dest); repair(dest)
    print('Copied',len(plans),'runs; originals unchanged')
if __name__=='__main__': main()
