"""Generate per-experiment or combined curves from existing CSVs; no codec import."""
import argparse,json
import tempfile, shutil
from decimal import Decimal
import warnings
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RATE_COLORS={0.0625:'#0072B2',0.125:'#009E73',0.25:'#E69F00',0.5:'#CC79A7'}
D1='mseF,PSNR (p2point)'; D2='mseF,PSNR (p2plane)'
ITEMS=[('energie_codec','energy_codec_J','Energy (J)'),('latence_codec','latency_codec_s','Latency (s)'),('RD_D1',D1,'D1 PSNR (dB)'),('RD_D2',D2,'D2 PSNR (dB)'),('energie_encodeur','enc_energy_J','Encoder energy (J)'),('energie_decodeur','dec_energy_J','Decoder energy (J)'),('latence_encodeur','enc_seconds','Encoder latency (s)'),('latence_decodeur','dec_seconds','Decoder latency (s)'),('puissance_codec','power_codec_W','Average power (W)'),('MACs_codec','sparse_conv_macs_codec','Sparse convolution MACs (G)'),('MACs_encodeur','sparse_conv_macs_enc','Encoder MACs (G)'),('MACs_decodeur','sparse_conv_macs_dec','Decoder MACs (G)'),('memoire','mem_peak_MiB','Peak RSS (MiB)'),('parametres','params','Parameters (thousands)'),('parametres_non_nuls','params_nonzero','Nonzero parameters (thousands)'),('debit','bpp','Bitrate (bits/point)'),('energie_normalisee','energy_J_per_million_points','Energy (J / million input points)'),('gain_energie','energy_codec_J','Energy reduction vs Dense (%)'),('gain_latence','latency_codec_s','Latency reduction vs Dense (%)'),('gain_MACs','sparse_conv_macs_codec','MAC reduction vs Dense (%)'),('energie_avec_ecart_type','energy_codec_J','Energy (J)'),('latence_avec_ecart_type','latency_codec_s','Latency (s)'),('energie_qualite_D1','energy_codec_J','Energy (J)'),('energie_qualite_D2','energy_codec_J','Energy (J)'),('MSE_D1','mseF (p2point)','D1 MSE'),('MSE_D2','mseF (p2plane)','D2 MSE')]
KEYS=['input_sha256','res','rho','scaling_factor','threads','energy_source','eb_interval','eb_wrap_j','idle_seconds','warmup','mem_period','profiling','torch','platform','repeats','max_rates']
def generate(roots,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); groups=[]
    for root in map(Path,roots):
        c=json.loads((root/'config.json').read_text());
        if c.get('allocation','uniform')!='uniform' or c.get('scope','both')!='both' or c['mode'] not in ('dense','mask','static','physic'): raise ValueError('Unsupported experiment: '+str(root))
        if c['mode']!='dense' and c.get('method')!='global_l1': raise ValueError('Not Global L1: '+str(root))
        d=pd.read_csv(root/'raw.csv',float_precision='round_trip'); p=root/'pruning_structure.csv'
        # Recover old measured MSE values without modifying the reference files.
        diag=root/'diagnostics.csv'
        if diag.exists():
            q=pd.read_csv(diag)
            for target in ('mseF (p2point)','mseF (p2plane)'):
                cols=[k for k in q if ' '.join(k.split())==target]
                if cols:
                    v=q[cols].apply(pd.to_numeric,errors='coerce').bfill(axis=1).iloc[:,0]
                    measured=d.rate.map(v.groupby(q.rate).median())
                    d[target]=d[target].combine_first(measured) if target in d else measured
        if p.exists(): d=d.merge(pd.read_csv(p),on=['rate','mode'],validate='one_to_one')
        s=root/'statistics.csv'
        if s.exists():
            st=pd.read_csv(s); d=d.merge(st[['rate']+[k for k in st if k.endswith('_count')]],on='rate',validate='one_to_one')
        label='Dense' if c['mode']=='dense' else f"Global L1 {c['mode']} {100*c['ratio']:g}%"
        if d.rate.duplicated().any(): raise ValueError(f'Duplicate rates: {root}')
        groups.append((label,d,c,root))
    dense=[g for g in groups if g[2]['mode']=='dense']; base=dense[0] if len(dense)==1 else None
    def compatible(c):
        if not base: return False
        b=base[2]; return all(k in b and k in c and b[k]==c[k] for k in KEYS) and b.get('energy_protocol_revision','legacy')==c.get('energy_protocol_revision','legacy') and bool(b.get('checkpoint_sha256')) and b.get('checkpoint_sha256')==c.get('checkpoint_sha256')
    if base and any(g[2].get('input_sha256')!=base[2].get('input_sha256') for g in groups):
        raise ValueError('Different input clouds: comparison refused')
    # Distinguish repeated experiments rather than silently choosing or pooling them.
    counts={g[0]:sum(h[0]==g[0] for h in groups) for g in groups}
    groups=[(label if counts[label]==1 else f'{label} [{root.parent.name}/{root.name}]',d,c,root) for label,d,c,root in groups]
    notes=[]
    for label,d,c,root in groups:
        if base and not compatible(c): notes.append(f'{root}: incompatible baseline; gain curves omitted for this run')
    if not base: notes.append('Exactly one Dense reference required for gain curves.')
    pd.concat([d.assign(experiment=label,source=str(root.relative_to(Path.cwd())) if Path.cwd() in root.parents else str(root)) for label,d,c,root in groups],ignore_index=True).to_csv(out/'donnees_combinees.csv',index=False)
    for i,(name,y,yl) in enumerate(ITEMS,1):
        gain=18<=i<=20; x='bpp' if i in (3,4,25,26) else D1 if i==23 else D2 if i==24 else 'rate'; scale=1e-9 if 'MACs' in name and not gain else .001 if 'parametres' in name else 1
        fig,ax=plt.subplots(figsize=(8,5)); plotted=False
        for idx,(label,d,c,root) in enumerate(groups):
            if y not in d or x not in d: continue
            d=d.sort_values(x); yy=d[y]*scale
            if gain:
                if not compatible(c): continue
                ref=d.rate.map(base[1].set_index('rate')[y]); yy=100*(1-d[y]/ref.where(ref>0))
            if not np.isfinite(yy).any(): continue
            color = '#222222' if c['mode']=='dense' else RATE_COLORS.get(round(float(c['ratio']),8), '#777777')
            mask = c['mode']=='mask'
            style=dict(marker='o' if mask else 's' if c['mode']!='dense' else 'D', label=label+(' *' if base and not compatible(c) else ''), linestyle='--' if mask else '-', color=color, markerfacecolor='none' if mask else color, markersize=8 if mask else 4, linewidth=1.4 if mask else 2.5, zorder=7 if c['mode']=='dense' else 5 if mask else 3)
            if i in (21,22) and y+'_std' in d: ax.errorbar(d[x],yy,yerr=d[y+'_std']*scale,capsize=3,**style)
            else: ax.plot(d[x],yy,**style)
            plotted=True
        ax.set(xlabel='Rate (checkpoint)' if x=='rate' else 'Bits / point' if x=='bpp' else 'PSNR D1 (dB)' if x==D1 else 'PSNR D2 (dB)',ylabel=yl); ax.grid(alpha=.25)
        if gain: ax.axhline(0,color='gray',lw=.8)
        if plotted: ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2)
        if base and any(not compatible(g[2]) for g in groups): ax.set_title('* Different protocol: descriptive only',fontsize=9)
        if not plotted: ax.text(.5,.5,'No compatible baseline / valid data' if gain else 'No valid data',ha='center',transform=ax.transAxes)
        fig.tight_layout()
        category='qualite' if i in (3,4,16,25,26) else 'energie' if i in (1,5,6,9,17,18,21,23,24) else 'complexite' if i in (10,11,12,13,14,15,20) else 'latence'
        folder=out/category; folder.mkdir(exist_ok=True)
        for ext in ('jpg','pdf'): fig.savefig(folder/f'{i:02d}_{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    (out/'README.txt').write_text('\n'.join(notes)+ '\nMedian per rate; error bars: sample standard deviation. Gains at matched checkpoint, not equal quality.\n')
MACS=['sparse_conv_macs_enc','sparse_conv_macs_dec','sparse_conv_macs_codec']

def validate_reference(root, cfg, allow_legacy_energy=False):
    root=Path(root).resolve()
    c=json.loads((root/'config.json').read_text())
    if c.get('mode')!='dense': raise ValueError('Reference is not Dense: '+str(root))
    differences=[k for k in KEYS if k not in c or k not in cfg or c[k]!=cfg[k]]
    if c.get('energy_protocol_revision','legacy')!=cfg.get('energy_protocol_revision','legacy'):
        if allow_legacy_energy and c.get('energy_protocol_revision','legacy')=='legacy' and cfg.get('energy_protocol_revision')=='adaptive_recovery_v1':
            print('[WARNING] Legacy Dense: descriptive comparison only; energy protocols differ.', flush=True)
        else: differences.append('energy_protocol_revision')
    if c.get('only_rate') != cfg.get('only_rate'): differences.append('only_rate')
    if cfg.get('only_rate') is not None and c.get('eb_sha256') != cfg.get('eb_sha256'): differences.append('eb_sha256')
    expected=set(map(str,range(1,int(cfg['max_rates'])+1)))
    h=c.get('checkpoint_sha256',{}); ref=cfg.get('checkpoint_sha256',{})
    if set(h)!=expected or h!=ref or not all(h.values()): differences.append('checkpoint_sha256')
    if differences: raise ValueError('Incompatible fixed Dense reference: '+', '.join(differences))
    validate_raw(root,c)
    return c

def validate_raw(root,c):
    d=pd.read_csv(Path(root)/'raw.csv',float_precision='round_trip')
    if set(d.rate)!=({int(c['only_rate'])} if c.get('only_rate') is not None else set(range(1,int(c['max_rates'])+1))) or d.rate.duplicated().any() or not (d.repeats_completed==int(c['repeats'])).all():
        raise ValueError('Incomplete or duplicate rates: '+str(root))
    if not (d['mode']==c['mode']).all(): raise ValueError('CSV mode mismatch: '+str(root))
    if not np.isfinite(d[MACS].to_numpy(dtype=float)).all() or (d[MACS]<0).any().any():
        raise ValueError('Missing or invalid MACs: '+str(root))
    return d

def audit_dense(root,out):
    import csv
    def read(path, combined=False):
        with path.open(newline='') as f:
            rows=[r for r in csv.DictReader(f) if not combined or r['experiment']=='Dense']
        if len({r['rate'] for r in rows})!=len(rows): raise ValueError('Duplicate Dense rates')
        return {Decimal(r['rate']):r for r in rows}
    source=Path(root)/'raw.csv'; a=read(source); b=read(Path(out)/'donnees_combinees.csv',True)
    if a.keys()!=b.keys(): raise ValueError('Dense rates changed')
    for rate,row in a.items():
        for k,v in row.items():
            if k not in b[rate]: raise ValueError('Missing Dense column: '+k)
            w=b[rate][k]
            if k in ('mseF (p2point)','mseF (p2plane)') and v in ('','nan','NaN'): continue
            if v==w: continue
            try:
                if Decimal(v)==Decimal(w): continue
                # CSV float serialization can differ in the last binary digit; MACs must be exact.
                if k not in MACS and float(v)==float(w): continue
            except (ValueError,ArithmeticError): pass
            raise ValueError(f'Dense value changed: rate={rate}, column={k}, {v} != {w}')
    (Path(out)/'audit_dense.json').write_text(json.dumps({'reference':str(Path(root).resolve()),'raw_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'rates':len(a),'MACs_exact':True,'original_columns_verified':True},indent=2))

def generate_global(current, results_root='results', baseline=None, require_all=False):
    current=Path(current).resolve(); results_root=Path(results_root).resolve()
    cfg=json.loads((current/'config.json').read_text()); sha=cfg['input_sha256']; stem=Path(cfg['filedir']).stem
    chosen=Path(baseline).resolve() if baseline else results_root/(stem+'-dense')/'dense'
    validate_reference(chosen,cfg)
    roots=[chosen]; notes=[]
    for ratio in RATE_COLORS:
        for mode in ('mask','physic'):
            r=results_root/f'{stem}-{100*ratio:g}pct'/('global_l1_'+mode)
            if not r.exists(): notes.append(f'{r}: not yet run'); continue
            try:
                c=json.loads((r/'config.json').read_text())
                if c.get('mode')!=mode or c.get('ratio')!=ratio or c.get('method')!='global_l1' or c.get('global_l1_revision')!='1': raise ValueError('Wrong experiment identity')
                validate_reference(chosen,c); validate_raw(r,c)
                roots.append(r)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                notes.append(f'{r}: excluded: {exc}')
    if require_all and len(roots)!=9: raise ValueError('Expected Dense + eight completed compatible runs: '+'; '.join(notes))
    if current!=chosen and current not in roots: raise ValueError('Current experiment excluded: '+'; '.join(notes))
    out=results_root/'comparaison-global-l1'/f'{stem}-{sha[:12]}'
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.staging-',dir=out.parent))
    try:
        generate(roots,stage); audit_dense(chosen,stage)
        with (stage/'README.txt').open('a') as f: f.write('\nFixed Dense reference: '+str(chosen)+'\n'+ '\n'.join(notes)+'\n')
        backup=stage.with_name(stage.name+'-previous')
        if out.exists(): out.rename(backup)
        try: stage.rename(out)
        except Exception:
            if backup.exists(): backup.rename(out)
            raise
        if backup.exists(): shutil.rmtree(backup)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    print(f'[Global curves] {len(roots)} runs -> {out}',flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--runs',nargs='+'); g.add_argument('--current'); p.add_argument('--out'); p.add_argument('--results-root',default='results'); p.add_argument('--baseline-dir'); p.add_argument('--require-all',action='store_true'); a=p.parse_args()
    if a.current: generate_global(a.current,a.results_root,a.baseline_dir,a.require_all)
    elif a.out: generate(a.runs,a.out)
    else: p.error('--out required with --runs')
