"""Generate per-experiment or combined curves from existing CSVs; no codec import."""
import argparse,json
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
KEYS=['input_sha256','res','rho','scaling_factor','threads','energy_source','eb_interval','eb_wrap_j','idle_seconds','warmup','mem_period','profiling','torch','platform','repeats']
def generate(roots,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); groups=[]
    for root in map(Path,roots):
        c=json.loads((root/'config.json').read_text());
        if c.get('allocation','uniform')!='uniform' or c.get('scope','both')!='both' or c['mode'] not in ('dense','mask','static','physic'): raise ValueError('Unsupported experiment: '+str(root))
        d=pd.read_csv(root/'raw.csv'); p=root/'pruning_structure.csv'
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
        label='Dense' if c['mode']=='dense' else f"{'physic' if c['mode']=='static' else c['mode']} {c.get('allocation','uniform')} {100*c['ratio']:g}%"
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
            style=dict(marker='o' if mask else 's' if c['mode']!='dense' else 'D', label=label+(' *' if base and not compatible(c) else ''), linestyle='--' if mask else '-', color=color, markerfacecolor='none' if mask else color, markersize=8 if mask else 4, linewidth=1.4 if mask else 2.5, zorder=5 if mask else 3)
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
def generate_global(current, results_root='results', baseline=None):
    """Discover completed runs by exact input SHA256, never by folder name alone."""
    current=Path(current).resolve(); results_root=Path(results_root).resolve()
    if not (current/'config.json').is_file():
        raise FileNotFoundError('Missing config.json: '+str(current))
    cfg=json.loads((current/'config.json').read_text())
    sha=cfg.get('input_sha256')
    if not sha: raise ValueError('Missing input SHA256')
    stem=Path(cfg['filedir']).stem
    candidates={current}
    candidates.update(p.parent.resolve() for p in results_root.glob('*/*/config.json'))
    if baseline: candidates.add(Path(baseline).resolve())
    accepted=[]; notes=[]
    for root in sorted(candidates):
        try:
            c=json.loads((root/'config.json').read_text())
            if c.get('input_sha256')!=sha: continue
            if c.get('mode') not in ('dense','mask','static','physic') or c.get('scope','both')!='both' or c.get('allocation','uniform')!='uniform': continue
            d=pd.read_csv(root/'raw.csv')
            expected=int(c['repeats']); rates=int(c['max_rates'])
            if set(d.rate)!=set(range(1,rates+1)) or d.rate.duplicated().any() or not (d.repeats_completed==expected).all():
                notes.append(f'{root}: incomplete run excluded'); continue
            # Require the same geometry settings and matching hashes for shared rates.
            if any(c.get(k)!=cfg.get(k) for k in ('res','rho','scaling_factor')): 
                notes.append(f'{root}: geometry settings differ; excluded'); continue
            h=c.get('checkpoint_sha256',{}); ref=cfg.get('checkpoint_sha256',{})
            if not h or not ref or not set(h)&set(ref) or any(h[k]!=ref[k] for k in set(h)&set(ref)):
                notes.append(f'{root}: checkpoint mismatch or missing hashes; excluded'); continue
            accepted.append((root,c))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            notes.append(f'{root}: excluded: {exc}')
    canonical=[]
    for r,c in accepted:
        tag='dense' if c['mode']=='dense' else f"{100*c['ratio']:g}pct"
        dest=results_root/(stem+'-'+tag)/('physic' if c['mode']=='static' else c['mode'])
        if r!=dest and r!=Path(baseline or current).resolve():
            notes.append(f'{r}: noncanonical path excluded'); continue
        canonical.append((r,c))
    accepted=canonical
    dense=[r for r,c in accepted if c['mode']=='dense']
    preferred=Path(baseline).resolve() if baseline else results_root/(stem+'-dense')/'dense'
    chosen=preferred if preferred in dense else (dense[0] if len(dense)==1 and not baseline else None)
    if len(dense)>1 and chosen is None: notes.append('Multiple Dense runs: specify --baseline-dir; no gains generated.')
    if baseline and chosen is None: notes.append('Requested Dense baseline unavailable or incompatible.')
    roots=([chosen] if chosen else [])+[r for r,c in sorted(accepted,key=lambda x:(x[1]['mode'],x[1].get('allocation','uniform'),x[1].get('ratio',0),str(x[0]))) if c['mode']!='dense']
    for r in dense:
        if r!=chosen: notes.append(f'{r}: alternate Dense reference not selected')
    if not roots: raise ValueError('No completed eligible runs')
    out=results_root/'comparaisons'/f'{stem}-{sha[:12]}'
    generate(roots,out)
    with (out/'README.txt').open('a') as f: f.write('\nDiscovery report:\n'+'\n'.join(notes)+'\n')
    print(f'[Global curves] {len(roots)} runs -> {out}',flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--runs',nargs='+'); g.add_argument('--current'); p.add_argument('--out'); p.add_argument('--results-root',default='results'); p.add_argument('--baseline-dir'); a=p.parse_args()
    if a.current: generate_global(a.current,a.results_root,a.baseline_dir)
    elif a.out: generate(a.runs,a.out)
    else: p.error('--out required with --runs')
