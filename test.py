"""Exploratory reproducible CPU benchmark. Run from PCGCv2 root."""
from instrumentation import *
from interface_l1_pruning import prune, geometry_score
import argparse, json, platform, hashlib, uuid, fcntl, tempfile, math
from safe_runs import archive_run
from datetime import datetime
from pathlib import Path


def log(message):
    print(message, flush=True)


def counts(m):
    return sum(p.numel() for p in m.parameters()),sum(torch.count_nonzero(p).item() for p in m.parameters())


def once(fn):
    wall0=time.time(); t0=time.perf_counter_ns()
    out=fn()
    t1=time.perf_counter_ns(); wall1=time.time()
    return out, (wall0,wall1), (t1-t0)/1e9


def energy(mon, window, elapsed):
    w=mon.window(*window) if mon else dict(E=NAN,ok=False,n=0,why='disabled',dt=NAN)
    return dict(seconds=elapsed,median_s=elapsed,energy_J=w['E'],power_W=w['E']/elapsed if elapsed>0 else NAN,n=1,samples=w['n'],valid=w['ok'],reason=w['why'],sample_dt=w['dt'])


def plots(root, df, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(name, xlabel, ylabel, cols, x='bpp'):
        fig, ax=plt.subplots(figsize=(6.4,4.2))
        plotted=False
        for col,label in cols:
            if col not in summary: continue
            y=summary[col]; valid=np.isfinite(y)&np.isfinite(summary[x])
            if not valid.any(): continue
            xx=summary[x]; yy=y.where(valid); order=np.argsort(xx.to_numpy()); ax.plot(xx.iloc[order],yy.iloc[order], 'o-',label=label)
            plotted=True
        ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.25)
        if plotted: ax.legend()
        else: ax.text(.5,.5,'No valid measurements',transform=ax.transAxes,ha='center')
        fig.tight_layout(); fig.savefig(root/name,dpi=300)
        if name!='rd.jpg': fig.savefig(root/Path(name).with_suffix('.pdf'))
        plt.close(fig)
    save('rd.jpg','Bits / input point','PSNR (dB)', [('mseF,PSNR (p2point)','D1'),('mseF,PSNR (p2plane)','D2')])
    save('latency.png','Bits / input point','Latency (s)', [('enc_seconds','Encoder'),('dec_seconds','Decoder'),('latency_codec_s','Total')])
    save('energy.png','Bits / input point','CPU package energy (J)', [('enc_energy_J','Encoder'),('dec_energy_J','Decoder'),('energy_codec_J','Total')])
    save('power.png','Bits / input point','CPU package power (W)', [('enc_power_W','Encoder'),('dec_power_W','Decoder'),('idle_power_W','Idle'),('power_codec_W','Codec')])
    save('macs.png','Bits / input point','Sparse convolution MACs (G)', [('macs_enc_G','Encoder'),('macs_dec_G','Decoder')])
    if 'mseF,PSNR (p2point)' in summary:
        save('energy_psnr.png','PSNR D1 (dB)','CPU package energy (J)', [('energy_codec_J','Total')], x='mseF,PSNR (p2point)') if 'mseF,PSNR (p2point)' in summary else None
    save('energy_per_point.png','Bits / input point','CPU package energy (J / million input points)', [('energy_J_per_million_points','Codec')])
    save('memory.png','Bits / input point','Sampled peak RSS (MiB)', [('mem_peak_MiB','Codec')])
    save('parameters.png','Bits / input point','Parameters (millions)', [('params_M','Active model'),('bank_M','Profile bank')])
    save('phases.png','Bits / input point','Inclusive phase latency (s)', [(c,c[:-2]) for c in ['neural_enc_s','neural_dec_s','features_enc_s','features_dec_s','coords_enc_s','coords_dec_s']])


def atomic_csv(df, path):
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def start_monitor(a, root, name):
    for attempt in range(3):
        mon = EnergiBridgeMonitor(a.eb_path, str(root), name + '_a' + str(attempt+1), a.eb_interval, 3*a.eb_interval/1000, a.eb_wrap_j)
        try:
            mon.start()
            return mon
        except Exception as exc:
            mon.stop()
            log(f'[EB] startup attempt {attempt+1}/3: {exc}')
            if attempt < 2: time.sleep(2)
    raise RuntimeError('EnergiBridge startup failed; resume later with --resume')


# Recovery measurements are separate from the original latency/quality pass.
# A continuous batch includes loop and file I/O overhead; never label it single-pass.
def recover_energy(a, root, name, fn, original):
    original = dict(original, energy_protocol='single', energy_runs=1,
                    energy_window_s=original['seconds'], recovery_trace='')
    if original['valid'] or a.energy_source != 'energibridge':
        return original
    target = 20 * a.eb_interval / 1000.0
    for attempt in range(3):
        mon = None
        try:
            mon = start_monitor(a, root, name + f'_recovery{attempt+1}')
            # At least target seconds of actual work; no sleep inside window.
            wall0 = time.time(); begin = time.perf_counter(); k = 0
            while k < 1 or time.perf_counter()-begin < target:
                result = fn(); del result; k += 1
                if not mon.is_alive(): break
                if k >= 1000: break
            elapsed = time.perf_counter()-begin; wall1 = time.time()
            w = mon.window(wall0, wall1)
            record = dict(attempt=attempt+1, runs=k, elapsed=elapsed,
                          trace=mon.csv, **w)
            atomic_csv(pd.DataFrame([record]), root/(name+f'_recovery{attempt+1}.csv'))
            if w['ok']:
                return dict(original, energy_J=w['E']/k, power_W=w['E']/elapsed,
                            samples=w['n'], valid=True, reason='', sample_dt=w['dt'],
                            energy_protocol='batch' if k>1 else 'separate_single',
                            energy_runs=k, energy_window_s=elapsed, recovery_trace=mon.csv)
        except Exception as exc:
            log(f'[EB] recovery {attempt+1}/3: {exc}')
        finally:
            if mon: mon.stop()
    return original


def load_repetitions(root):
    detail = root/'diagnostics.csv'
    if not detail.exists(): detail = root/'repetitions.csv'
    if detail.exists():
        df = pd.read_csv(detail)
    else:
        df = pd.read_csv(root/'raw.csv')
    if not {'rate','repeat','enc_valid','dec_valid','idle_valid'}.issubset(df.columns):
        raise RuntimeError('Individual repetitions missing; restore repetitions.csv or legacy raw.csv')
    if df.duplicated(['rate','repeat']).any():
        raise RuntimeError('Duplicate cycle IDs')
    return df


# Public metrics only; full acquisition records remain in diagnostics.csv.
METRICS = ['ratio','bpp','bits','bpp_coords','bpp_feats','input_points','output_points',
    'mseF,PSNR (p2point)','mseF,PSNR (p2plane)','mseF (p2point)','mseF (p2plane)',
    'enc_energy_J','dec_energy_J','energy_codec_J','enc_power_W','dec_power_W','power_codec_W','idle_power_W',
    'enc_seconds','dec_seconds','latency_codec_s','mem_peak_MiB',
    'sparse_conv_macs_enc','sparse_conv_macs_dec','sparse_conv_macs_codec',
    'params','params_nonzero','original_params','profile_bank_params','physical_param_sparsity','weight_sparsity',
    'geometry_score','neural_enc_s','neural_dec_s','features_enc_s','features_dec_s','coords_enc_s','coords_dec_s',
    'energy_J_per_million_points']
PRUNING = ['ratio','params','params_nonzero','original_params','profile_bank_params','physical_param_sparsity','weight_sparsity','geometry_score','eligible_channels','selected_removed_channels','physical_removed_channels','masked_channels']
METRICS = METRICS + [c for c in PRUNING if c not in METRICS]
PUBLIC = [c for c in METRICS if c not in PRUNING]
VARIABLE = ['enc_energy_J','dec_energy_J','energy_codec_J','enc_power_W','dec_power_W','power_codec_W','idle_power_W',
    'enc_seconds','dec_seconds','latency_codec_s','mem_peak_MiB','neural_enc_s','neural_dec_s','features_enc_s','features_dec_s','coords_enc_s','coords_dec_s','energy_J_per_million_points']


def normalize_mse(df):
    df=df.copy()
    for target in ('mseF (p2point)','mseF (p2plane)'):
        matches=[c for c in df.columns if ' '.join(c.split())==target]
        if not matches: continue
        values=pd.to_numeric(df[matches[0]],errors='coerce')
        for c in matches[1:]:
            other=pd.to_numeric(df[c],errors='coerce')
            both=values.notna() & other.notna()
            if not np.allclose(values[both],other[both],rtol=1e-10,atol=1e-12):
                raise ValueError('Conflicting MSE columns: '+target)
            values=values.combine_first(other)
        df=df.drop(columns=matches); df[target]=values
    return df


def aggregate(root, rows, expected):
    df = pd.DataFrame(rows).sort_values(['rate','repeat'])
    if df.empty: raise RuntimeError('No completed cycles')
    # Save the complete record first: resume never depends on aggregate tables.
    atomic_csv(df, root/'diagnostics.csv')
    df = normalize_mse(df)
    for c in ('mseF (p2point)','mseF (p2plane)'):
        if c not in df or df[c].isna().any(): log(f"[Quality] Missing measured {c}; inspect pc_error output")
    for phase in ('enc','dec','idle'):
        valid = df[phase+'_valid'].astype(str).str.lower().eq('true')
        cols = [phase+'_power_W'] + ([phase+'_energy_J'] if phase != 'idle' else [])
        df.loc[~valid, cols] = np.nan
    df['energy_codec_J'] = df.enc_energy_J + df.dec_energy_J
    df['power_codec_W'] = df.energy_codec_J / df.get('energy_effective_seconds',df.latency_codec_s).where(lambda x:x>0)
    df['energy_J_per_million_points'] = df.energy_codec_J * 1e6 / df.input_points.where(df.input_points>0)
    df['sparse_conv_macs_codec'] = df.sparse_conv_macs_enc + df.sparse_conv_macs_dec
    df['bpp_coords'] = df['bits_C.bin'] / df.input_points.where(df.input_points>0)
    df['bpp_feats'] = df['bits_F.bin'] / df.input_points.where(df.input_points>0)
    for c in METRICS:
        if c not in df: df[c] = np.nan
        df[c] = pd.to_numeric(df[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    atomic_csv(df[['rate','repeat','mode']+PUBLIC],root/'repetitions.csv')
    g=df.groupby('rate',sort=True)
    summary=g[METRICS].median()
    summary.insert(0,'mode',g['mode'].agg(lambda x: x.iloc[0] if x.nunique(dropna=False)==1 else 'mixed'))
    summary.insert(1,'repeats_completed',g.size())
    summary.insert(2,'repeats_expected',expected)
    # Unqualified metric names are medians. Mean and sample SD for variable metrics only.
    for c in VARIABLE:
        summary[c+'_mean']=g[c].mean()
        summary[c+'_std']=g[c].std(ddof=1)
    public = summary.drop(columns=PRUNING)
    atomic_csv(public.reset_index(),root/'raw.csv')
    atomic_csv(public.reset_index(),root/'summary.csv')
    pruning = summary[PRUNING].copy()
    pruning.insert(0,'mode',summary['mode'])
    pruning['effective_channel_pruning_pct']=100*pruning.selected_removed_channels/pruning.eligible_channels.where(pruning.eligible_channels>0)
    atomic_csv(pruning.reset_index(),root/'pruning_structure.csv')
    stats=g[METRICS].agg(['mean','std','median','count'])
    stats.columns=[f'{metric}_{stat}' for metric,stat in stats.columns]
    atomic_csv(stats.reset_index(),root/'statistics.csv')
    return df,summary,METRICS


def compare(root, baseline, current, current_df):
    baseline=Path(baseline)
    if baseline.resolve()==root.resolve(): raise ValueError('Baseline must be a separate experiment')
    bc=json.loads((baseline/'config.json').read_text()); cc=json.loads((root/'config.json').read_text())
    keys=['input_sha256','res','rho','scaling_factor','threads','energy_source','eb_interval','eb_wrap_j','idle_seconds','warmup','mem_period','profiling','torch','platform','repeats']
    differences=[k for k in keys if k not in bc or k not in cc or bc[k]!=cc[k]]
    if bc.get('energy_protocol_revision','legacy')!=cc.get('energy_protocol_revision','legacy'): differences.append('energy_protocol_revision')
    if bc.get('mode')!='dense' or differences: raise ValueError('Incompatible dense baseline: '+', '.join(differences))
    if cc.get('mode')=='dense': raise ValueError('Comparison target must be pruned')
    # Checkpoint identity is verified when hashes are available on both sides.
    bh=bc.get('checkpoint_sha256'); ch=cc.get('checkpoint_sha256')
    if bh and ch and any(bh.get(str(r))!=ch.get(str(r)) or not bh.get(str(r)) for r in current.index): raise ValueError('Checkpoint mismatch')
    bd=normalize_mse(load_repetitions(baseline))
    for phase in ('enc','dec','idle'):
        valid=bd[phase+'_valid'].astype(str).str.lower().eq('true')
        for col in [phase+'_power_W']+([phase+'_energy_J'] if phase!='idle' else []): bd.loc[~valid,col]=np.nan
    bd['energy_codec_J']=bd.enc_energy_J+bd.dec_energy_J
    bd['power_codec_W']=bd.energy_codec_J/bd.get('energy_effective_seconds',bd.latency_codec_s).where(lambda x:x>0)
    bd['energy_J_per_million_points']=bd.energy_codec_J*1e6/bd.input_points.where(bd.input_points>0)
    bd['sparse_conv_macs_codec']=bd.sparse_conv_macs_enc+bd.sparse_conv_macs_dec
    bg=bd.groupby('rate'); cg=current_df.groupby('rate')
    if not set(current.index).issubset(bg.groups): raise ValueError('Missing baseline rates')
    out=pd.read_csv(root/'pruning_structure.csv').set_index('rate')
    names={'mseF,PSNR (p2point)':'psnr_d1_dB','mseF,PSNR (p2plane)':'psnr_d2_dB','mseF (p2point)':'mse_d1','mseF (p2plane)':'mse_d2'}
    metrics=['params','params_nonzero','profile_bank_params','bpp','bits','mseF,PSNR (p2point)','mseF,PSNR (p2plane)','mseF (p2point)','mseF (p2plane)']+[c for c in PUBLIC if c in VARIABLE or c.startswith('sparse_conv_macs')]
    comparison={}
    for c in dict.fromkeys(metrics):
        if c not in bd or c not in current_df: continue
        label=names.get(c,c); before=bg[c].median().reindex(out.index); after=cg[c].median().reindex(out.index)
        comparison[label+'_before']=before; comparison[label+'_after']=after
        comparison[label+'_n_before']=bg[c].count(); comparison[label+'_n_after']=cg[c].count()
        if 'PSNR' in c: comparison[label+'_delta']=after-before
        else: comparison[label+'_reduction_pct']=100*(before-after)/before.where(before>0)
    out=pd.concat([out,pd.DataFrame(comparison,index=out.index)],axis=1)
    atomic_csv(out.reset_index(),root/'pruning_analysis.csv')
    (root/'pruning_comparison.json').write_text(json.dumps({'baseline':str(baseline.resolve()),'aggregation':'median of valid repetitions, independent runs','checkpoint_hashes_verified':bool(bh and ch),'matched_config_keys':keys},indent=2))


def finalize(root, rows, expected, baseline=None):
    df,summary,numeric=aggregate(root,rows,expected)
    # Discover a Dense baseline for this exact input unless explicitly supplied.
    cfg=json.loads((root/'config.json').read_text())
    if cfg['mode']!='dense' and not baseline:
        candidate=Path('results')/(Path(cfg['filedir']).stem+'-dense')/'dense'
        if (candidate/'config.json').exists(): baseline=candidate
    if baseline and cfg['mode']!='dense':
        try: compare(root,baseline,summary,df)
        except (ValueError,FileNotFoundError) as exc: log(f'[Comparison] {exc}')
    if cfg.get('only_rate') is not None: return  # no multi-rate plots for targeted reproduction
    if cfg.get('method')=='global_l1':
        from plot_global_l1 import generate_global
    else:
        from plot_results import generate_global
    try:
        generate_global(root, 'results', baseline)
    except Exception as exc:
        log(f'[Global curves] CSVs saved; plotting failed: {exc}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--filedir'); p.add_argument('--outdir',default='./output_dyn'); p.add_argument('--resultdir')
    p.add_argument('--mode',choices=['dense','mask','physic'],default='dense'); p.add_argument('--ratio',type=float,default=.125)
    p.add_argument('--energy_source',choices=['none','energibridge'],default='none'); p.add_argument('--eb_path'); p.add_argument('--eb_interval',type=int,default=200); p.add_argument('--eb_wrap_j',type=float,default=0)
    p.add_argument('--max_rates',type=int,default=7); p.add_argument('--threads',type=int,default=2); p.add_argument('--repeats',type=int,default=3); p.add_argument('--res',type=int,default=1024); p.add_argument('--rho',type=float,default=1); p.add_argument('--scaling_factor',type=float,default=1)
    p.add_argument("--warmup",type=int,choices=[0,1],default=0)
    p.add_argument("--mem-period",type=float,default=.1)
    p.add_argument("--profiling",choices=["simultaneous","light"],default="simultaneous")
    g=p.add_mutually_exclusive_group()
    g.add_argument('--resume',action='store_true')
    g.add_argument('--overwrite',action='store_true',help='Archive existing run and start fresh')
    p.add_argument('--retry-invalid-energy',action='store_true')
    p.add_argument('--plots-only',action='store_true')
    p.add_argument('--baseline-dir',help='Dense experiment directory for before/after comparison')
    p.add_argument('--method',choices=['interface','global_l1'],default='interface')
    p.add_argument('--only-rate',type=int,choices=range(1,8),default=None)
    a=p.parse_args()
    global_l1=a.method=='global_l1' and a.mode!='dense'
    folder='global_l1_'+a.mode if global_l1 else a.mode
    if global_l1 and a.outdir=='./output_dyn' and a.filedir:
        a.outdir=str(Path('output')/(Path(a.filedir).stem+f'-{100*a.ratio:g}pct')/folder)
    if not a.resultdir:
        if not a.filedir: p.error('--filedir or --resultdir required')
        tag='dense' if a.mode=='dense' else f'{100*a.ratio:g}pct'
        a.resultdir=str(Path('results')/(Path(a.filedir).stem+'-'+tag)/folder)
    root=Path(a.resultdir)
    if a.plots_only:
        if a.overwrite: p.error('--overwrite cannot be combined with --plots-only')
        df=load_repetitions(root)
        config_path=root/'config.json'
        expected=json.loads(config_path.read_text()).get('repeats',a.repeats) if config_path.exists() else a.repeats
        finalize(root,df.to_dict('records'),expected,a.baseline_dir); return
    if global_l1 and (Path(a.resultdir).name!=folder or Path(a.outdir).name!=folder): p.error('Global L1 requires separate '+folder+' directories')
    if not global_l1 and any(Path(v).name.startswith('global_l1_') for v in (a.resultdir,a.outdir)): p.error('Global L1 directory requires --method global_l1')
    if not a.filedir or not Path(a.filedir).is_file(): p.error('Existing --filedir required')
    if a.overwrite and a.plots_only: p.error('--overwrite cannot be combined with --plots-only')
    if a.retry_invalid_energy and not a.resume: p.error('--retry-invalid-energy requires --resume')
    # Historical Dense and physical 50% protocol: fixed idle acquisition.
    a.idle_seconds=5.0
    if a.idle_seconds<=0 or a.mem_period<=0: p.error("Invalid monitoring interval")
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    if not 1 <= a.max_rates <= 7 or a.repeats < 1 or a.threads < 1: p.error("Invalid rates, repeats or threads")
    if a.only_rate is not None and a.only_rate > a.max_rates: p.error('--only-rate exceeds --max_rates')
    if not 0 <= a.ratio < 1: p.error("Invalid pruning ratio")
    started=time.perf_counter()
    log(f"DynSparse-PCC | {a.mode} | CPU threads={a.threads} | rates={a.max_rates} | repeats={a.repeats} | energy={a.energy_source}")
    if a.energy_source=='energibridge' and (not a.eb_path or not Path(a.eb_path).is_file()): p.error('Need an existing --eb_path')
    if a.energy_source=='energibridge' and a.eb_interval < 200: p.error('EB interval must be >= 200 ms')
    root=Path(a.resultdir); output=Path(a.outdir)
    lock=open('.dynsparse_measurement.lock','a')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: p.error('Another benchmark is running in this repository')
    config=dict({k:v for k,v in vars(a).items() if k not in ('resume','overwrite','retry_invalid_energy','plots_only','baseline_dir')},torch=torch.__version__,platform=platform.platform(),input_sha256=hashlib.sha256(Path(a.filedir).read_bytes()).hexdigest())
    if a.only_rate is None: config.pop('only_rate',None)
    if a.energy_source=='energibridge': config['eb_sha256']=hashlib.sha256(Path(a.eb_path).read_bytes()).hexdigest()
    config['energy_protocol_revision']='adaptive_recovery_v1'
    if not global_l1: config.pop('method',None)
    else: config['global_l1_revision']='1'
    config['checkpoint_sha256']={str(i):hashlib.sha256(Path(f'./ckpts/r{i}_{v}bpp.pth').read_bytes()).hexdigest() for i,v in enumerate(['0.025','0.05','0.10','0.15','0.25','0.3','0.4'][:a.max_rates],1)}
    if a.mode=='physic': config['physical_memory_revision']='1'
    if global_l1:
        from plot_global_l1 import validate_reference
        fixed=Path(a.baseline_dir) if a.baseline_dir else Path('results')/(Path(a.filedir).stem+'-dense')/'dense'
        validate_reference(fixed,config, allow_legacy_energy=True)
        for path,base in ((root,'results'),(output,'output')):
            canonical=Path(base)/(Path(a.filedir).stem+f'-{100*a.ratio:g}pct')/folder
            if path.resolve()!=canonical.absolute(): p.error('Unsafe Global L1 path: '+str(path))
    if a.overwrite: archive_run(root,output)
    root.mkdir(parents=True,exist_ok=True); output.mkdir(parents=True,exist_ok=True)
    rows=[]
    raw=root/'raw.csv'
    if a.resume:
        if not (root/'config.json').is_file(): p.error('Resume requires existing config.json')
        old=json.loads((root/'config.json').read_text())
        if old.get('allocation','uniform')!='uniform' or old.get('scope','both')!='both': p.error('Cannot resume an incompatible pruning experiment')
        differences=[k for k,v in config.items() if old.get(k)!=v]
        if differences: p.error('Resume configuration mismatch: '+', '.join(differences))
        if raw.exists() or (root/'repetitions.csv').exists() or (root/'diagnostics.csv').exists():
            df=load_repetitions(root)
            if df.duplicated(['rate','repeat']).any(): p.error('Duplicate cycle IDs')
            rows=df.to_dict('records')
    else:
        if raw.exists() or (root/'repetitions.csv').exists() or (root/'diagnostics.csv').exists() or (root/'config.json').exists(): p.error('Existing experiment: use --resume or a new resultdir')
        (root/'config.json').write_text(json.dumps(config,indent=2))
    run_id=uuid.uuid4().hex[:10]
    def complete(r,rep):
        for row in rows:
            if row['rate']==r and row['repeat']==rep:
                return not a.retry_invalid_energy or all(str(row.get(k)).lower()=='true' for k in ('enc_valid','dec_valid'))
        return False
    log("Loading input point cloud...")
    x=load_sparse_tensor(a.filedir,device); xi=scale_sparse_tensor(x,factor=a.scaling_factor) if a.scaling_factor!=1 else x
    rates=['0.025','0.05','0.10','0.15','0.25','0.3','0.4']
    for r,rate in enumerate(rates[:a.max_rates],1):
        if a.only_rate is not None and r != a.only_rate: continue
        if all(complete(r,rep) for rep in range(a.repeats)): continue
        rate_start=time.perf_counter()
        log(f'\n[RATE {r}/{a.max_rates}] nominal checkpoint {rate} bpp: loading model...')
        ckpt=f'./ckpts/r{r}_{rate}bpp.pth'; state=torch.load(ckpt,map_location='cpu')['model']
        profiles={}; stats={}; ratios=[0.] if a.mode=='dense' else [a.ratio]
        for ratio in ratios:
            m=PCCModel().cpu(); m.load_state_dict(state); m.eval(); original,_=counts(m)
            if global_l1:
                from global_l1_pruning import prune_global_l1
                info=prune_global_l1(m,ratio,'mask' if a.mode=='mask' else 'physical')
            else: info=dict(eligible_channels=0,selected_removed_channels=0,physical_removed_channels=0,masked_channels=0) if a.mode=="dense" else prune(m,ratio,'mask' if a.mode=='mask' else 'physical')
            n,nz=counts(m); stats[ratio]=dict(info,params=n,params_nonzero=nz,original_params=original,physical_param_sparsity=1-n/original,weight_sparsity=1-nz/n)
            profiles[ratio]=m
        if a.mode=='physic': del state
        prefix=str(output/f'r{r}'); coders={v:Coder(model=m,filename=prefix) for v,m in profiles.items()}
        # Static profile: identical throughout all repetitions of this checkpoint.
        selected=ratios[0]; coder=coders[selected]; model=profiles[selected]
        def enc(): return coder.encode(xi)
        def dec(): return coder.decode(rho=a.rho)
        log(f"  Selected pruning ratio: {selected:.4f}")
        with torch.no_grad():
            if a.warmup: enc(); dec()
            for rep in range(a.repeats):
                if complete(r,rep): continue
                log(f"  Rate {r}, repetition {rep+1}/{a.repeats}")
                mon=None; mac=None; restores=[]; phases={}; phase_calls={}
                def wrap(obj,name,label):
                    old=getattr(obj,name)
                    def f(*args,**kw):
                        t=time.perf_counter_ns()
                        try: return old(*args,**kw)
                        finally:
                            phases[label]=phases.get(label,0.)+(time.perf_counter_ns()-t)/1e9
                            phase_calls[label]=phase_calls.get(label,0)+1
                    setattr(obj,name,f); restores.append((obj,name,old))
                idle_window=None; idle_elapsed=NAN; mem=None
                try:
                    if a.profiling=='simultaneous':
                        mac=MacCounter(model)
                        for owner,attr,name,label in [(model,'encoder','forward','neural_enc'),(model,'decoder','forward','neural_dec'),(coder,'feature_coder','encode','features_enc'),(coder,'feature_coder','decode','features_dec'),(coder,'coordinate_coder','encode','coords_enc'),(coder,'coordinate_coder','decode','coords_dec')]:
                            obj=getattr(owner,attr,None)
                            if callable(getattr(obj,name,None)): wrap(obj,name,label)
                    if a.energy_source=='energibridge':
                        try:
                            mon=start_monitor(a,root,f'r{r}_rep{rep}_{run_id}')
                            _,idle_window,idle_elapsed=once(lambda:time.sleep(a.idle_seconds))
                        except RuntimeError as exc:
                            log(f'[EB] {exc}; original codec pass continues')
                    # Keep the original MAC hook records, but defer map extraction.
                    # RSS includes any retained coordinate maps and instrumentation.
                    from contextlib import nullcontext
                    log('    Encoding...')
                    with (MemProbe(period=a.mem_period) if mac else nullcontext()) as mem:
                        enc_result,ew,et=once(enc)
                        del enc_result
                        er=mac.records if mac else []; 
                        if mac: mac.reset()
                        out,dw,dt=once(dec)
                        dr=mac.records if mac else []
                    log(f'    Enc={et:.3f}s | Dec={dt:.3f}s')
                    # Wait for the trailing energy sample before stopping acquisition.
                    if mon: mon.wait_until(dw[1])
                    e=energy(mon,ew,et); d=energy(mon,dw,dt)
                    idle=energy(mon,idle_window,idle_elapsed) if idle_window else {'power_W':NAN}
                finally:
                    if mon: mon.stop()
                    if mac:
                        for h in mac.handles: h.remove()
                    for obj,name,old in restores: setattr(obj,name,old)
                me=md=NAN
                if mac:
                    mac.records=er; me=mac.compute(); mac.records=dr; md=mac.compute()
                    er.clear(); dr.clear()
                row=dict(rate=r,repeat=rep,mode=a.mode,ratio=selected,**stats[selected],profile_bank_params=sum(v['params'] for v in stats.values()),idle_power_W=idle['power_W'],offset_unc_s=mon.offset_unc if mon else NAN,profiling=a.profiling)
                for phase,values in [('enc',e),('dec',d)]: row.update({phase+'_'+k:v for k,v in values.items()})
                row.update(idle_valid=idle.get('valid',False),idle_samples=idle.get('samples',0),idle_reason=idle.get('reason','disabled'))
                row.update(energy_codec_J=e['energy_J']+d['energy_J'],latency_codec_s=et+dt)
                row['incremental_energy_J']=row['energy_codec_J']-idle['power_W']*(et+dt)
                if a.scaling_factor!=1: out=scale_sparse_tensor(out,factor=1/a.scaling_factor)
                ply=prefix+'_dec.ply'; write_ply_ascii_geo(ply,out.C.detach().cpu().numpy()[:,1:])
                quality=pc_error(a.filedir,ply,res=a.res,normal=True,show=False).iloc[0].to_dict()
                suffixes=['_C.bin','_F.bin','_H.bin','_num_points.bin']
                bits={s:os.path.getsize(prefix+s)*8 for s in suffixes}
                # Preserve pc_error values; normalize whitespace during aggregation.
                row.update(quality); row.update(bits=sum(bits.values()),bpp=sum(bits.values())/len(x),input_points=len(x),output_points=len(out),sparse_conv_macs_enc=me,sparse_conv_macs_dec=md,mem_peak_MiB=mem.peak_total_mb if mem else NAN,geometry_score=geometry_score(xi))
                row.update({'bits'+k:v for k,v in bits.items()})
                for label in ['neural_enc','neural_dec','features_enc','features_dec','coords_enc','coords_dec']:
                    row[label+'_s']=phases.get(label,NAN); row[label+'_calls']=phase_calls.get(label,0)
                row['energy_trace']=mon.csv if mon else ''
                row['run_id']=run_id
                # Preserve original acquisition evidence even when recovery succeeds.
                for phase, values in [('enc',e),('dec',d)]:
                    row.update({phase+'_original_'+k:v for k,v in values.items()})
                # Quality, bits, MACs and latency above belong only to the original pass.
                if a.energy_source=='energibridge' and not (e['valid'] and d['valid']):
                    with tempfile.TemporaryDirectory(prefix='energy_', dir=str(output)) as tmp:
                        recovery_coder=Coder(model=model,filename=str(Path(tmp)/'enc'))
                        e=recover_energy(a,root,f'r{r}_rep{rep}_{run_id}_enc',lambda:recovery_coder.encode(xi),e)
                        d=recover_energy(a,root,f'r{r}_rep{rep}_{run_id}_dec',dec,d)
                        del recovery_coder
                else:
                    e=recover_energy(a,root,'unused',enc,e)
                    d=recover_energy(a,root,'unused',dec,d)
                for phase,values in [('enc',e),('dec',d)]:
                    row.update({phase+'_'+k:v for k,v in values.items()})
                row['energy_codec_J']=e['energy_J']+d['energy_J']
                row['incremental_energy_J']=NAN  # idle from another window is not a batch correction
                row['energy_effective_seconds']=e['energy_window_s']/e['energy_runs']+d['energy_window_s']/d['energy_runs']
                previous=[v for v in rows if v['rate']==r and v['repeat']==rep]
                if previous:
                    archive=root/f'replaced_{run_id}_r{r}_rep{rep}.csv'
                    atomic_csv(pd.DataFrame(previous),archive)
                    if not (e['valid'] and d['valid']):
                        atomic_csv(pd.DataFrame([row]),root/f'failed_{run_id}_r{r}_rep{rep}.csv')
                        log('    Retry invalid; original row retained')
                        if a.mode=='physic': del out
                        continue
                rows=[v for v in rows if not (v['rate']==r and v['repeat']==rep)]+[row]
                aggregate(root,rows,a.repeats)
                log(f"    BPP={row['bpp']:.6f} | energy valid: {e['valid']}/{d['valid']} | raw.csv saved")
                del out
                if a.mode=='physic':
                    # Hooks have been removed and MACs computed; release references.
                    restores.clear()
                    if mac: mac.handles.clear()
                    mac=None
                    obj=owner=old=None
        if a.mode=='physic':
            # No previous rate model or coder should survive into the next load.
            restores.clear()
            if mac: mac.handles.clear()
            mac=None
            obj=owner=old=None
            del coder, model, m, profiles, coders
        log(f"[RATE {r}] complete in {time.perf_counter()-rate_start:.1f}s")
    finalize(root,rows,a.repeats,a.baseline_dir)
    log(f'Completed: {root} | elapsed={time.perf_counter()-started:.1f}s')

if __name__=='__main__': main()
