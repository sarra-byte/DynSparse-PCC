import torch
import numpy as np
import pandas as pd
import os
import sys
import time
import signal
import select
import threading
import subprocess
import shutil
from pcc_model import PCCModel
from coder import Coder
from data_utils import load_sparse_tensor, sort_spare_tensor, scale_sparse_tensor
from data_utils import write_ply_ascii_geo, read_ply_ascii_geo
from pc_error import pc_error

try:
    import psutil
except ImportError:
    psutil = None

device = torch.device('cpu')
NAN = float('nan')
MB = 1024.0 * 1024.0


# =====================================================================================
#  MEMOIRE
# =====================================================================================
class MemProbe(object):
    """Mesure le pic memoire (RSS) pendant un bloc `with`."""

    def __init__(self, period=0.01):
        if psutil is None:
            raise RuntimeError("psutil est requis : pip install psutil")
        self.period = period
        self.proc = psutil.Process(os.getpid())

    def __enter__(self):
        self.peak_total = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            try:
                tot = self.proc.memory_info().rss

                for c in self.proc.children(recursive=True):
                    try:
                        tot += c.memory_info().rss
                    except psutil.Error:
                        pass

                if tot > self.peak_total:
                    self.peak_total = tot

            except psutil.Error:
                pass

            self._stop.wait(self.period)

    def __exit__(self, *a):
        self._stop.set()
        self._th.join()
        return False

    @property
    def peak_total_mb(self):
        return round(self.peak_total / MB, 2)


# =====================================================================================
#  MACs (convolutions sparses MinkowskiEngine)
# =====================================================================================
class MacCounter(object):
    """MACs theoriques des convolutions sparses.

    MACs = somme_couches( paires * C_in * C_out ).
    """

    def __init__(self, model):
        import MinkowskiEngine as ME

        types = (
            ME.MinkowskiConvolution,
            ME.MinkowskiConvolutionTranspose,
            ME.MinkowskiGenerativeConvolutionTranspose
        )

        self.records = []
        self.handles = [
            m.register_forward_hook(self._hook)
            for m in model.modules() if isinstance(m, types)
        ]
        self.warned = False

    def _hook(self, module, inputs, output):
        self.records.append((
            module,
            inputs[0].coordinate_map_key,
            output.coordinate_map_key,
            output.coordinate_manager
        ))

    def reset(self):
        self.records = []

    def compute(self):
        total = 0

        try:
            for module, kin, kout, cm in self.records:
                kg = module.kernel_generator

                kmap = cm.kernel_map(
                    kin, kout,
                    stride=kg.kernel_stride,
                    kernel_size=kg.kernel_size,
                    dilation=kg.kernel_dilation,
                    region_type=kg.region_type,
                    region_offset=kg.region_offsets,
                    is_transpose=module.is_transpose,
                    is_pool=False
                )

                pairs = sum(int(v[0].numel()) for v in kmap.values())
                total += pairs * int(module.in_channels) * int(module.out_channels)

        except Exception as e:
            if not self.warned:
                print('[MACs] comptage impossible (%s) -> NaN' % e)
                self.warned = True
            total = NAN

        self.records = []
        return float(total)


# =====================================================================================
#  ENERGIE : EnergiBridge (Windows) pilote depuis WSL
# =====================================================================================
def _readline_fd(fd, timeout):
    buf = b''
    end = time.time() + timeout

    while b'\n' not in buf:
        left = end - time.time()
        if left <= 0:
            raise TimeoutError('timeout powershell')

        r, _, _ = select.select([fd], [], [], left)
        if r:
            chunk = os.read(fd, 4096)
            if not chunk:
                raise EOFError('powershell ferme')
            buf += chunk

    return buf.split(b'\n')[0].strip().decode()


def estimate_clock_offset(ps_cmd=None, trials=25):
    ps_cmd = ps_cmd or [
        'powershell.exe', '-NoProfile', '-NoLogo',
        '-NonInteractive', '-Command', '-'
    ]

    q = b"[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()\n"

    try:
        p = subprocess.Popen(
            ps_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0
        )

        fd = p.stdout.fileno()
        best = None

        for k in range(trials + 3):
            t0 = time.time()
            p.stdin.write(q)
            p.stdin.flush()
            w = float(_readline_fd(fd, 20)) / 1000.0
            t1 = time.time()

            if k < 3:
                continue

            cand = (t1 - t0, w - (t0 + t1) / 2.0)
            if best is None or cand[0] < best[0]:
                best = cand

        try:
            p.stdin.close()
            p.terminate()
        except Exception:
            pass

        return best[1], best[0] / 2.0

    except Exception as e:
        print("[EB] ATTENTION : decalage d'horloge Windows/WSL non mesure (%s)" % e)
        return 0.0, NAN


class EnergiBridgeMonitor(object):
    COL = 'PACKAGE_ENERGY (J)'

    def __init__(self, eb_path, eb_outdir, name, interval_ms=200,
                 max_gap_s=5.0, wrap_j=262144.0, ps_cmd=None):

        self.eb_path = eb_path
        self.interval_ms = int(interval_ms)

        if self.interval_ms < 200:
            raise ValueError(
                "eb_interval doit etre >= 200 ms pour EnergiBridge "
                "(valeur recue : %d ms)." % self.interval_ms
            )

        self.max_gap_s = float(max_gap_s)
        self.wrap_j = float(wrap_j)

        eb_outdir = os.path.abspath(eb_outdir)
        os.makedirs(eb_outdir, exist_ok=True)

        self.name = name
        self.csv = os.path.join(
            eb_outdir,
            name + '_energibridge.csv'
        )

        self.ps_cmd = ps_cmd
        self.proc = None
        self.log = None
        self.offset = 0.0
        self.offset_unc = NAN
        self.glitches = 0

    def is_alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if not os.path.exists(self.eb_path):
            raise FileNotFoundError(self.eb_path)

        if os.path.exists(self.csv):
            os.remove(self.csv)

        win_csv = subprocess.check_output(
            ['wslpath', '-w', self.csv]
        ).decode().strip()

        self.offset, self.offset_unc = estimate_clock_offset(self.ps_cmd)

        print('[EB] Decalage horloge Windows-WSL : %.3f s (incertitude ~ %.3f s)'
              % (self.offset, self.offset_unc))

        cmd = [
            self.eb_path,
            '-o', win_csv,
            '-i', str(self.interval_ms),
            '--',
            'ping.exe', '-n', '600', '127.0.0.1'
        ]

        self.log = open(self.csv + '.log', 'w')

        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self.log,
            env=dict(os.environ, RUST_BACKTRACE="1")
        )

        print('[EB] Enregistrement demarre :', self.csv)

        t_end = time.time() + 40

        while time.time() < t_end:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    "EnergiBridge s'est arrete (code %s) ; voir %s.log"
                    % (self.proc.returncode, self.csv)
                )

            try:
                if len(self._read(self.COL)) >= 3:
                    break
            except Exception:
                pass

            time.sleep(0.5)
        else:
            raise RuntimeError('EnergiBridge ne produit aucun echantillon')

        time.sleep(2.0)
        if not self.is_alive():
            raise RuntimeError("EnergiBridge stopped during startup")

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.send_signal(signal.SIGINT)
                self.proc.wait(timeout=8)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass

            self.proc = None

        if self.log is not None:
            try:
                self.log.close()
            except Exception:
                pass
            self.log = None

    def _read(self, col):
        wanted = ('Time', col)

        try:
            df = pd.read_csv(
                self.csv,
                usecols=lambda c: c in wanted,
                on_bad_lines='skip'
            )
        except TypeError:
            df = pd.read_csv(
                self.csv,
                usecols=lambda c: c in wanted,
                error_bad_lines=False
            )

        df = df.apply(pd.to_numeric, errors='coerce').dropna()

        if self.is_alive() and len(df) > 0:
            df = df.iloc[:-1]

        return df

    def _series(self, col):
        df = self._read(col)

        if col not in df.columns or len(df) < 3:
            return None

        t = df['Time'].to_numpy(float) / 1000.0 - self.offset
        e = df[col].to_numpy(float)

        o = np.argsort(t, kind='stable')
        t, e = t[o], e[o]

        k = np.concatenate(([True], np.diff(t) > 0))
        t, e = t[k], e[k]

        d = np.diff(e)

        big = (d < 0) & (np.abs(d) > self.wrap_j / 2.0) if self.wrap_j > 0 else np.zeros_like(d,dtype=bool)
        d[big] += self.wrap_j

        small = d < 0
        self.glitches += int(small.sum())
        if small.any():
            return None

        c = np.concatenate(([0.0], np.cumsum(d)))

        return t, c

    def wait_until(self, t_end, timeout=30.0):
        t_lim = time.monotonic() + timeout

        while time.monotonic() < t_lim:
            try:
                df = self._read(self.COL)

                if len(df) and df['Time'].iloc[-1] / 1000.0 - self.offset >= t_end + 0.05:
                    return True

            except Exception:
                pass

            if not self.is_alive(): return False
            time.sleep(0.5)

        return False

    def window(self, t0, t1, col=None):
        col = col or self.COL
        out = dict(E=NAN, n=0, dt=NAN, ok=False, why='')

        if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
            out['why'] = 'invalid window'
            return out
        self.wait_until(t1)

        try:
            s = self._series(col)
        except (OSError, ValueError, KeyError) as exc:
            out['why'] = 'unreadable energy trace: ' + str(exc)
            return out

        if s is None:
            out['why'] = 'moins de 3 echantillons'
            return out

        t, c = s
        out['dt'] = float(np.median(np.diff(t)))

        if t0 < t[0] or t1 > t[-1]:
            out['why'] = (
                'fenetre [%.1f, %.1f] s hors echantillons [0, %.1f] s'
                % (t0 - t[0], t1 - t[0], t[-1] - t[0])
            )
            return out

        i0 = max(1, min(len(t)-1, int(np.searchsorted(t, t0, side='right'))))
        i1 = max(1, min(len(t)-1, int(np.searchsorted(t, t1, side='left'))))

        gap0 = t[i0] - t[i0 - 1]
        gap1 = t[i1] - t[i1 - 1]

        out['n'] = int(((t >= t0) & (t <= t1)).sum())

        if max(gap0, gap1, float(np.max(np.diff(t[max(0,i0-1):i1+1])))) > self.max_gap_s:
            out['why'] = (
                "trou d'echantillonnage de %.2f s a une borne (> %.1f s)"
                % (max(gap0, gap1), self.max_gap_s)
            )
            return out

        if not np.isfinite(self.offset_unc) or self.offset_unc > self.interval_ms/1000:
            out['why'] = 'invalid clock uncertainty'
            return out
        if out['n'] < 10:
            out['why'] = 'insufficient energy samples'
            return out

        out['E'] = float(
            np.interp(t1, t, c) - np.interp(t0, t, c)
        )
        if not np.isfinite(out['E']) or out['E'] <= 0:
            out['E'] = NAN
            out['why'] = 'invalid energy delta'
            return out
        out['ok'] = True

        return out


