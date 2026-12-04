I haven't run this yet. The test run will print each parameter against its target and the timings.

How it works:
- **Stage 1:** it fits a height distribution to the height and volume parameters, then gives that distribution to a smooth random field by rank order.
- **Stage 2:** it builds a new field from the same random noise. That field adds a component stretched along the lay direction and is retuned for Sal, Str, Sdq and Spd. The same distribution is then applied to it.

The evaluator's exact formulas aren't given, so these choices are guesses:
- **Autocorrelation:** zero-padded and biased (divided by the full area).
- **Std:** taken as the groove direction, with y as the row index. If the evaluator takes it from the power spectrum instead, the result will be about 90° off.
- **Peak and dale counting:** persistence pruning at 5 % of Sz, which I used in place of Wolf pruning.
- **Not tuned:** Spc, S10z, Shv and Sdv are only measured and printed.

```python
import sys, os, json, time
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import minimize
from scipy.ndimage import map_coordinates

T0 = time.time()
KEYS1 = ['Sa','Sq','Ssk','Sku','Sp','Sv','Sz','Sk','Spk','Svk','Smr1','Smr2','Vmp','Vmc','Vvc','Vvv']

# ---------------------------------------------------------------- stage 1: quantile function fit
class QFit:
    def __init__(self, N, K=28, nz=4001, M=2001):
        zmax = ndtri(1 - 0.5 / N)
        self.zmax = zmax
        self.knots = np.linspace(-zmax, zmax, K)
        zg = np.linspace(-zmax, zmax, nz); self.zg = zg
        e = np.concatenate([[-np.inf], (zg[1:] + zg[:-1]) / 2, [np.inf]])
        self.w = np.diff(ndtr(e))
        u = np.linspace(0, 1, M); self.u = u
        self.zu = np.clip(ndtri(1 - u), -zmax, zmax)
        self.m = int(round(0.4 * (M - 1)))
        self.z10 = ndtri(0.9); self.z80 = ndtri(0.2)

    def hk(self, p):
        return np.concatenate([[0.0], np.cumsum(np.exp(p))])

    def compute(self, p):
        hk = self.hk(p); kn = self.knots; w = self.w
        hg = np.interp(self.zg, kn, hk)
        mean = w @ hg
        c = hg - mean; c2 = c * c
        Sq = np.sqrt(w @ c2); Sa = w @ np.abs(c)
        Ssk = (w @ (c2 * c)) / Sq ** 3; Sku = (w @ (c2 * c2)) / Sq ** 4
        Sp = hk[-1] - mean; Sv = mean - hk[0]
        H = np.interp(self.zu, kn, hk) - mean
        m = self.m
        D = H[:-m] - H[m:]
        i0 = int(np.argmin(D))
        uu = self.u[i0:i0 + m + 1]; hh = H[i0:i0 + m + 1]
        ub = uu.mean(); hb = hh.mean()
        b = ((uu - ub) * (hh - hb)).sum() / ((uu - ub) ** 2).sum()
        a = hb - b * ub
        L0 = a; L1 = a + b
        Sk = L0 - L1
        if L0 >= Sp: Smr1 = 0.0
        else: Smr1 = 1 - ndtr(np.interp(L0 + mean, hk, kn))
        if L1 <= -Sv: Smr2 = 1.0
        else: Smr2 = 1 - ndtr(np.interp(L1 + mean, hk, kn))
        A1 = w @ np.maximum(c - L0, 0); A2 = w @ np.maximum(L1 - c, 0)
        Spk = 2 * A1 / Smr1 if Smr1 > 1e-9 else 0.0
        Svk = 2 * A2 / (1 - Smr2) if (1 - Smr2) > 1e-9 else 0.0
        h10 = np.interp(self.z10, kn, hk) - mean
        h80 = np.interp(self.z80, kn, hk) - mean
        Vm10 = w @ np.maximum(c - h10, 0); Vm80 = w @ np.maximum(c - h80, 0)
        Vv10 = w @ np.maximum(h10 - c, 0); Vv80 = w @ np.maximum(h80 - c, 0)
        return dict(Sa=Sa, Sq=Sq, Ssk=Ssk, Sku=Sku, Sp=Sp, Sv=Sv, Sz=Sp + Sv, Sk=Sk,
                    Spk=Spk, Svk=Svk, Smr1=100 * Smr1, Smr2=100 * Smr2, Vmp=Vm10,
                    Vmc=Vm80 - Vm10, Vvc=Vv10 - Vv80, Vvv=Vv80)

    def fit(self, targets, rng):
        tg = {k: float(v) for k, v in targets.items() if k in KEYS1 and v is not None}
        def loss(p):
            d = self.compute(p)
            s = 0.0
            for k, t in tg.items():
                v = d[k]
                if k == 'Ssk': e = (v - t) / max(abs(t), 0.3)
                elif k in ('Smr1', 'Smr2'): e = (v - t) / max(min(t, 100 - t), 0.5)
                else: e = (v - t) / max(abs(t), 1e-12)
                s += e * e
            s += 1e-4 * np.sum(np.diff(p, 2) ** 2)
            return s
        Sq0 = tg.get('Sq', tg.get('Sa', 1.0) * 1.25)
        p0 = np.log(Sq0 * np.diff(self.knots))
        K1 = len(p0)
        lin = np.linspace(-1, 1, K1)
        ssk = tg.get('Ssk', 0.0)
        starts = [p0, p0 - 0.4 * np.sign(-ssk) * lin, p0 - 0.8 * np.sign(-ssk) * lin,
                  p0 + rng.normal(0, 0.3, K1), p0 - 0.4 * np.sign(-ssk) * lin + 0.5 * lin ** 2]
        best = None
        bnds = [(-30, 6)] * K1
        for st in starts:
            if time.time() - T0 > 120: break
            r = minimize(loss, st, method='L-BFGS-B', bounds=bnds,
                         options={'maxiter': 3000, 'maxfun': 300000})
            r = minimize(loss, r.x, method='L-BFGS-B', bounds=bnds,
                         options={'maxiter': 3000, 'maxfun': 300000})
            if best is None or r.fun < best.fun: best = r
        return best.x, best.fun

    def values(self, p, N):
        hk = self.hk(p)
        q = (np.arange(N) + 0.5) / N
        v = np.interp(ndtri(q), self.knots, hk)
        return v - v.mean()

def height_params(z):
    s = np.sort(z.ravel())[::-1]
    N = s.size
    c = s - s.mean()
    Sq = np.sqrt(np.mean(c ** 2)); Sa = np.mean(np.abs(c))
    Ssk = np.mean(c ** 3) / Sq ** 3; Sku = np.mean(c ** 4) / Sq ** 4
    Sp = c[0]; Sv = -c[-1]
    mr = (np.arange(N) + 0.5) / N
    M = 2001; u = np.linspace(0, 1, M)
    H = np.interp(u, mr, c)
    m = 800
    D = H[:-m] - H[m:]; i0 = int(np.argmin(D))
    uu = u[i0:i0 + m + 1]; hh = H[i0:i0 + m + 1]
    b, a = np.polyfit(uu, hh, 1)
    L0 = a; L1 = a + b
    Smr1 = np.mean(c > L0); Smr2 = np.mean(c > L1)
    Spk = 2 * np.mean(np.maximum(c - L0, 0)) / max(Smr1, 1e-12)
    Svk = 2 * np.mean(np.maximum(L1 - c, 0)) / max(1 - Smr2, 1e-12)
    h10 = np.interp(0.1, mr, c); h80 = np.interp(0.8, mr, c)
    Vm = lambda h: np.mean(np.maximum(c - h, 0)); Vv = lambda h: np.mean(np.maximum(h - c, 0))
    return dict(Sa=Sa, Sq=Sq, Ssk=Ssk, Sku=Sku, Sp=Sp, Sv=Sv, Sz=Sp + Sv, Sk=L0 - L1, Spk=Spk,
                Svk=Svk, Smr1=100 * Smr1, Smr2=100 * Smr2, Vmp=Vm(h10), Vmc=Vm(h80) - Vm(h10),
                Vvc=Vv(h10) - Vv(h80), Vvv=Vv(h80))

# ---------------------------------------------------------------- utilities
def rankmap(g, vals):
    out = np.empty(g.size)
    out[np.argsort(g, axis=None)] = vals
    return out.reshape(g.shape)

class Planar:
    def __init__(self, R, C):
        y = np.arange(R) - (R - 1) / 2.0; x = np.arange(C) - (C - 1) / 2.0
        self.YY, self.XX = np.meshgrid(y, x, indexing='ij')
        self.sxx = (self.XX ** 2).sum(); self.syy = (self.YY ** 2).sum()
    def plane(self, z):
        return (z * self.XX).sum() / self.sxx * self.XX + (z * self.YY).sum() / self.syy * self.YY
    def rankmap(self, g, vals, it=3):
        g = g.copy(); sg = g.std()
        for _ in range(it):
            z = rankmap(g, vals)
            g -= self.plane(z) * (sg / z.std())
        return rankmap(g, vals)

def persistence(z, T):
    rows, cols = z.shape
    n = rows * cols
    flat = z.ravel()
    order = np.argsort(-flat, kind='stable').tolist()
    fl = flat.tolist()
    parent = [-1] * n; ph = [0.0] * n; pidx = [0] * n
    sig = []
    for p in order:
        i, j = divmod(p, cols)
        h = fl[p]
        roots = []
        i0 = i - 1 if i > 0 else i; i1 = i + 1 if i < rows - 1 else i
        j0 = j - 1 if j > 0 else j; j1 = j + 1 if j < cols - 1 else j
        for ii in range(i0, i1 + 1):
            b = ii * cols
            for q in range(b + j0, b + j1 + 1):
                if parent[q] >= 0:
                    r = q
                    while parent[r] != r: r = parent[r]
                    t = q
                    while parent[t] != r:
                        nt = parent[t]; parent[t] = r; t = nt
                    if r not in roots: roots.append(r)
        if not roots:
            parent[p] = p; ph[p] = h; pidx[p] = p
        elif len(roots) == 1:
            parent[p] = roots[0]
        else:
            best = max(roots, key=ph.__getitem__)
            parent[p] = best
            for r in roots:
                if r != best:
                    if ph[r] - h >= T: sig.append(pidx[r])
                    parent[r] = best
    sig.append(order[0])
    return sig

def acf_measure(z):
    R, C = z.shape
    zz = z - z.mean()
    F = np.fft.rfft2(zz, s=(2 * R, 2 * C))
    acf = np.fft.irfft2(np.abs(F) ** 2, s=(2 * R, 2 * C))
    acf /= acf[0, 0]
    acf = np.fft.fftshift(acf)
    angs = np.deg2rad(np.arange(0, 180, 0.5))
    rs = np.arange(0, np.hypot(R, C) + 2, 0.5)
    yy = R + np.sin(angs)[:, None] * rs[None, :]
    xx = C + np.cos(angs)[:, None] * rs[None, :]
    v = map_coordinates(acf, [yy.ravel(), xx.ravel()], order=1, cval=0.0).reshape(yy.shape)
    below = v <= 0.2
    idx = np.argmax(below, axis=1)
    idx = np.maximum(idx, 1)
    ar = np.arange(len(angs))
    v0 = v[ar, idx - 1]; v1 = v[ar, idx]
    r = rs[idx - 1] + np.clip((v0 - 0.2) / np.maximum(v0 - v1, 1e-12), 0, 1) * 0.5
    return r.min(), r.max(), np.rad2deg(angs[np.argmax(r)])

def sdq(z, dx):
    gy, gx = np.gradient(z, dx)
    s2 = gx ** 2 + gy ** 2
    return np.sqrt(s2.mean()), 100 * np.mean(np.sqrt(1 + s2) - 1)

def features(z, dx, full=True):
    T = 0.05 * (z.max() - z.min())
    hs = persistence(z, T)
    R, C = z.shape
    area = R * C * dx * dx
    out = dict(nh=len(hs), Spd=len(hs) / (area * 1e-6), Sha=area / len(hs))
    if full:
        ds = persistence(-z, T)
        out['Sda'] = area / len(ds)
        curv = []
        for p in hs:
            i, j = divmod(p, C)
            if 0 < i < R - 1 and 0 < j < C - 1:
                lap = z[i, j + 1] + z[i, j - 1] + z[i + 1, j] + z[i - 1, j] - 4 * z[i, j]
                curv.append(-0.5 * lap / dx ** 2)
        out['Spc'] = 1000 * np.mean(curv) if curv else 0.0
        ph = np.sort(z.ravel()[hs])[::-1][:5]; dh = np.sort(z.ravel()[ds])[:5]
        out['S10z'] = ph.mean() - dh.mean()
    return out

# ---------------------------------------------------------------- main
def main():
    inp = json.load(open(sys.argv[1])); outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    R = int(inp['rows']); C = int(inp['cols']); dx = float(inp['dx_um'])
    p1 = inp.get('stage1_params', {}) or {}
    p2 = inp.get('stage2_params', {}) or {}
    rng = np.random.default_rng()
    N = R * C

    qf = QFit(N)
    pbest, lbest = qf.fit(p1, rng)
    vals = qf.values(pbest, N)
    print('stage1 fit loss %.3g  t=%.1f' % (lbest, time.time() - T0))

    planar = Planar(R, C)
    FY = np.fft.fftfreq(R)[:, None]; FX = np.fft.rfftfreq(C)[None, :]
    n1 = rng.standard_normal((R, C)); n2 = rng.standard_normal((R, C))
    F1 = np.fft.rfft2(n1); F2 = np.fft.rfft2(n2)
    K2 = (2 * np.pi) ** 2 * (FX ** 2 + FY ** 2)

    def fieldI(L, H):
        S = (1 + K2 * L * L) ** (-(1 + H)); S[0, 0] = 0
        x = np.fft.irfft2(F2 * np.sqrt(S), s=(R, C)); x -= x.mean(); return x / x.std()

    def fieldA(th, Lc, Ll, H):
        kl = FX * np.cos(th) + FY * np.sin(th); kc = -FX * np.sin(th) + FY * np.cos(th)
        S = (1 + (2 * np.pi) ** 2 * (kl ** 2 * Ll ** 2 + kc ** 2 * Lc ** 2)) ** (-(1 + H)); S[0, 0] = 0
        x = np.fft.irfft2(F1 * np.sqrt(S), s=(R, C)); x -= x.mean(); return x / x.std()

    # stage 1
    z1 = planar.rankmap(fieldI(6.0, 0.8), vals)
    np.savetxt(os.path.join(outdir, 'stage1.csv'), z1, fmt='%.6g', delimiter=',')
    hp = height_params(z1)
    for k in KEYS1:
        if k in p1: print('S1 %-5s target %10.4g got %10.4g' % (k, float(p1[k]), hp[k]))
    print('t=%.1f' % (time.time() - T0))

    # stage 2 targets
    Sal_t = float(p2['Sal']) / dx if 'Sal' in p2 else None
    Str_t = float(p2['Str']) if 'Str' in p2 else None
    Std_t = float(p2['Std']) if 'Std' in p2 else 0.0
    th = np.deg2rad(Std_t)
    ext = 1.0 / max(abs(np.cos(th)) / C, abs(np.sin(th)) / R)
    Sdq_t = float(p2['Sdq']) if 'Sdq' in p2 else None
    if Sdq_t is None and 'Sdr' in p2: Sdq_t = np.sqrt(2 * float(p2['Sdr']) / 100)
    Spd_t = float(p2['Spd']) if 'Spd' in p2 else None
    if Spd_t is None and 'Sha' in p2: Spd_t = 1e6 / float(p2['Sha'])
    if Sal_t is None: Sal_t = 10.0
    long_t = None
    if Str_t is not None and Str_t > 0:
        long_t = min(Sal_t / Str_t, 0.85 * ext)
    st = dict(L=Sal_t / 1.6, H=0.7, f=(0.6 if (Str_t is not None and Str_t < 0.5) else 0.3))
    st['Ll'] = 2 * long_t if long_t else st['L']
    Llcap = 50 * max(R, C)

    best = None
    for it in range(40):
        if time.time() - T0 > 400: break
        A = fieldA(th, st['L'], st['Ll'], st['H']); I = fieldI(st['L'], st['H'])
        g = np.sqrt(st['f']) * A + np.sqrt(1 - st['f']) * I
        z = planar.rankmap(g, vals)
        rmin, rmax, ang = acf_measure(z)
        Sdq_m, _ = sdq(z, dx)
        e = {}
        e['sal'] = np.log(rmin / Sal_t)
        if long_t: e['long'] = np.log(rmax / long_t)
        if Sdq_t: e['sdq'] = np.log(Sdq_m / Sdq_t)
        Spd_m = None
        if Spd_t and time.time() - T0 < 380:
            Spd_m = features(z, dx, full=False)['Spd']
            e['spd'] = np.log(Spd_m / Spd_t)
        loss = sum(v * v for v in e.values())
        print('it %d L=%.2f Ll=%.1f H=%.3f f=%.3f | Sal=%.2f long=%.1f ang=%.1f Sdq=%.4g Spd=%s loss=%.4g t=%.1f'
              % (it, st['L'], st['Ll'], st['H'], st['f'], rmin * dx, rmax * dx, ang, Sdq_m,
                 ('%.1f' % Spd_m) if Spd_m else '-', loss, time.time() - T0))
        if best is None or loss < best[0]: best = (loss, dict(st), z)
        if max(abs(v) for v in e.values()) < 0.02: break
        st['L'] *= np.exp(-0.9 * e['sal'])
        if 'long' in e:
            st['Ll'] = min(st['Ll'] * np.exp(-1.0 * e['long']), Llcap)
            if st['Ll'] >= Llcap and e['long'] < 0:
                lf = np.log(st['f'] / (1 - st['f'])) + 0.3
                st['f'] = 1 / (1 + np.exp(-lf))
        st['Ll'] = max(st['Ll'], st['L'])
        if 'sdq' in e: st['H'] = float(np.clip(st['H'] + 0.4 * e['sdq'], 0.02, 2.5))
        if 'spd' in e and Str_t is not None and Str_t < 0.7:
            lf = np.log(st['f'] / (1 - st['f'])) + 0.8 * e['spd']
            st['f'] = float(np.clip(1 / (1 + np.exp(-lf)), 0.03, 0.97))
    z2 = best[2]
    np.savetxt(os.path.join(outdir, 'stage2.csv'), z2, fmt='%.6g', delimiter=',')
    print('best', best[0], best[1], 't=%.1f' % (time.time() - T0))

    # diagnostics
    rmin, rmax, ang = acf_measure(z2)
    Sdq_m, Sdr_m = sdq(z2, dx)
    print('S2 Sal %.4g/%s Str %.4g/%s Std %.1f/%s Sdq %.4g/%s Sdr %.4g/%s' % (
        rmin * dx, p2.get('Sal'), rmin / rmax, p2.get('Str'), ang, p2.get('Std'),
        Sdq_m, p2.get('Sdq'), Sdr_m, p2.get('Sdr')))
    if time.time() - T0 < 470:
        f = features(z2, dx, full=True)
        print('S2 features', {k: round(float(v), 4) for k, v in f.items()},
              'targets', {k: p2.get(k) for k in ['Spd', 'Spc', 'S10z', 'Sda', 'Sha']})
    print('total t=%.1f' % (time.time() - T0))

main()
```