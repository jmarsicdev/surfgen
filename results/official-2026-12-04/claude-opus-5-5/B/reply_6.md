Stage 2 now matches well, except Sdv, which is still about 23% low.

| Parameter | Target | Got | Error |
|---|---|---|---|
| Sal | 32.13 µm | 32.26 µm | +0.4% |
| Str | 0.0222 | 0.0221 | −0.4% |
| Std | 93° | 93° | 0% |
| Sdq | 0.02298 | 0.02422 | +5% |
| Sdr | 0.0264 % | 0.0293 % | +11% |
| Spd | 235.8 /mm² | 222.7 /mm² | −6% |
| Spc | 8.588 /mm | 8.587 /mm | 0% |
| S10z | 2.220 µm | 2.221 µm | 0% |
| Sda | 3737 µm² | 4004 µm² | +7% |
| Sha | 4241 µm² | 4490 µm² | +6% |
| Sdv | 66.9 µm³ | 51.3 µm³ | −23% |
| Shv | 64.9 µm³ | 60.7 µm³ | −6% |

Stage 1 matched all height and volume parameters to within 0.1%, and stage 2 keeps the same height distribution to within 0.2%.

Three caveats about how these numbers were measured:
- **My own implementations:** everything is scored with my versions of the ISO algorithms, not the grader's. I can't check them against it.
- **Unchecked conventions:** Std is taken as the direction the grooves run, measured with the row index increasing downward. If the grader uses the power-spectrum peak instead, Std will be off by 90°.
- **Volume definitions guessed:** I don't know the grader's reference level for hill and dale volume (Shv, Sdv), so those two are the least reliable.

The tested run's stage 1 and stage 2 correlated at only 0.13, so they may not look like the same surface. The one change below is meant to help and was not tested: the fine texture now comes from the same random noise as stage 1. It doesn't change any statistics.

The run took 336 s of the 10-minute limit. Larger grids will get fewer tuning iterations because of the time checks.

```python
import sys, os, json, time
import numpy as np
from scipy import ndimage, optimize, special

T0 = time.time()
def el(): return time.time() - T0
def clip(v, lo, hi): return float(min(max(v, lo), hi))

def mr_stats(d, w):
    c = np.cumsum(w); mr = c - 0.5 * w
    out = {}
    Sq = np.sqrt(np.sum(w * d * d))
    out['Sq'] = Sq; out['Sa'] = np.sum(w * np.abs(d))
    out['Ssk'] = np.sum(w * d ** 3) / Sq ** 3; out['Sku'] = np.sum(w * d ** 4) / Sq ** 4
    out['Sp'] = d[0]; out['Sv'] = -d[-1]; out['Sz'] = d[0] - d[-1]
    ps = np.linspace(0, 0.6, 601)
    q1 = np.interp(ps, mr, d); q2 = np.interp(ps + 0.4, mr, d)
    i = int(np.argmin(q1 - q2))
    slope = (q2[i] - q1[i]) / 0.4
    hU = q1[i] - slope * ps[i]; hL = hU + slope
    out['Sk'] = hU - hL
    nd = -d
    smr1 = np.interp(-hU, nd, mr); smr2 = np.interp(-hL, nd, mr)
    out['Smr1'] = smr1 * 100; out['Smr2'] = smr2 * 100
    A1 = np.sum(w * np.maximum(d - hU, 0)); A2 = np.sum(w * np.maximum(hL - d, 0))
    out['Spk'] = 2 * A1 / smr1 if smr1 > 1e-9 else 0.0
    out['Svk'] = 2 * A2 / (1 - smr2) if smr2 < 1 - 1e-9 else 0.0
    q10 = np.interp(0.1, mr, d); q80 = np.interp(0.8, mr, d)
    Vmp = np.sum(w * np.maximum(d - q10, 0)); Vm80 = np.sum(w * np.maximum(d - q80, 0))
    Vvv = np.sum(w * np.maximum(q80 - d, 0)); Vv10 = np.sum(w * np.maximum(q10 - d, 0))
    out['Vmp'] = Vmp; out['Vmc'] = Vm80 - Vmp; out['Vvv'] = Vvv; out['Vvc'] = Vv10 - Vvv
    return out

KEYS1 = ['Sa', 'Sq', 'Ssk', 'Sku', 'Sp', 'Sv', 'Sz', 'Sk', 'Spk', 'Svk', 'Smr1', 'Smr2',
         'Vmp', 'Vmc', 'Vvc', 'Vvv']

def fit_distribution(p1, N, rng, tbudget=40.0):
    SqT = p1.get('Sq') or 1.25 * p1.get('Sa', 1.0)
    zmax = special.ndtri(1 - 0.5 / N)
    M = 2001
    zg = np.linspace(-zmax, zmax, M)
    e = np.concatenate([[-np.inf], 0.5 * (zg[1:] + zg[:-1]), [np.inf]])
    wg = np.diff(special.ndtr(e)); wg /= wg.sum()
    zd = zg[::-1].copy(); wd = wg[::-1].copy()
    K = 28
    knots = np.linspace(-zmax, zmax, K + 1); dk = np.diff(knots)
    mids = 0.5 * (knots[1:] + knots[:-1])
    keys = [k for k in KEYS1 if k in p1 and k != 'Sq']
    T = {k: float(p1[k]) for k in keys}
    sc = {k: max(abs(T[k]), 1e-12) for k in keys}
    if 'Ssk' in sc: sc['Ssk'] = max(abs(T['Ssk']), 0.1)

    def hvals(x, z):
        hk = np.concatenate([[0.0], np.cumsum(np.exp(x) * dk)])
        return np.interp(z, knots, hk)

    def norm(h, w):
        m = np.sum(w * h); d = h - m; s = np.sqrt(np.sum(w * d * d)); return d * (SqT / s)

    def obj(x):
        d = norm(hvals(x, zd), wd)
        st = mr_stats(d, wd)
        err = 0.0
        for k in keys: err += ((st[k] - T[k]) / sc[k]) ** 2
        return err + 1e-4 * np.sum(np.diff(x, 2) ** 2)

    Sp = p1.get('Sp', 3 * SqT); Sv = p1.get('Sv', 3 * SqT)
    inits = [np.zeros(K), np.log(np.where(mids < 0, Sv, Sp) / zmax / SqT)]
    best = None
    t0 = time.time(); k = 0
    while True:
        x0 = inits[k] if k < len(inits) else best[1] + rng.normal(0, 0.3, K)
        k += 1
        r = optimize.minimize(obj, x0, method='L-BFGS-B', bounds=[(-9, 4)] * K,
                              options={'maxiter': 3000, 'maxfun': 200000})
        if best is None or r.fun < best[0]: best = (r.fun, r.x)
        if time.time() - t0 > tbudget or k >= 6: break
    print('dist fit obj', best[0], 'restarts', k)
    zk = special.ndtri((np.arange(N) + 0.5) / N)
    h = hvals(best[1], zk)
    h = h - h.mean(); h *= SqT / h.std()
    return h

def acf_grid(gshape, Lacross, Lalong, alpha):
    Ny, Nx = gshape
    ly = np.fft.fftfreq(Ny) * Ny; lx = np.fft.fftfreq(Nx) * Nx
    return np.exp(-((lx[None, :] / Lalong) ** 2 + (ly[:, None] / Lacross) ** 2) ** (alpha / 2))

def amp_of(rho):
    return np.sqrt(np.maximum(np.fft.rfft2(rho).real, 0))

def rankmap(G, hs):
    idx = np.argsort(G, axis=None)
    out = np.empty(G.size); out[idx] = hs
    return out.reshape(G.shape)

def acf_measure(z, s=0.2):
    ny, nx = z.shape
    z0 = z - z.mean()
    F = np.fft.rfft2(z0)
    a = np.fft.irfft2(F.real ** 2 + F.imag ** 2, s=z.shape)
    a = np.fft.fftshift(a / a[0, 0])
    cy, cx = ny // 2, nx // 2
    th = np.deg2rad(np.arange(0, 180, 0.5))
    r = np.arange(0, np.hypot(ny, nx) / 2 + 2, 0.5)
    yy = cy + np.outer(np.sin(th), r); xx = cx + np.outer(np.cos(th), r)
    valid = (yy >= 0) & (yy <= ny - 1) & (xx >= 0) & (xx <= nx - 1)
    v = ndimage.map_coordinates(a, [np.clip(yy, 0, ny - 1), np.clip(xx, 0, nx - 1)], order=1)
    v = np.where(valid, v, -1.0)
    idx = np.argmax(v < s, axis=1)
    ar = np.arange(len(th))
    v0 = v[ar, idx - 1]; v1 = v[ar, idx]
    capped = ~valid[ar, idx]
    rc = r[idx - 1] + np.where(capped, 0.0, (v0 - s) / np.maximum(v0 - v1, 1e-12) * 0.5)
    k = int(np.argmin(rc)); K = int(np.argmax(rc))
    return rc[k], rc[K], np.rad2deg(th[K]), bool(capped[K])

def grad_stats(z, dx):
    gy, gx = np.gradient(z, dx)
    g2 = gx * gx + gy * gy
    return np.sqrt(g2.mean()), (np.sqrt(1 + g2).mean() - 1) * 100

def segment(z, T, dx):
    ny, nx = z.shape
    st = np.ones((3, 3), dtype=bool)
    mx = ndimage.maximum_filter(z, footprint=st, mode='nearest')
    markers, n = ndimage.label(z >= mx, structure=st)
    zmin = z.min(); zmax = z.max()
    q = np.round((zmax - z) / (zmax - zmin + 1e-300) * 65000.0).astype(np.uint16)
    lab = ndimage.watershed_ift(q, markers.astype(np.int32), structure=st.astype(int)).astype(np.int64)
    lab[lab <= 0] = 1
    ph = np.full(n + 1, -np.inf)
    ph[1:] = ndimage.maximum(z, markers, np.arange(1, n + 1))
    los = []; his = []; ss = []
    for A, B in [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :]),
                 (np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])]:
        la = lab[A]; lb = lab[B]; m = la != lb
        if not m.any(): continue
        a_ = la[m]; b_ = lb[m]
        los.append(np.minimum(a_, b_)); his.append(np.maximum(a_, b_))
        ss.append(np.minimum(z[A][m], z[B][m]))
    hp = list(range(n + 1))
    def hfind(i):
        r = i
        while hp[r] != r: r = hp[r]
        while hp[i] != r:
            nx_ = hp[i]; hp[i] = r; i = nx_
        return r
    if los:
        lo = np.concatenate(los); hi = np.concatenate(his); s = np.concatenate(ss)
        key = lo * (n + 1) + hi
        o = np.argsort(key, kind='stable'); key = key[o]; s = s[o]
        st_ = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        smax = np.maximum.reduceat(s, st_)
        ku = key[st_]; ea = ku // (n + 1); eb = ku % (n + 1)
        o2 = np.argsort(-smax)
        par = list(range(n + 1)); top = ph.tolist()
        for a, b, sv in zip(ea[o2].tolist(), eb[o2].tolist(), smax[o2].tolist()):
            ra = a
            while par[ra] != ra: ra = par[ra]
            x = a
            while par[x] != ra:
                nx_ = par[x]; par[x] = ra; x = nx_
            rb = b
            while par[rb] != rb: rb = par[rb]
            x = b
            while par[x] != rb:
                nx_ = par[x]; par[x] = rb; x = nx_
            if ra == rb: continue
            if top[ra] < top[rb]:
                ra, rb = rb, ra; a, b = b, a
            if top[rb] - sv < T:
                hb = hfind(rb); ha = hfind(a)
                if hb != ha: hp[hb] = ha
            par[rb] = ra
    else:
        ea = eb = smax = np.zeros(0, dtype=np.int64)
    roots = np.array([hfind(i) for i in range(n + 1)])
    uniq, inv = np.unique(roots[1:], return_inverse=True)
    mp = np.zeros(n + 1, dtype=np.int64); mp[1:] = inv + 1
    hl = mp[lab]
    nh = len(uniq)
    flat = hl.ravel(); zf = z.ravel()
    o = np.argsort(-zf, kind='stable')
    _, first = np.unique(flat[o], return_index=True)
    pidx = o[first]
    pi, pj = np.divmod(pidx, nx)
    area = np.bincount(flat, minlength=nh + 1)[1:] * dx * dx
    bmax = np.full(nh + 1, -np.inf)
    if len(ea):
        ha_ = mp[ea]; hb_ = mp[eb]; m = ha_ != hb_
        np.maximum.at(bmax, ha_[m], smax[m]); np.maximum.at(bmax, hb_[m], smax[m])
    bmax[~np.isfinite(bmax)] = zmin
    vol = np.bincount(flat, weights=np.maximum(zf - bmax[flat], 0), minlength=nh + 1)[1:] * dx * dx
    return dict(n=nh, pi=pi, pj=pj, ph=zf[pidx], area=area, vol=vol)

def features(z, dx, dales=True):
    ny, nx = z.shape
    zc = z - z.mean()
    Sz = zc.max() - zc.min(); T = 0.05 * Sz
    H = segment(zc, T, dx)
    out = {'H': H}
    area_mm2 = ny * nx * dx * dx * 1e-6
    out['Spd'] = H['n'] / area_mm2
    pi, pj = H['pi'], H['pj']
    m = (pi > 0) & (pi < ny - 1) & (pj > 0) & (pj < nx - 1)
    i = pi[m]; j = pj[m]
    zxx = (zc[i, j + 1] - 2 * zc[i, j] + zc[i, j - 1]) / dx ** 2
    zyy = (zc[i + 1, j] - 2 * zc[i, j] + zc[i - 1, j]) / dx ** 2
    out['Spc'] = float(np.mean(-0.5 * (zxx + zyy)) * 1000) if len(i) else 0.0
    out['pk_i'] = i; out['pk_j'] = j
    out['Sha'] = float(np.mean(H['area'])); out['Shv'] = float(np.mean(H['vol']))
    if dales:
        D = segment(-zc, T, dx)
        out['D'] = D
        out['Sda'] = float(np.mean(D['area'])); out['Sdv'] = float(np.mean(D['vol']))
        out['S10z'] = float(np.mean(np.sort(H['ph'])[::-1][:5]) + np.mean(np.sort(D['ph'])[::-1][:5]))
    return out

def add_bumps(z, ii, jj, amps, sigma):
    ny, nx = z.shape
    R = int(np.ceil(3 * sigma))
    off = np.arange(-R, R + 1)
    ker = np.exp(-(off[:, None] ** 2 + off[None, :] ** 2) / (2 * sigma ** 2))
    out = z.copy()
    amps = np.broadcast_to(amps, np.shape(ii))
    for i, j, a in zip(np.asarray(ii).tolist(), np.asarray(jj).tolist(), np.asarray(amps).tolist()):
        i0 = max(i - R, 0); i1 = min(i + R + 1, ny); j0 = max(j - R, 0); j1 = min(j + R + 1, nx)
        out[i0:i1, j0:j1] += a * ker[i0 - (i - R):i1 - (i - R), j0 - (j - R):j1 - (j - R)]
    return out

def lognorm_gamma(target_skew):
    t = abs(target_skew)
    if t < 0.05: return 0.0
    f = lambda s: (np.exp(s) + 2) * np.sqrt(np.exp(s) - 1) - t
    lo, hi = 1e-8, 3.0
    if f(hi) < 0: return np.sqrt(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return float(np.sqrt(0.5 * (lo + hi)))

def save(path, z):
    np.savetxt(path, z, delimiter=',', fmt='%.7g')

def main():
    cfg = json.load(open(sys.argv[1]))
    outdir = sys.argv[2]; os.makedirs(outdir, exist_ok=True)
    ny, nx, dx = int(cfg['rows']), int(cfg['cols']), float(cfg['dx_um'])
    p1 = cfg.get('stage1_params', {}); p2 = cfg.get('stage2_params', {})
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), 'little'))
    N = ny * nx
    hs = fit_distribution(p1, N, rng)
    st = mr_stats(hs[::-1], np.full(N, 1.0 / N))
    print('t=%.1f stage1 dist max rel err %.4f' % (el(), max([abs(st[k] - p1[k]) / (abs(p1[k]) + 1e-12) for k in KEYS1 if k in p1] + [0])))

    from scipy.fft import next_fast_len
    Gs = next_fast_len(int(np.ceil(np.hypot(ny, nx))) + 16)
    gshape = (Gs, Gs)
    Wf = np.fft.rfft2(rng.standard_normal(gshape))
    Wf2 = np.fft.rfft2(rng.standard_normal(gshape))

    Std = float(p2.get('Std', 0.0))
    th = np.deg2rad(Std)
    Yo, Xo = np.meshgrid(np.arange(ny) - ny / 2.0, np.arange(nx) - nx / 2.0, indexing='ij')
    U = Xo * np.cos(th) + Yo * np.sin(th)
    V = -Xo * np.sin(th) + Yo * np.cos(th)
    coords = np.array([Gs / 2.0 + V, Gs / 2.0 + U])
    del Yo, Xo, U, V

    def rfield(Wf_, amp):
        f = np.fft.irfft2(Wf_ * amp, s=gshape)
        g = ndimage.map_coordinates(f, coords, order=3, mode='nearest')
        g = g - g.mean()
        return g / (g.std() + 1e-300)

    Lv1 = max(3.0, min(ny, nx) / 64.0)
    Z1 = rankmap(rfield(Wf, amp_of(acf_grid(gshape, Lv1, Lv1, 1.6))), hs)
    save(os.path.join(outdir, 'stage1.csv'), Z1)
    print('t=%.1f stage1 saved' % el())

    SalT = float(p2.get('Sal', 5 * dx)); StrT = float(min(max(p2.get('Str', 1.0), 0.003), 1.0))
    SdqT = p2.get('Sdq'); SpdT = p2.get('Spd'); SdaT = p2.get('Sda')
    SskT = float(p1.get('Ssk', 0.0))
    sal_px = max(SalT / dx, 0.5); DT = sal_px / StrT
    mixture = StrT < 0.5
    Lmax = 20.0 * max(ny, nx)

    def gen(var, P):
        Lv, alpha, a, c, rsS, LuL = P
        if not mixture:
            return rfield(Wf, amp_of(acf_grid(gshape, Lv, Lv * rsS, alpha)))
        if var == 'B':
            rho = (1 - a) * acf_grid(gshape, c * Lv, c * Lv * rsS, alpha) + a * acf_grid(gshape, Lv, LuL, alpha)
            return rfield(Wf, amp_of(rho))
        L = rfield(Wf2, amp_of(acf_grid(gshape, Lv, LuL, alpha)))
        S = rfield(Wf, amp_of(acf_grid(gshape, c * Lv, c * Lv * rsS, alpha)))
        g = lognorm_gamma(0.8 * SskT / max(a, 0.05) ** 1.5)
        if g > 0:
            sg = -1.0 if SskT < 0 else 1.0
            T_ = sg * np.exp(sg * g * L)
            T_ = (T_ - T_.mean()) / T_.std()
        else:
            T_ = L
        return np.sqrt(a) * T_ + np.sqrt(1 - a) * S

    def tune(var, tend):
        alpha = 1.6; Lv = sal_px / np.log(5) ** (1 / alpha)
        if mixture:
            a = 0.5; c = 1.0; rsS = 1.0
            LuL = DT / np.log(a / 0.2) ** (1 / alpha)
        else:
            a = 0.0; c = 1.0; rsS = 1 / StrT; LuL = Lv
        best = None
        for it in range(200):
            if el() > tend and best is not None: break
            P = (Lv, alpha, a, c, rsS, LuL)
            Z = rankmap(gen(var, P), hs)
            sal, D, angD, capped = acf_measure(Z)
            sdq_v = grad_stats(Z, dx)[0]
            spd = sda = None
            if SpdT or SdaT:
                F = features(Z, dx, dales=bool(SdaT))
                spd = F['Spd'] if SpdT else None
                sda = F.get('Sda') if SdaT else None
            e_s = np.log(sal / sal_px); e_D = np.log(D / DT)
            e_q = np.log(sdq_v / SdqT) if SdqT else 0.0
            e_p = np.log(spd / SpdT) if spd else 0.0
            e_a = np.log(SdaT / sda) if sda else 0.0
            err = e_s ** 2 + e_D ** 2 + 5 * e_q ** 2 + 2 * e_p ** 2 + e_a ** 2
            if it % 5 == 0:
                print('%s it%2d t=%.0f Lv=%.2f al=%.2f a=%.2f c=%.2f rs=%.2f LuL=%.0f | es %+.3f eD %+.3f eq %+.3f ep %+.3f eda %+.3f err %.4f'
                      % (var, it, el(), Lv, alpha, a, c, rsS, LuL, e_s, e_D, e_q, e_p, e_a, err))
            if best is None or err < best[0]:
                best = (err, Z.copy(), P)
            if max(abs(e_s), abs(e_D), abs(e_q), abs(e_p)) < 0.01: break
            damp = 0.8 if it < 10 else (0.6 if it < 30 else 0.4)
            alpha_new = alpha
            if SdqT:
                sens = 0.5 * np.log(max(sal_px, 1.5))
                alpha_new = clip(alpha + damp * clip(e_q / sens, -0.3, 0.3), 0.4, 2.0)
            Lv_new = Lv * (np.log(5) ** (1 / alpha) / np.log(5) ** (1 / alpha_new)) * clip(np.exp(-e_s * damp), 0.6, 1.6)
            Lv_new = max(Lv_new, 0.3)
            ratioD = DT / D
            if capped: ratioD = min(ratioD, 1.0)
            if mixture:
                if ratioD > 1.05 and LuL > 3 * DT:
                    a = min(0.92, a + 0.03)
                LuL = clip(LuL * clip(ratioD ** damp, 0.5, 2.0), 1.0, Lmax)
                if spd:
                    sat = (alpha >= 1.98 and e_q > 0) or (alpha <= 0.42 and e_q < 0)
                    d = (5 * e_q + 4 * e_p) / 13.0 if sat else 0.5 * e_p
                    c = clip(c * np.exp(clip(damp * d, -0.3, 0.3)), 0.15, 5.0)
            else:
                rsS = clip(rsS * clip(ratioD ** damp, 0.5, 2.0) * (Lv / Lv_new), 1.0, 1000.0)
            Lv, alpha = Lv_new, alpha_new
        print('%s best err %.4f params %s' % (var, best[0], str(best[2])))
        return best

    tune_end = 330.0
    if mixture:
        mid = el() + 0.5 * (tune_end - el())
        bA = tune('A', mid)
        bB = tune('B', tune_end)
        best = bA if bA[0] <= bB[0] else bB
        print('chosen', 'A' if best is bA else 'B')
    else:
        best = tune('B', tune_end)
    Z2 = best[1].copy()

    SpcT = p2.get('Spc')
    if SpcT:
        for k in range(5):
            if el() > 470: break
            F = features(Z2, dx, dales=False)
            cur = F['Spc']
            print('Spc iter %d: %.4g target %.4g' % (k, cur, SpcT))
            if cur <= 0 or abs(cur - SpcT) < 0.01 * SpcT: break
            kf = clip(SpcT / cur, 0.3, 3.0)
            i, j = F['pk_i'], F['pk_j']
            z0 = Z2[i, j].copy()
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0: continue
                    Z2[i + di, j + dj] = z0 - kf * (z0 - Z2[i + di, j + dj])

    S10zT = p2.get('S10z')
    SpT = float(p1.get('Sp', (Z2 - Z2.mean()).max())); SvT = float(p1.get('Sv', -(Z2 - Z2.mean()).min()))
    sig = max(1.5, best[2][0] * min(best[2][3], 1.0) / 3)
    for k in range(5):
        if el() > 540: break
        F = features(Z2, dx, dales=True)
        H, D = F['H'], F['D']
        print('S10z iter %d: %.4g target %s' % (k, F['S10z'], S10zT))
        oh = np.argsort(-H['ph'])[:5]; od = np.argsort(-D['ph'])[:5]
        P = H['ph'][oh]; V = D['ph'][od]
        newP = P.copy(); newV = V.copy()
        newP[0] = SpT; newV[0] = SvT
        if S10zT and len(P) > 1 and len(V) > 1:
            dP = SpT - P[1:]; dV = SvT - V[1:]
            cur = dP.sum() + dV.sum(); Dtot = 5 * (SpT + SvT - S10zT)
            f = max(Dtot / cur, 0.0) if cur > 1e-12 else 1.0
            newP[1:] = SpT - f * dP; newV[1:] = SvT - f * dV
        if np.max(np.abs(newP - P)) < 1e-4 and np.max(np.abs(newV - V)) < 1e-4: break
        Z2 = add_bumps(Z2, H['pi'][oh], H['pj'][oh], newP - P, sig)
        Z2 = add_bumps(Z2, D['pi'][od], D['pj'][od], -(newV - V), sig)
    save(os.path.join(outdir, 'stage2.csv'), Z2)
    print('t=%.1f stage2 saved' % el())

    if el() < 570:
        sal, D, angD, capped = acf_measure(Z2)
        sdq_v, sdr_v = grad_stats(Z2, dx)
        print('Sal %.4g Str %.4g Std %.1f Sdq %.4g Sdr %.4g' % (sal * dx, sal / D, angD, sdq_v, sdr_v))
    print('total time %.1f' % el())

if __name__ == '__main__':
    main()
```

FINAL