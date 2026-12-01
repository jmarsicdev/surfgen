import sys, os, json, time
import numpy as np
from scipy import ndimage, optimize, special

T0 = time.time()

def hparams(zs):
    z = zs - zs.mean()
    n = len(z)
    Sq = np.sqrt(np.mean(z * z)) + 1e-300
    P = {}
    P['Sq'] = Sq
    P['Sa'] = np.mean(np.abs(z))
    P['Ssk'] = np.mean(z ** 3) / Sq ** 3
    P['Sku'] = np.mean(z ** 4) / Sq ** 4
    P['Sp'] = z[-1]; P['Sv'] = -z[0]; P['Sz'] = z[-1] - z[0]
    zd = z[::-1]
    mr = np.linspace(0, 1, 1001)
    h = np.interp(mr * (n - 1), np.arange(n), zd)
    w = 400
    sl = (h[w:] - h[:-w]) / 0.4
    i = int(np.argmin(np.abs(sl)))
    b = sl[i]; a = h[i] - b * mr[i]
    up, lo = a, a + b
    P['Sk'] = up - lo
    s1 = np.mean(z > up); s2 = np.mean(z > lo)
    P['Smr1'] = 100 * s1; P['Smr2'] = 100 * s2
    P['Spk'] = 2 * np.mean(np.maximum(z - up, 0)) / max(s1, 1e-9)
    P['Svk'] = 2 * np.mean(np.maximum(lo - z, 0)) / max(1 - s2, 1e-9)
    h10 = np.interp(0.1 * (n - 1), np.arange(n), zd)
    h80 = np.interp(0.8 * (n - 1), np.arange(n), zd)
    Vmp = np.mean(np.maximum(z - h10, 0)); Vm80 = np.mean(np.maximum(z - h80, 0))
    Vv10 = np.mean(np.maximum(h10 - z, 0)); Vvv = np.mean(np.maximum(h80 - z, 0))
    P['Vmp'] = Vmp; P['Vmc'] = Vm80 - Vmp; P['Vvc'] = Vv10 - Vvv; P['Vvv'] = Vvv
    return P

HK = ['Sa', 'Sq', 'Ssk', 'Sku', 'Sp', 'Sv', 'Sz', 'Sk', 'Spk', 'Svk', 'Smr1', 'Smr2',
      'Vmp', 'Vmc', 'Vvc', 'Vvv']

def fit_quantile(N, tp):
    M = min(N, 100001)
    idx = np.unique(np.round(np.linspace(0, N - 1, M)).astype(np.int64))
    s_sub = special.ndtri((idx + 0.5) / N)
    smin, smax = special.ndtri(0.5 / N), special.ndtri((N - 0.5) / N)
    K = 26
    sk = np.linspace(smin, smax, K)
    keys = [k for k in HK if k in tp and np.isfinite(tp[k])]
    wts = {k: 1.0 for k in keys}
    if 'Sz' in wts: wts['Sz'] = 0.5
    def den(k):
        t = tp[k]
        if k == 'Ssk': return max(abs(t), 0.2)
        return max(abs(t), 1e-12)
    def build(x, s):
        zk = x[0] + np.concatenate([[0], np.cumsum(np.exp(x[1:]))])
        return np.interp(s, sk, zk)
    def resid(x):
        z = build(x, s_sub)
        P = hparams(z)
        r = [wts[k] * (P[k] - tp[k]) / den(k) for k in keys]
        reg = 0.03 * np.diff(x[1:], 2)
        return np.concatenate([np.array(r), reg])
    Sq = tp.get('Sq', tp.get('Sa', 1.0) * 1.25)
    inits = []
    ds = np.diff(sk)
    inits.append(np.concatenate([[Sq * smin], np.log(Sq * ds)]))
    sp = tp.get('Sp', Sq * 3.5); sv = tp.get('Sv', Sq * 3.5)
    zk = np.where(sk < 0, sk * sv / abs(smin), sk * sp / smax)
    zk = 0.5 * zk + 0.5 * Sq * sk
    inits.append(np.concatenate([[zk[0]], np.log(np.maximum(np.diff(zk), 1e-9 * Sq))]))
    best = None
    for x0 in inits:
        try:
            res = optimize.least_squares(resid, x0, method='trf', max_nfev=120, x_scale='jac')
            if best is None or res.cost < best.cost: best = res
        except Exception as e:
            print('fit err', e)
    res = optimize.least_squares(resid, best.x, method='trf', max_nfev=200, x_scale='jac')
    if res.cost > best.cost: res = best
    s_full = special.ndtri((np.arange(N) + 0.5) / N)
    q = build(res.x, s_full)
    q = q - q.mean()
    return q

def plane_detrend(G):
    R, C = G.shape
    y = np.arange(R) - (R - 1) / 2.0; x = np.arange(C) - (C - 1) / 2.0
    a = G.mean()
    bx = (G.mean(axis=0) * x).sum() / (x ** 2).sum()
    by = (G.mean(axis=1) * y).sum() / (y ** 2).sum()
    return G - a - bx * x[None, :] - by * y[:, None]

def rankmap(G, q):
    idx = np.argsort(G.ravel(), kind='quicksort')
    Z = np.empty(G.size); Z[idx] = q
    return Z.reshape(G.shape)

def acf_params(Z, dx):
    R, C = Z.shape
    Zc = Z - Z.mean()
    F = np.fft.rfft2(Zc)
    ac = np.fft.irfft2(np.abs(F) ** 2, s=Z.shape)
    ac /= ac[0, 0]
    ac = np.fft.fftshift(ac)
    cy, cx = R // 2, C // 2
    rmax = min(R, C) // 2 - 2
    angs = np.deg2rad(np.arange(0, 180, 0.5))
    rs = np.arange(0, rmax, 0.25)
    X = cx + rs[None, :] * np.cos(angs)[:, None]
    Y = cy + rs[None, :] * np.sin(angs)[:, None]
    v = ndimage.map_coordinates(ac, [Y.ravel(), X.ravel()], order=1).reshape(X.shape)
    below = v <= 0.2
    has = below.any(axis=1)
    i = np.argmax(below, axis=1)
    i = np.maximum(i, 1)
    ar = np.arange(len(angs))
    a0 = v[ar, i - 1]; a1 = v[ar, i]
    rc = rs[i - 1] + np.clip((a0 - 0.2) / np.maximum(a0 - a1, 1e-12), 0, 1) * 0.25
    vend = np.clip(v[:, -1], 0.2 + 1e-6, 0.999999)
    rext = rs[-1] * np.log(0.2) / np.log(vend)
    rc = np.where(has, rc, rext)
    Sal = rc.min() * dx; Lg = rc.max() * dx
    Std = np.rad2deg(angs[np.argmax(rc)])
    return Sal, Lg, Sal / Lg, Std, rmax * dx

def grad_params(Z, dx):
    zx = np.diff(Z, axis=1)[:-1, :] / dx
    zy = np.diff(Z, axis=0)[:, :-1] / dx
    g2 = zx ** 2 + zy ** 2
    return np.sqrt(g2.mean()), 100 * np.mean(np.sqrt(1 + g2) - 1)

def peak_analysis(Z, h):
    zf = Z.ravel()
    order = np.argsort(-zf)
    zs = zf[order]
    zmax, zmin = zs[0], zs[-1]
    step = h / 6.0
    struct = np.ones((3, 3), bool)
    prev = np.empty(0, np.int64)
    sig = []
    t = zmax - step
    while t > zmin:
        n = np.searchsorted(-zs, -t, side='right')
        L, nl = ndimage.label(Z >= t, structure=struct)
        labs = L.ravel()[order[:n]]
        first = np.zeros(nl + 1, np.int64)
        first[labs[::-1]] = np.arange(n - 1, -1, -1)
        cur = np.sort(order[first[1:]])
        died = np.setdiff1d(prev, cur, assume_unique=True)
        if died.size:
            dd = died[zf[died] - (t + step / 2) >= h]
            sig.extend(dd.tolist())
        prev = cur
        t -= step
    sig.extend(prev[zf[prev] - zmin >= h].tolist())
    return np.array(sig, np.int64)

def spd_measure(Z, dx):
    Sz = Z.max() - Z.min()
    pk = peak_analysis(Z, 0.05 * Sz)
    area = Z.size * dx * dx * 1e-6
    return max(len(pk), 1) / area, pk

def spc_of(Z, pk, dx):
    if len(pk) == 0: return 1e-6
    Zp = np.pad(Z, 1, mode='edge')
    R, C = Z.shape
    i = pk // C + 1; j = pk % C + 1
    zxx = (Zp[i, j + 1] - 2 * Zp[i, j] + Zp[i, j - 1]) / dx ** 2
    zyy = (Zp[i + 1, j] - 2 * Zp[i, j] + Zp[i - 1, j]) / dx ** 2
    return max(-0.5 * np.mean(zxx + zyy) * 1000, 1e-6)

def main():
    inp = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    R, C = int(inp['rows']), int(inp['cols']); dx = float(inp['dx_um'])
    p1 = inp.get('stage1_params', {}); p2 = inp.get('stage2_params', {})
    N = R * C
    rng = np.random.default_rng()

    q = fit_quantile(N, p1)
    P = hparams(q)
    print('height fit (%.1fs):' % (time.time() - T0))
    for k in HK:
        if k in p1: print('  %-5s target %10.5g  got %10.5g' % (k, p1[k], P[k]))

    W = rng.standard_normal((R, C))
    FW = np.fft.rfft2(W)
    KX, KY = np.meshgrid(np.fft.rfftfreq(C, dx), np.fft.fftfreq(R, dx))
    K2 = KX ** 2 + KY ** 2
    hw = np.full(KX.shape, 2.0); hw[:, 0] = 1.0
    if C % 2 == 0: hw[:, -1] = 1.0

    def amp_aniso(Lu, Lv, H, th):
        c, s = np.cos(th), np.sin(th)
        ku = KX * c + KY * s; kv = -KX * s + KY * c
        S = (1 + 4 * np.pi ** 2 * (ku ** 2 * Lu ** 2 + kv ** 2 * Lv ** 2)) ** (-(H + 1))
        S[0, 0] = 0
        return np.sqrt(S / (S * hw).sum())

    def amp_iso(L, H):
        S = (1 + 4 * np.pi ** 2 * K2 * L ** 2) ** (-(H + 1))
        S[0, 0] = 0
        return np.sqrt(S / (S * hw).sum())

    def synth(A):
        return plane_detrend(np.fft.irfft2(FW * A, s=(R, C)))

    # Stage 1: isotropic random field carrying the fitted height distribution
    Z1 = rankmap(synth(amp_iso(10 * dx, 0.8)), q)
    np.savetxt(os.path.join(out, 'stage1.csv'), Z1, delimiter=',', fmt='%.6g')
    print('stage1 written (%.1fs)' % (time.time() - T0))

    th = np.deg2rad(p2.get('Std', 0.0))
    rmax_um = (min(R, C) // 2 - 2) * dx
    Sal_t = p2.get('Sal', 10 * dx)
    Str_t = p2.get('Str', 1.0)
    Lg_t = max(Sal_t / max(Str_t, 1e-6), Sal_t)
    if 'Sdq' in p2: Sdq_t = p2['Sdq']
    elif 'Sdr' in p2: Sdq_t = np.sqrt(2 * p2['Sdr'] / 100)
    else: Sdq_t = None
    Spd_t = p2.get('Spd', None)
    Spc_t = p2.get('Spc', None)
    if Spc_t is not None and Spc_t <= 0: Spc_t = None
    yt = np.array([np.log(Sal_t), np.log(Lg_t),
                   np.log(Sdq_t) if Sdq_t else 0.0, np.log(Spd_t) if Spd_t else 0.0,
                   np.log(Spc_t) if Spc_t else 0.0])
    wts = np.array([1.0, 0.8 if 'Str' in p2 else 0.0, 1.0 if Sdq_t else 0.0,
                    0.8 if Spd_t else 0.0, 0.4 if Spc_t else 0.0])
    NY = 5

    # x = [log Lv, log Lu, logit f, log Li, H]
    lo = np.array([np.log(0.2 * dx), np.log(0.2 * dx), -5.0, np.log(0.2 * dx), 0.2])
    hi = np.array([np.log(2 * rmax_um), np.log(3 * rmax_um), 1.5, np.log(rmax_um), 8.0])
    NX = 5
    need_pk = bool(Spd_t or Spc_t)

    def ev(x):
        Lv, Lu, f, Li, H = np.exp(x[0]), np.exp(x[1]), 1 / (1 + np.exp(-x[2])), np.exp(x[3]), x[4]
        A = np.sqrt(1 - f) * amp_aniso(Lu, Lv, H, th) + np.sqrt(f) * amp_iso(Li, H)
        Z = rankmap(synth(A), q)
        Sal, Lg, Str, Std, _ = acf_params(Z, dx)
        Sdq, Sdr = grad_params(Z, dx)
        if need_pk:
            Spd, pk = spd_measure(Z, dx)
            Spc = spc_of(Z, pk, dx)
        else:
            Spd, Spc = 1.0, 1.0
        y = np.array([np.log(Sal), np.log(Lg), np.log(Sdq), np.log(Spd), np.log(Spc)])
        print('  Lv=%.3g Lu=%.3g f=%.3f Li=%.3g H=%.2f | Sal=%.4g Str=%.4g Sdq=%.4g Spd=%.4g Spc=%.3g (%.0fs)' %
              (Lv, Lu, f, Li, H, Sal, Str, Sdq, Spd, Spc, time.time() - T0))
        return Z, y

    Ahill = 1e6 / Spd_t if Spd_t else (3 * Sal_t) ** 2
    x = np.array([np.log(Sal_t / 1.6), np.log(Lg_t / 1.3), np.log(0.4 / 0.6),
                  np.log(max(np.sqrt(Ahill) / 4.5, 1.5 * dx)), 1.5])
    x = np.clip(x, lo, hi)
    Z, y = ev(x)
    r = (y - yt) * wts
    best = [np.linalg.norm(r), x.copy(), Z]

    def fdjac(x, y):
        J = np.zeros((NY, NX))
        for k in range(NX):
            h = 0.15 if k != 4 else 0.25
            xk = x.copy(); xk[k] += h
            if xk[k] > hi[k]: xk[k] = x[k] - h
            Zk, yk = ev(xk)
            J[:, k] = (yk - y) / (xk[k] - x[k])
            rk = np.linalg.norm((yk - yt) * wts)
            if rk < best[0]: best[:] = [rk, xk.copy(), Zk]
        return J

    TL = 420
    J = fdjac(x, y)
    last_fd_x = x.copy()
    fd_rep = 0
    trust = 0.8; stall = 0
    while time.time() - T0 < TL and np.max(np.abs(r)) > 0.004:
        A = J * wts[:, None]
        lam = 1e-3 * np.trace(A.T @ A) / NX + 1e-9
        d = -np.linalg.solve(A.T @ A + lam * np.eye(NX), A.T @ r)
        nd = np.linalg.norm(d)
        if nd > trust: d *= trust / nd
        xn = np.clip(x + d, lo, hi)
        dxv = xn - x
        need_fd = np.linalg.norm(dxv) < 1e-4 or trust < 0.01 or stall >= 4
        if need_fd:
            if time.time() - T0 > TL - 30: break
            if np.allclose(x, last_fd_x):
                fd_rep += 1
                if fd_rep >= 3: break
                # random local search to escape the stall
                improved = False
                for _ in range(5):
                    if time.time() - T0 > TL - 20: break
                    xt = np.clip(x + rng.normal(0, 0.08, NX), lo, hi)
                    Zt, ytr = ev(xt)
                    rt = (ytr - yt) * wts
                    if np.linalg.norm(rt) < np.linalg.norm(r):
                        x, y, r = xt, ytr, rt; improved = True
                        if np.linalg.norm(rt) < best[0]: best[:] = [np.linalg.norm(rt), xt.copy(), Zt]
                if not improved and fd_rep >= 2: break
            else:
                fd_rep = 0
            if time.time() - T0 > TL - 30: break
            J = fdjac(x, y); last_fd_x = x.copy(); trust = 0.3; stall = 0
            continue
        Zn, yn = ev(xn)
        J += np.outer((yn - y) - J @ dxv, dxv) / (dxv @ dxv)
        rn = (yn - yt) * wts
        if np.linalg.norm(rn) < np.linalg.norm(r):
            x, y, r = xn, yn, rn
            trust = min(trust * 1.5, 1.5); stall = 0
            if np.linalg.norm(rn) < best[0]: best[:] = [np.linalg.norm(rn), xn.copy(), Zn]
        else:
            trust *= 0.5; stall += 1
    Z2 = best[2]
    np.savetxt(os.path.join(out, 'stage2.csv'), Z2, delimiter=',', fmt='%.6g')

    Sal, Lg, Str, Std, _ = acf_params(Z2, dx)
    Sdq, Sdr = grad_params(Z2, dx)
    Spd, pk = spd_measure(Z2, dx)
    _, pits = spd_measure(-Z2, dx)
    zf = Z2.ravel()
    ph = np.sort(zf[pk])[::-1][:5]; pd = np.sort(-zf[pits])[::-1][:5]
    area = Z2.size * dx * dx
    got = dict(Sal=Sal, Str=Str, Std=Std, Sdq=Sdq, Sdr=Sdr, Spd=Spd, Spc=spc_of(Z2, pk, dx),
               S10z=ph.mean() + pd.mean(), Sha=area / max(len(pk), 1), Sda=area / max(len(pits), 1))
    print('stage2 (best x = %s):' % np.round(best[1], 3))
    for k, v in got.items():
        print('  %-5s target %10.5g  got %10.5g' % (k, p2.get(k, float('nan')), v))
    print('corr(stage1, stage2) = %.3f' % np.corrcoef(Z1.ravel(), Z2.ravel())[0, 1])
    print('total time %.1fs' % (time.time() - T0))

if __name__ == '__main__':
    main()
