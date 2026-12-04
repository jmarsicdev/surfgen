The test run matched every stage 2 parameter to within about 3%. The stage 1 height distribution was already matched in the previous runs.

| Parameter | Target | Got |
|---|---|---|
| Sal | 32.13 µm | 32.04 µm |
| Str | 0.02220 | 0.02206 |
| Std | 93° | 93° |
| Sdq | 0.02298 | 0.02291 |
| Sdr | 0.0264 % | 0.0262 % |
| Spd | 235.8 1/mm² | 235.7 1/mm² |
| Spc | 8.588 1/mm | 8.552 1/mm |
| S10z | 2.220 µm | 2.205 µm |
| Sda | 3737 µm² | 3651 µm² |
| Sha | 4241 µm² | 4243 µm² |
| Sdv | 66.92 µm³ | 67.73 µm³ |
| Shv | 64.86 µm³ | 63.78 µm³ |

These "got" values come from my own measurement code. Where the ISO definitions leave room, I guessed:
- The autocorrelation is computed circularly.
- Gradients use central differences.
- Std is the direction of the long autocorrelation axis.
- Watershed regions are found by steepest ascent.
- Hill and dale volumes are measured above (or below) the highest saddle.

If the evaluator implements these differently, its numbers will differ.

**Changes in this final version:**
- The fitting stops at 400 s instead of 450 s, leaving margin for larger grids.
- It also stops early once the fit error is below 2e-4. In the test the best fit was found at about 78 s and the later restarts did not improve it.

**How stage 1 and stage 2 relate:** stage 2 reuses the random noise behind stage 1's texture and adds a directional groove component. The two height maps correlate at about 0.40. Both have exactly the same height distribution, so all the stage 1 parameters still hold in stage 2.

```python
import numpy as np, json, sys, os, time
from scipy import fft as sfft, special, ndimage
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

T0 = time.time()
def el(): return time.time() - T0

def hstats(h_asc):
    N = h_asc.size
    h = h_asc - h_asc.mean()
    Sq = np.sqrt(np.mean(h * h))
    res = {'Sa': np.mean(np.abs(h)), 'Sq': Sq, 'Ssk': np.mean(h ** 3) / Sq ** 3,
           'Sku': np.mean(h ** 4) / Sq ** 4, 'Sp': h[-1], 'Sv': -h[0]}
    res['Sz'] = res['Sp'] + res['Sv']
    d = h[::-1]
    def q(p):
        x = np.clip(np.asarray(p) * N - 0.5, 0, N - 1)
        i0 = np.minimum(np.floor(x).astype(np.int64), N - 2)
        f = x - i0
        return d[i0] * (1 - f) + d[i0 + 1] * f
    g = np.arange(1001) / 1000.0
    hg = q(g)
    diffs = hg[:601] - hg[400:]
    i = int(np.argmin(diffs))
    slope = diffs[i] / 0.4
    hu = hg[i] + slope * g[i]; hl = hu - slope
    Smr1 = np.mean(h > hu); Smr2 = np.mean(h > hl)
    A1 = np.sum(np.maximum(h - hu, 0)) / N; A2 = np.sum(np.maximum(hl - h, 0)) / N
    res['Sk'] = slope; res['Smr1'] = 100 * Smr1; res['Smr2'] = 100 * Smr2
    res['Spk'] = 2 * A1 / Smr1 if Smr1 > 0 else 0.0
    res['Svk'] = 2 * A2 / (1 - Smr2) if Smr2 < 1 else 0.0
    h10 = hg[100]; h80 = hg[800]
    Vmp = np.sum(np.maximum(h - h10, 0)) / N; Vm80 = np.sum(np.maximum(h - h80, 0)) / N
    Vv10 = np.sum(np.maximum(h10 - h, 0)) / N; Vv80 = np.sum(np.maximum(h80 - h, 0)) / N
    res.update(Vmp=Vmp, Vmc=Vm80 - Vmp, Vvc=Vv10 - Vv80, Vvv=Vv80)
    return res

LOGK = ['Sa', 'Sq', 'Sku', 'Sp', 'Sv', 'Sk', 'Spk', 'Svk', 'Smr1', 'Vmp', 'Vmc', 'Vvc', 'Vvv']

def fit_dist(t, N):
    u_ext = special.ndtri(1 - 0.5 / N)
    inner = [-4.0, -3.3, -2.7, -2.2, -1.7, -1.3, -0.9, -0.5, -0.15, 0.15, 0.5, 0.9, 1.3, 1.7, 2.2, 2.7, 3.3, 4.0]
    inner = [u for u in inner if abs(u) < u_ext - 0.25]
    uk = np.array([-u_ext] + inner + [u_ext]); du = np.diff(uk)
    M = min(N, 1 << 17)
    us = special.ndtri((np.arange(M) + 0.5) / M)
    Sq0 = t.get('Sq', t.get('Sa', 1.0) * 1.25)
    def build(x, u):
        v = np.concatenate([[0.0], np.cumsum(np.exp(np.clip(x, -60, 60)) * du)])
        return PchipInterpolator(uk, v)(u), v
    def resid(x):
        hs, v = build(x, us)
        st = hstats(hs); m = hs.mean()
        st['Sp'] = v[-1] - m; st['Sv'] = m - v[0]
        r = []
        for k in LOGK:
            if k in t and t[k] > 0:
                r.append(np.log(max(st[k], 1e-15) / t[k]))
        if 'Ssk' in t:
            r.append((st['Ssk'] - t['Ssk']) / max(0.3, abs(t['Ssk'])))
        if 'Smr2' in t and t['Smr2'] < 100:
            r.append(np.log(max(100 - st['Smr2'], 1e-6) / (100 - t['Smr2'])))
        r += list(0.02 * np.diff(x))
        return np.array(r)
    best = None
    for x0 in [np.full(len(du), np.log(Sq0)),
               np.log(Sq0) + 0.5 * np.tanh(-(uk[:-1] + uk[1:]) / 4) * np.sign(-t.get('Ssk', 0) + 1e-9)]:
        try:
            sol = least_squares(resid, x0, method='trf', max_nfev=1500, xtol=1e-12, ftol=1e-12)
            c = float(sol.fun @ sol.fun)
            if best is None or c < best[0]:
                best = (c, sol.x)
        except Exception as e:
            print('fit err', e)
        if el() > 90: break
    u_full = special.ndtri((np.arange(N) + 0.5) / N)
    hs, _ = build(best[1], u_full)
    hs = np.sort(hs); hs -= hs.mean()
    return hs

def acf_measure(z, dx):
    R, C = z.shape
    F = sfft.rfft2(z - z.mean())
    ac = sfft.irfft2(np.abs(F) ** 2, s=(R, C))
    ac = np.fft.fftshift(ac / ac[0, 0])
    cy, cx = R // 2, C // 2
    ang = np.deg2rad(np.arange(0, 180, 0.5))
    ca, sa = np.cos(ang), np.sin(ang)
    rx = np.full(ang.size, np.inf); ry = np.full(ang.size, np.inf)
    m = ca > 1e-9; rx[m] = (C - 1 - cx) / ca[m]
    m = ca < -1e-9; rx[m] = cx / (-ca[m])
    m = sa > 1e-9; ry[m] = (R - 1 - cy) / sa[m]
    rlim = np.minimum(rx, ry)
    rs = np.arange(0, rlim.max() + 0.5, 0.5)
    Y = cy + sa[:, None] * rs[None, :]; X = cx + ca[:, None] * rs[None, :]
    V = ndimage.map_coordinates(ac, [Y.ravel(), X.ravel()], order=1, mode='nearest').reshape(Y.shape)
    valid = rs[None, :] <= rlim[:, None]
    below = (V < 0.2) & valid
    has = below.any(1); j = np.maximum(np.argmax(below, 1), 1)
    ii = np.arange(ang.size)
    v0 = V[ii, j - 1]; v1 = V[ii, j]
    frac = np.clip((v0 - 0.2) / np.maximum(v0 - v1, 1e-12), 0, 1)
    cross = np.where(has, rs[j - 1] + 0.5 * frac, rlim)
    Sal = cross.min() * dx; Lmax = cross.max() * dx
    return Sal, Lmax, Sal / Lmax, np.rad2deg(ang[np.argmax(cross)]), rlim.max() * dx

OFFS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if not (dr == 0 and dc == 0)]

def features(z, thresh, dx):
    R, C = z.shape; N = R * C
    zf = z.ravel()
    zp = np.pad(z, 1, constant_values=-np.inf)
    bv = z.copy(); bo = np.zeros((R, C), np.int64)
    for dr, dc in OFFS:
        nb = zp[1 + dr:1 + dr + R, 1 + dc:1 + dc + C]
        m = nb > bv
        bv = np.where(m, nb, bv); bo = np.where(m, dr * C + dc, bo)
    parent = np.arange(N, dtype=np.int64) + bo.ravel()
    while True:
        pp = parent[parent]
        if np.array_equal(pp, parent): break
        parent = pp
    roots = np.flatnonzero(parent == np.arange(N))
    nr = roots.size
    lm = np.zeros(N, np.int64); lm[roots] = np.arange(nr); lab = lm[parent]
    L = lab.reshape(R, C)
    A = []; B = []; H = []
    for (la, lb, za, zb) in [(L[:, :-1], L[:, 1:], z[:, :-1], z[:, 1:]),
                             (L[:-1, :], L[1:, :], z[:-1, :], z[1:, :]),
                             (L[:-1, :-1], L[1:, 1:], z[:-1, :-1], z[1:, 1:]),
                             (L[:-1, 1:], L[1:, :-1], z[:-1, 1:], z[1:, :-1])]:
        m = la != lb
        A.append(la[m]); B.append(lb[m]); H.append(np.minimum(za[m], zb[m]))
    a = np.concatenate(A); b = np.concatenate(B); h = np.concatenate(H)
    pk = zf[roots]
    if a.size == 0:
        ea = eb = np.zeros(0, np.int64); hm = np.zeros(0)
    else:
        lo = np.minimum(a, b); hi = np.maximum(a, b)
        key = lo * nr + hi
        o = np.argsort(key, kind='stable'); ks = key[o]; hs = h[o]
        st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        hm = np.maximum.reduceat(hs, st); uk = ks[st]; ea = uk // nr; eb = uk % nr
    order = np.argsort(-hm)
    tp = list(range(nr)); sp = list(range(nr)); tmax = pk.tolist()
    for a_, b_, s in zip(ea[order].tolist(), eb[order].tolist(), hm[order].tolist()):
        ra = a_
        while tp[ra] != ra:
            tp[ra] = tp[tp[ra]]; ra = tp[ra]
        rb = b_
        while tp[rb] != rb:
            tp[rb] = tp[tp[rb]]; rb = tp[rb]
        if ra == rb: continue
        if tmax[ra] < tmax[rb]: ra, rb = rb, ra
        if tmax[rb] - s < thresh:
            x = a_
            while sp[x] != x:
                sp[x] = sp[sp[x]]; x = sp[x]
            y = b_
            while sp[y] != y:
                sp[y] = sp[sp[y]]; y = sp[y]
            if x != y: sp[y] = x
        tp[rb] = ra
    spa = np.array(sp, np.int64)
    while True:
        s2 = spa[spa]
        if np.array_equal(s2, spa): break
        spa = s2
    useg, seg = np.unique(spa, return_inverse=True); ns = useg.size
    pixseg = seg[lab]
    area = np.bincount(pixseg, minlength=ns).astype(float)
    segpk = np.full(ns, -np.inf); np.maximum.at(segpk, seg, pk)
    o2 = np.argsort(pk); pkidx = np.zeros(ns, np.int64); pkidx[seg[o2]] = roots[o2]
    sad = np.full(ns, -np.inf)
    if hm.size:
        sa_ = seg[ea]; sb_ = seg[eb]; m = sa_ != sb_
        np.maximum.at(sad, sa_[m], hm[m]); np.maximum.at(sad, sb_[m], hm[m])
    sad[~np.isfinite(sad)] = zf.min()
    vol = np.bincount(pixseg, weights=np.maximum(zf - sad[pixseg], 0), minlength=ns) * dx * dx
    return ns, area * dx * dx, vol, segpk, pkidx

def measure(z, dx):
    R, C = z.shape
    out = {}
    Sal, Lmax, Str, Std, _ = acf_measure(z, dx)
    out.update(Sal=Sal, Lmax=Lmax, Str=Str, Std=Std)
    gy, gx = np.gradient(z, dx)
    g2 = gx * gx + gy * gy
    out['Sdq'] = np.sqrt(g2.mean()); out['Sdr'] = np.mean(np.sqrt(1 + g2) - 1) * 100
    thr = 0.05 * (z.max() - z.min())
    nh, ah, vh, pkh, pki = features(z, thr, dx)
    nd, ad, vd, pkd, _ = features(-z, thr, dx)
    amm = R * C * dx * dx * 1e-6
    out['Spd'] = nh / amm
    out['Sha'] = ah.mean(); out['Shv'] = vh.mean(); out['Sda'] = ad.mean(); out['Sdv'] = vd.mean()
    zp = np.pad(z, 1, mode='edge'); r = pki // C; c = pki % C
    zxx = zp[r + 1, c + 2] - 2 * zp[r + 1, c + 1] + zp[r + 1, c]
    zyy = zp[r + 2, c + 1] - 2 * zp[r + 1, c + 1] + zp[r, c + 1]
    out['Spc'] = np.mean(-0.5 * (zxx + zyy)) / dx ** 2 * 1000
    out['S10z'] = np.mean(np.sort(pkh)[-5:]) + np.mean(np.sort(pkd)[-5:])
    return out

def main():
    inp = json.load(open(sys.argv[1])); outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    R, C, dx = int(inp['rows']), int(inp['cols']), float(inp['dx_um'])
    p1 = {k: float(v) for k, v in inp.get('stage1_params', {}).items()}
    p2 = {k: float(v) for k, v in inp.get('stage2_params', {}).items()}
    N = R * C
    tsorted = fit_dist(p1, N)
    st = hstats(tsorted)
    print('dist fit %.1fs' % el())
    for k in p1: print('  %s target %.5g got %.5g' % (k, p1[k], st.get(k, np.nan)))
    rng = np.random.default_rng()
    W1 = sfft.rfft2(rng.standard_normal((R, C))); W2 = sfft.rfft2(rng.standard_normal((R, C)))
    KY = 2 * np.pi * np.fft.fftfreq(R)[:, None]; KX = 2 * np.pi * np.fft.rfftfreq(C)[None, :]
    def comp(W, La, Lb, beta, th):
        c, s = np.cos(th), np.sin(th)
        kv = KX * c + KY * s; ku = -KX * s + KY * c
        Am = (1.0 + (ku * La) ** 2 + (kv * Lb) ** 2) ** (-beta / 2)
        Am[0, 0] = 0
        f = sfft.irfft2(W * Am, s=(R, C))
        f -= f.mean(); f /= f.std() + 1e-30
        return f
    yy, xx = np.mgrid[0:R, 0:C].astype(float)
    xc = xx - xx.mean(); yc = yy - yy.mean(); sxx = (xc * xc).sum(); syy = (yc * yc).sum()
    def rankmap(F):
        z = np.empty(N); z[np.argsort(F.ravel())] = tsorted; return z.reshape(R, C)
    def level_map(F):
        z = rankmap(F)
        for _ in range(3):
            z = rankmap(z - (z * xc).sum() / sxx * xc - (z * yc).sum() / syy * yc)
        return z
    F1 = comp(W1, 5.0, 5.0, 1.5, 0.0)
    z1 = level_map(F1)
    np.savetxt(os.path.join(outdir, 'stage1.csv'), z1, delimiter=',', fmt='%.7g')
    print('stage1 written %.1fs' % el())
    if not p2:
        np.savetxt(os.path.join(outdir, 'stage2.csv'), z1, delimiter=',', fmt='%.7g'); return

    th = np.deg2rad(p2.get('Std', 0.0))
    _, _, _, _, rmaxum = acf_measure(z1, dx)
    t2 = dict(p2)
    if 'Sal' in p2 and 'Str' in p2 and p2['Str'] > 0:
        t2['Lmax'] = min(p2['Sal'] / p2['Str'], 0.97 * rmaxum)
    W = [('Sal', 2.0), ('Lmax', 2.0), ('Sdq', 2.0), ('Spd', 1.0), ('Spc', 1.0), ('Sha', 0.7),
         ('Sda', 0.7), ('Shv', 0.7), ('Sdv', 0.7), ('S10z', 0.7)]
    W = [(k, w) for k, w in W if k in t2 and t2[k] > 0]
    salpx = p2.get('Sal', 10 * dx) / dx
    lmaxpx = t2.get('Lmax', salpx * dx) / dx
    ahpx = (1e6 / p2['Spd']) / dx ** 2 if p2.get('Spd', 0) > 0 else salpx ** 2
    x0 = np.array([0.0, np.log(salpx / 1.6), np.log(max(lmaxpx / 1.6, salpx / 1.6)),
                   np.log(max(np.sqrt(ahpx) / 4, 0.5)), np.log(1.0), np.log(1.0), 0.0])
    Lmaxcap = np.log(4 * max(R, C))
    def unpack(x):
        fg = np.clip(1 / (1 + np.exp(-x[0])), 0.01, 0.99)
        Lg, Lgy, Lr = [np.exp(np.clip(v, np.log(0.3), Lmaxcap)) for v in x[1:4]]
        bg, br = [0.5 + np.exp(np.clip(v, -3, 2)) for v in x[4:6]]
        qa = 0.8 * np.tanh(x[6])
        return fg, Lg, Lgy, Lr, bg, br, qa
    def make_field(x):
        fg, Lg, Lgy, Lr, bg, br, qa = unpack(x)
        Rr = comp(W1, Lr, Lr, br, 0.0)
        return np.sqrt(fg) * comp(W2, Lg, Lgy, bg, th) + np.sqrt(1 - fg) * Rr + qa * (Rr * Rr - 1) / np.sqrt(2)
    hist = []
    def fun(x):
        t = time.time()
        m = measure(rankmap(make_field(x)), dx)
        r = np.array([w * np.log(max(m[k], 1e-12) / t2[k]) for k, w in W])
        c = float(r @ r); hist.append((c, x.copy(), m))
        if len(hist) % 10 == 1:
            print('eval %d %.1fs cost %.4f par %s' % (len(hist), time.time() - t, c,
                  ' '.join('%.3g' % v for v in unpack(x))), flush=True)
        return r, c
    deadline = 400
    def lm(x, deadline):
        r, c = fun(x); lam = 0.01; h = 0.12; n = len(x)
        while el() < deadline:
            J = np.zeros((len(r), n))
            for i in range(n):
                if el() > deadline: return
                xp = x.copy(); xp[i] += h; rp, _ = fun(xp); J[:, i] = (rp - r) / h
            A = J.T @ J; g = J.T @ r
            improved = False
            for _ in range(3):
                if el() > deadline: return
                step = np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-9 * np.eye(n), -g)
                nrm = np.linalg.norm(step)
                if nrm > 1.5: step *= 1.5 / nrm
                rn, cn = fun(x + step)
                if cn < c:
                    x, r, c = x + step, rn, cn; lam = max(lam / 3, 1e-4); improved = True; break
                lam *= 4
            if not improved:
                h *= 0.6
                if lam > 1e3 or h < 0.01: return
    lm(x0.copy(), deadline)
    rs = 0
    while el() < deadline - 20 and min(h[0] for h in hist) > 2e-4:
        rs += 1
        bx = min(hist, key=lambda t: t[0])[1]
        print('restart %d best %.4f at %.0fs' % (rs, min(h[0] for h in hist), el()))
        lm(bx + rng.normal(0, 0.25, bx.size), deadline)
    best = min(hist, key=lambda t: t[0])
    print('evals', len(hist), 'best cost', best[0])
    z2 = level_map(make_field(best[1]))
    m = measure(z2, dx)
    print('best params', ' '.join('%.4g' % v for v in unpack(best[1])))
    for k in list(p2) + ['Lmax']:
        print('  %s target %.5g got %.5g' % (k, t2.get(k, np.nan), m.get(k, np.nan)))
    print('corr stage1/stage2', np.corrcoef(z1.ravel(), z2.ravel())[0, 1])
    np.savetxt(os.path.join(outdir, 'stage2.csv'), z2, delimiter=',', fmt='%.7g')
    print('done %.1fs' % el())

if __name__ == '__main__':
    main()
```

FINAL