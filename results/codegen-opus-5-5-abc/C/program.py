import sys, os, json, time
import numpy as np
from scipy import ndimage, optimize
from scipy.special import ndtri

T0 = time.time()

def sorted_params(hs, Sp=None, Sv=None):
    N = hs.size
    p = {}
    sq = np.sqrt(np.mean(hs**2))
    p['Sa'] = np.mean(np.abs(hs)); p['Sq'] = sq
    p['Ssk'] = np.mean(hs**3)/sq**3; p['Sku'] = np.mean(hs**4)/sq**4
    p['Sp'] = hs[0] if Sp is None else Sp
    p['Sv'] = -hs[-1] if Sv is None else Sv
    p['Sz'] = p['Sp'] + p['Sv']
    w = int(round(0.4*N))
    mr = (np.arange(N)+0.5)/N*100
    sl = (hs[w:]-hs[:-w])/(mr[w:]-mr[:-w])
    j = int(np.argmax(sl)); s = sl[j]
    A = hs[j]-s*mr[j]; B = A+100*s
    smr1 = np.mean(hs > A)*100; smr2 = np.mean(hs > B)*100
    p['Sk'] = A-B; p['Smr1'] = smr1; p['Smr2'] = smr2
    A1 = np.sum(np.maximum(hs-A, 0))/N*100
    A2 = np.sum(np.maximum(B-hs, 0))/N*100
    p['Spk'] = 2*A1/max(smr1, 1e-9); p['Svk'] = 2*A2/max(100-smr2, 1e-9)
    i10 = int(round(0.1*N)); i80 = int(round(0.8*N))
    h10 = hs[i10]; h80 = hs[i80]
    vm10 = np.sum(hs[:i10]-h10)/N; vm80 = np.sum(hs[:i80]-h80)/N
    vv10 = np.sum(h10-hs[i10:])/N; vv80 = np.sum(h80-hs[i80:])/N
    p['Vmp'] = vm10; p['Vmc'] = vm80-vm10; p['Vvc'] = vv10-vv80; p['Vvv'] = vv80
    return p

def main():
    inp = json.load(open(sys.argv[1])); outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    R = int(inp['rows']); C = int(inp['cols']); dx = float(inp['dx_um'])
    P1 = inp['stage1_params']; P2 = inp.get('stage2_params', {})
    N = R*C
    rng = np.random.default_rng()

    # ---------------- quantile function fit ----------------
    zmax = ndtri(1-0.5/N)
    K = 48
    zk = np.linspace(-zmax, zmax, K)
    M = 20000
    zm = ndtri((np.arange(M)+0.5)/M)
    def hk_of(th):
        return np.concatenate([[th[0]], th[0]+np.cumsum(np.exp(th[1:]))])
    def model_params(th):
        hk = hk_of(th)
        v = np.interp(zm, zk, hk); mu = v.mean()
        return sorted_params((v-mu)[::-1], Sp=hk[-1]-mu, Sv=mu-hk[0])
    keys1 = [k for k in P1 if k in ('Sa','Sq','Ssk','Sku','Sp','Sv','Sz','Sk','Spk','Svk',
                                     'Smr1','Smr2','Vmp','Vmc','Vvc','Vvv')]
    def scale(k, t):
        if k == 'Ssk': return max(abs(t), 0.2)
        return max(abs(t), 1e-12)
    def obj(th):
        p = model_params(th)
        e = 0.0
        for k in keys1:
            t = P1[k]; e += ((p[k]-t)/scale(k, t))**2
        d2 = np.diff(th[1:], 2)
        return e + 1e-5*np.sum(d2**2)
    Sq_t = P1.get('Sq', 1.0)
    Sp_t = P1.get('Sp', 3*Sq_t); Sv_t = P1.get('Sv', 3*Sq_t)
    def th_from_hk(hk):
        hk = np.maximum.accumulate(hk)
        d = np.maximum(np.diff(hk), 1e-6*Sq_t)
        return np.concatenate([[hk[0]], np.log(d)])
    inits = []
    try:
        Sk = P1['Sk']; Smr1 = P1['Smr1']; Smr2 = P1['Smr2']; Spk = P1['Spk']; Svk = P1['Svk']
        A = Sk/2; B = -Sk/2
        mrp = np.array([0.5/N*100, Smr1/4, Smr1, 50, Smr2, (Smr2+300)/4, 100-0.5/N*100])
        hp = np.array([max(Sp_t, A+Spk), A+0.4*Spk, A, 0.0, B, B-0.4*Svk, min(-Sv_t, B-Svk)])
        zz = ndtri(1-mrp/100)
        o = np.argsort(zz)
        hk = np.interp(zk, zz[o], hp[o])
        inits.append(th_from_hk(hk))
    except Exception:
        pass
    hk0 = np.where(zk < 0, zk*Sv_t/zmax, zk*Sp_t/zmax)
    inits.append(th_from_hk(0.5*hk0 + 0.5*Sq_t*zk))
    best = None
    for st in inits:
        try:
            r = optimize.minimize(obj, st, method='L-BFGS-B', options={'maxiter': 3000, 'maxfun': 100000})
        except Exception:
            continue
        if best is None or r.fun < best.fun: best = r
    x = best.x; fx = best.fun
    while time.time()-T0 < 50 and fx > 1e-5:
        r = optimize.minimize(obj, x, method='Powell', options={'maxfev': 5000, 'xtol': 1e-4, 'ftol': 1e-7})
        if r.fun < fx - 1e-7: x, fx = r.x, r.fun
        r = optimize.minimize(obj, x + rng.normal(0, 0.03, x.size), method='L-BFGS-B',
                              options={'maxiter': 2000, 'maxfun': 50000})
        if r.fun < fx: x, fx = r.x, r.fun
    th = x
    hk = hk_of(th)
    vals = np.interp(ndtri((np.arange(N)+0.5)/N), zk, hk)
    vals -= vals.mean()
    pf = sorted_params(vals[::-1].copy())
    print("quantile fit obj %.4g  t=%.1f" % (fx, time.time()-T0))
    for k in keys1: print("  %s target %.5g got %.5g" % (k, P1[k], pf[k]))

    # ---------------- field machinery ----------------
    KX = 2*np.pi*np.fft.fftfreq(C, dx)[None, :]
    KY = 2*np.pi*np.fft.fftfreq(R, dx)[:, None]
    K2 = KX**2+KY**2
    noiseF = np.fft.fft2(rng.standard_normal((R, C)))
    yy = (np.arange(R)-(R-1)/2)[:, None]*np.ones((1, C))
    xx = np.ones((R, 1))*(np.arange(C)-(C-1)/2)[None, :]
    sxx = np.sum(xx**2); syy = np.sum(yy**2)
    def plane(z):
        return xx*np.sum(z*xx)/sxx + yy*np.sum(z*yy)/syy + z.mean()
    def rank_map(f):
        out = np.empty(N); out[np.argsort(f, axis=None)] = vals
        return out.reshape(R, C)
    def to_surface(f):
        s = rank_map(f - plane(f))
        for _ in range(2):
            s = rank_map(s - plane(s) + s.mean())
        return s
    def gen_field(k0, a, thd, H, w, r1, H2):
        t = np.radians(thd)
        ku = KX*np.cos(t)+KY*np.sin(t); kv = -KX*np.sin(t)+KY*np.cos(t)
        kp2 = (kv/k0)**2+(ku/(k0*a))**2
        pa = np.exp(-(1+H)*np.log1p(kp2)); pa[0, 0] = 0
        psd = w*pa/pa.sum()
        if w < 1:
            k1 = k0*r1
            pi = np.exp(-(1+H2)*np.log1p(K2/k1**2)); pi[0, 0] = 0
            psd = psd + (1-w)*pi/pi.sum()
        return np.real(np.fft.ifft2(noiseF*np.sqrt(psd)))

    rmax_px = 0.75*min(R, C)
    angs = np.arange(0, 180, 0.5)
    rr = np.arange(0, rmax_px, 0.5)
    rows_c = R + rr[None, :]*np.sin(np.radians(angs))[:, None]
    cols_c = C + rr[None, :]*np.cos(np.radians(angs))[:, None]
    lr = np.arange(2*R); lr = np.where(lr < R, lr, lr-2*R)
    lc = np.arange(2*C); lc = np.where(lc < C, lc, lc-2*C)
    cnt = np.maximum((R-np.abs(lr))[:, None]*(C-np.abs(lc))[None, :], 1).astype(float)
    angK = np.degrees(np.arctan2(KY*np.ones_like(KX), KX*np.ones_like(KY))) % 180
    maskK = ~((KX == 0) & (KY == 0))
    abin = np.round(angK[maskK]).astype(int) % 180

    def measure(s):
        z = s-s.mean()
        F = np.fft.rfft2(z, s=(2*R, 2*C))
        A = np.fft.irfft2(np.abs(F)**2, s=(2*R, 2*C))/cnt
        A /= A[0, 0]
        A = np.fft.fftshift(A)
        v = ndimage.map_coordinates(A, [rows_c.ravel(), cols_c.ravel()], order=1).reshape(rows_c.shape)
        below = v < 0.2
        has = below.any(axis=1)
        fi = np.argmax(below, axis=1)
        L = np.full(len(angs), rmax_px)
        for i in np.where(has)[0]:
            j = fi[i]
            if j == 0: L[i] = 0; continue
            v0, v1 = v[i, j-1], v[i, j]
            L[i] = rr[j-1] + (v0-0.2)/(v0-v1+1e-15)*(rr[j]-rr[j-1])
        L *= dx
        m = {}
        m['Sal'] = max(L.min(), 1e-9); m['Long'] = L.max(); m['Str'] = m['Sal']/max(L.max(), 1e-9)
        P = np.abs(np.fft.fft2(z))**2
        hist = np.bincount(abin, weights=P[maskK], minlength=180)
        m['Std'] = (np.argmax(hist)+90) % 180
        gy, gx = np.gradient(s, dx)
        g2 = gx**2+gy**2
        m['Sdq'] = np.sqrt(g2.mean()); m['Sdr'] = np.mean(np.sqrt(1+g2)-1)*100
        return m

    def peaks(z, h):
        dt = h/5
        st = np.ones((3, 3))
        zmin, zmx = z.min(), z.max()
        levels = np.arange(zmin, zmx-h+dt, dt)
        pos = []; hts = []
        for t in levels:
            lab, n = ndimage.label(z > t, st)
            if n == 0: continue
            idx = np.arange(1, n+1)
            mx = np.asarray(ndimage.maximum(z, lab, idx))
            sel = np.where((mx-t >= h) & (mx-t < h+dt))[0]
            if len(sel):
                ps = ndimage.maximum_position(z, lab, sel+1)
                pos += list(ps); hts += list(mx[sel])
        return pos, np.array(hts)

    def peak_stats(s, full=False):
        Sz = P1.get('Sz', s.max()-s.min())
        h = 0.05*Sz
        z = s
        if not full and N > 1100000:
            fr = np.sqrt(1.0e6/N)
            rh = max(int(R*fr), 16); ch = max(int(C*fr), 16)
            r0 = (R-rh)//2; c0 = (C-ch)//2
            z = s[r0:r0+rh, c0:c0+ch]
        area = z.shape[0]*z.shape[1]*dx*dx
        pos, hts = peaks(z, h)
        res = {'Spd': len(pos)/area*1e6}
        if len(pos):
            curv = []
            for (i, j) in pos:
                if 0 < i < z.shape[0]-1 and 0 < j < z.shape[1]-1:
                    zxx = (z[i, j+1]-2*z[i, j]+z[i, j-1])/dx**2
                    zyy = (z[i+1, j]-2*z[i, j]+z[i-1, j])/dx**2
                    curv.append(-0.5*(zxx+zyy))
            res['Spc'] = np.mean(curv)*1000 if curv else 0
            res['Sha'] = area/len(pos)
        if full:
            posv, htv = peaks(-z, h)
            res['Sda'] = area/max(len(posv), 1)
            mean = z.mean()
            top = np.sort(hts)[::-1][:5]-mean if len(hts) else np.array([0])
            bot = np.sort(htv)[::-1][:5]+mean if len(htv) else np.array([0])
            res['S10z'] = top.mean()+bot.mean()
        return res

    # ---------------- stage 1 ----------------
    f1 = gen_field(1/(8*dx), 1.0, 0.0, 1.0, 1.0, 1.0, 1.0)
    s1 = to_surface(f1)
    np.savetxt(os.path.join(outdir, 'stage1.csv'), s1, delimiter=',', fmt='%.7g')
    print("stage1 written t=%.1f" % (time.time()-T0))

    # ---------------- stage 2 ----------------
    Sal_t = P2.get('Sal', 20*dx); Str_t = P2.get('Str', 1.0); Std_t = P2.get('Std', 0.0)
    Sdq_t = P2.get('Sdq', None); Spd_t = P2.get('Spd', None); Spc_t = P2.get('Spc', None)
    Lcap = 0.95*rmax_px*dx
    long_t = min(Sal_t/max(Str_t, 1e-6), Lcap)
    state = [3.0/Sal_t, float(np.clip(Sal_t/long_t, 1e-3, 1.0)), Std_t]
    def angdiff(a, b): return ((a-b+90) % 180)-90

    def fit_spatial(H, w, r1, H2, st, iters):
        k0, a, thd = st
        for it in range(iters+1):
            f = gen_field(k0, a, thd, H, w, r1, H2)
            s = to_surface(f)
            m = measure(s)
            if it == iters: break
            q = m['Sal']/Sal_t
            k0 *= q
            if m['Long'] >= 0.99*rmax_px*dx and long_t >= Lcap*0.99:
                a *= 0.7/q
            else:
                a *= (m['Long']/long_t)/q
            a = float(np.clip(a, 1e-3, 1.0))
        return s, m, [k0, a, thd]

    rec = {'best': None}
    def evaluate(x, iters):
        H = float(np.clip(x[0], 0.0, 4.0))
        w = float(1/(1+np.exp(-x[1])))
        r1 = float(10**np.clip(x[2], -1.5, 1.5))
        H2 = float(np.clip(x[3], 0.0, 4.0))
        s, m, st = fit_spatial(H, w, r1, H2, list(state), iters)
        e = 3*np.log(m['Sal']/Sal_t)**2
        if Str_t > 0: e += np.log(m['Str']/Str_t)**2
        if Sdq_t: e += 2*np.log(m['Sdq']/Sdq_t)**2
        if Str_t < 0.5 and 'Std' in P2:
            e += 0.3*(angdiff(m['Std'], Std_t)/30.0)**2
        ps = {}
        if Spd_t:
            ps = peak_stats(s)
            e += np.log(max(ps['Spd'], 1e-3)/Spd_t)**2
            if Spc_t and ps.get('Spc', 0) > 0:
                e += 0.3*np.log(ps['Spc']/Spc_t)**2
        print("  H=%.3f w=%.3f r=%.3f H2=%.3f Sal=%.2f Str=%.4f Std=%d Sdq=%.5f Spd=%.1f Spc=%.2f e=%.4f t=%.0f" %
              (H, w, r1, H2, m['Sal'], m['Str'], m['Std'], m['Sdq'], ps.get('Spd', -1), ps.get('Spc', -1), e, time.time()-T0))
        if rec['best'] is None or e < rec['best'][0]:
            rec['best'] = (e, s, m, st, np.array(x, float).copy())
            state[:] = st
        return e
    def outer(x):
        if rec['best'] is not None and time.time()-T0 > 490: raise StopIteration
        return evaluate(np.asarray(x, float), 4 if rec['best'] is None else 3)
    x0 = np.array([1.2, 0.2, 0.3, 1.2])
    simplex = [x0] + [x0 + d for d in ([0.5, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 0.4, 0], [0, 0, 0, 0.5])]
    try:
        optimize.minimize(outer, x0, method='Nelder-Mead',
                          options={'initial_simplex': simplex, 'maxfev': 150, 'xatol': 0.01, 'fatol': 5e-4})
    except StopIteration:
        pass
    if time.time()-T0 < 520:
        evaluate(rec['best'][4], 5)
    e, s2, m, st, xb = rec['best']
    np.savetxt(os.path.join(outdir, 'stage2.csv'), s2, delimiter=',', fmt='%.7g')
    print("stage2 best e=%.4f x=%s state=%s t=%.0f" % (e, xb, st, time.time()-T0))
    for k in ['Sal', 'Str', 'Std', 'Sdq', 'Sdr']:
        print("  %s target %s got %.5g" % (k, P2.get(k), m[k]))
    if time.time()-T0 < 540 and N <= 1100000:
        ps = peak_stats(s2, full=True)
        for k, v in ps.items():
            print("  %s target %s got %.5g" % (k, P2.get(k), v))
    print("corr stage1/stage2 %.3f  total t=%.1f" % (np.corrcoef(s1.ravel(), s2.ravel())[0, 1], time.time()-T0))

main()
