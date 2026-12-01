import sys, json, os, time
import numpy as np
from scipy.special import ndtri
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates

T0 = time.time()

def mr_params(hs):
    h = np.sort(hs)[::-1]
    M = len(h)
    out = {}
    out['Sa'] = np.mean(np.abs(h)); out['Sq'] = np.sqrt(np.mean(h**2))
    sq = out['Sq']
    out['Ssk'] = np.mean(h**3)/sq**3; out['Sku'] = np.mean(h**4)/sq**4
    w = int(round(0.4*M))
    d = h[:M-w] - h[w:]
    i = int(np.argmin(d))
    mri = (i+0.5)/M
    slope = (h[i+w]-h[i])/0.4
    h0 = h[i] + (0-mri)*slope
    h100 = h[i] + (1-mri)*slope
    out['Sk'] = h0-h100
    smr1 = np.mean(h > h0); smr2 = np.mean(h > h100)
    out['Smr1'] = 100*smr1; out['Smr2'] = 100*smr2
    out['Spk'] = 2*np.mean(np.maximum(h-h0, 0))/max(smr1, 1e-9)
    out['Svk'] = 2*np.mean(np.maximum(h100-h, 0))/max(1-smr2, 1e-9)
    h10 = h[int(0.1*M)]; h80 = h[int(0.8*M)]
    vm10 = np.mean(np.maximum(h-h10, 0)); vm80 = np.mean(np.maximum(h-h80, 0))
    vv10 = np.mean(np.maximum(h10-h, 0)); vv80 = np.mean(np.maximum(h80-h, 0))
    out['Vmp'] = vm10; out['Vmc'] = vm80-vm10; out['Vvv'] = vv80; out['Vvc'] = vv10-vv80
    return out

def build_distribution(p1, N):
    zmax = ndtri(1-0.5/N)
    zk = np.concatenate([[-zmax], np.linspace(-3.6, 3.6, 15), [zmax]])
    M = 20000
    zg = ndtri((np.arange(M)+0.5)/M)
    sq = p1.get('Sq', p1.get('Sa', 1.0)*1.25)
    tgt = p1
    def heights(x):
        v = x[0] + np.concatenate([[0], np.cumsum(np.exp(x[1:]))])
        f = PchipInterpolator(zk, v)
        hg = f(zg); m = hg.mean()
        return hg-m, f(zmax)-m, f(-zmax)-m
    def resid(x):
        hg, top, bot = heights(x)
        P = mr_params(hg)
        P['Sp'] = top; P['Sv'] = -bot
        r = []
        for k, t in tgt.items():
            if k not in P: continue
            m = P[k]
            if k == 'Ssk': r.append((m-t)/1.0)
            elif k == 'Smr2': r.append(np.log(max(100-m, 1e-6)/max(100-t, 1e-6)))
            else: r.append(np.log(max(m, 1e-12)/max(t, 1e-12)))
        return np.array(r)
    v0 = sq*zk
    x0 = np.concatenate([[v0[0]], np.log(np.diff(v0))])
    res = least_squares(resid, x0, method='trf', max_nfev=3000)
    x = res.x
    v = x[0] + np.concatenate([[0], np.cumsum(np.exp(x[1:]))])
    f = PchipInterpolator(zk, v)
    vals = f(ndtri((np.arange(N)+0.5)/N))
    vals -= vals.mean()
    return vals

def rank_map(field, vals):
    out = np.empty(field.size)
    out[np.argsort(field.ravel(), kind='stable')] = vals
    return out.reshape(field.shape)

def gen_field(Wf, shape2, a, b, H, theta, crop, s=0.0):
    R2, C2 = shape2
    fy = np.fft.fftfreq(R2)[:, None]*2*np.pi
    fx = np.fft.rfftfreq(C2)[None, :]*2*np.pi
    c, sn = np.cos(theta), np.sin(theta)
    v = fx*c + fy*sn
    u = -fx*sn + fy*c
    P = 1.0/(1+(a*u)**2+(b*v)**2)**(1+H)
    if s > 0: P = P*np.exp(-(fx**2+fy**2)*s*s)
    P[0, 0] = 0
    F = np.fft.irfft2(Wf*np.sqrt(P), s=shape2)
    return F[:crop[0], :crop[1]]

def acf_measure(Z, dx):
    r, c = Z.shape
    Z = Z - Z.mean()
    F = np.fft.rfft2(Z, s=(2*r, 2*c))
    A = np.fft.irfft2(np.abs(F)**2, s=(2*r, 2*c))
    A = np.fft.fftshift(A/A[0, 0])
    cr, cc = r, c
    maxR = 0.9*min(r, c)
    step = 0.5
    rad = np.arange(0, maxR, step)
    angs = np.deg2rad(np.arange(0, 180, 0.5))
    rr = cr + rad[None, :]*np.sin(angs)[:, None]
    co = cc + rad[None, :]*np.cos(angs)[:, None]
    vals = map_coordinates(A, [rr.ravel(), co.ravel()], order=1).reshape(rr.shape)
    below = vals <= 0.2
    has = below.any(1)
    idx = np.where(has, below.argmax(1), len(rad)-1)
    L = np.empty(len(angs))
    for k in range(len(angs)):
        j = idx[k]
        if has[k] and j > 0:
            v1, v2 = vals[k, j-1], vals[k, j]
            fr = (v1-0.2)/(v1-v2) if v1 != v2 else 0
            L[k] = (rad[j-1] + fr*step)*dx
        else:
            L[k] = rad[j]*dx
    j = int(np.argmax(L))
    return L.min(), L.max(), np.rad2deg(angs[j]), (not has[j])

def slopes(Z, dx):
    gy, gx = np.gradient(Z, dx)
    sdq_c = np.sqrt(np.mean(gx**2+gy**2))
    fx = np.diff(Z, axis=1)[:-1, :]/dx; fy = np.diff(Z, axis=0)[:, :-1]/dx
    sdq_f = np.sqrt(np.mean(fx**2+fy**2))
    sdr = 100*np.mean(np.sqrt(1+fx**2+fy**2)-1)
    return sdq_c, sdq_f, sdr

def main():
    inp = json.load(open(sys.argv[1])); od = sys.argv[2]
    os.makedirs(od, exist_ok=True)
    R, C, dx = int(inp['rows']), int(inp['cols']), float(inp['dx_um'])
    p1 = inp.get('stage1_params', {}); p2 = inp.get('stage2_params', {})
    N = R*C
    rng = np.random.default_rng()
    vals = build_distribution(p1, N)
    P = mr_params(vals); P['Sp'] = vals.max(); P['Sv'] = -vals.min()
    print('stage1 dist:', {k: (round(float(P[k]), 5), round(p1[k], 5)) for k in p1 if k in P})
    shape2 = (2*R, 2*C)
    W = rng.standard_normal(shape2)
    Wf = np.fft.rfft2(W)
    lat1 = gen_field(Wf, shape2, 6.0, 6.0, 1.0, 0.0, (R, C))
    Z1 = rank_map(lat1, vals)
    np.savetxt(os.path.join(od, 'stage1.csv'), Z1, delimiter=',', fmt='%.6g')

    Sal_t = p2.get('Sal', 10*dx)
    Str_t = p2.get('Str', 1.0)
    theta = np.deg2rad(p2.get('Std', 0.0))
    Sdq_t = p2.get('Sdq', None)
    if Sdq_t is None and p2.get('Sdr') is not None:
        Sdq_t = np.sqrt(2*p2['Sdr']/100)
    L_t = Sal_t/max(Str_t, 1e-3)
    a = Sal_t/dx/2; b = max(L_t/dx/2, a); H = 1.0; s = 1.0
    hist = []; best = None
    for it in range(30):
        lat = gen_field(Wf, shape2, a, b, H, theta, (R, C), s)
        Z = rank_map(lat, vals)
        sal, lmax, ang, capped = acf_measure(Z, dx)
        sdqc, sdqf, sdr = slopes(Z, dx)
        sdq = np.sqrt(sdqc*sdqf)
        err = np.log(sal/Sal_t)**2 + np.log(max(sal/lmax, 1e-6)/Str_t)**2
        if Sdq_t: err += np.log(sdq/Sdq_t)**2
        print(it, 'a%.2f b%.1f H%.3f Sal %.2f Str %.4f Std %.1f Sdq c%.5f f%.5f Sdr %.4f err %.4g' % (a, b, H, sal, sal/lmax, ang, sdqc, sdqf, sdr, err))
        if best is None or err < best[0]: best = (err, Z.copy())
        if err < 1e-7 or time.time()-T0 > 480: break
        a *= (Sal_t/sal)
        if capped and lmax < L_t: b *= 1.5
        elif Str_t < 0.999: b *= (L_t/lmax)
        b = max(b, a)
        if Str_t >= 0.999: b = a
        if Sdq_t:
            hist.append((H, np.log(sdq/Sdq_t)))
            if len(hist) >= 2 and abs(hist[-1][1]-hist[-2][1]) > 1e-4 and abs(hist[-1][0]-hist[-2][0]) > 1e-4:
                sl = (hist[-1][1]-hist[-2][1])/(hist[-1][0]-hist[-2][0])
                dH = -hist[-1][1]/sl if sl < 0 else 0.5*hist[-1][1]
            else:
                dH = 1.0*hist[-1][1]
            H = float(np.clip(H + np.clip(dH, -0.4, 0.4), 0.02, 6.0))
    Z2 = best[1]
    np.savetxt(os.path.join(od, 'stage2.csv'), Z2, delimiter=',', fmt='%.6g')
    print('best err', best[0], 'corr', np.corrcoef(Z1.ravel(), Z2.ravel())[0, 1], 't', time.time()-T0)

main()
