```python
import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import math
import sys
import time

import numpy as np
from scipy import fft, ndimage, optimize, special


def numbers(d):
    result = {}
    for k, v in d.items():
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            result[k] = v
    return result


def positive(d, k):
    x = d.get(k, 0.0)
    return x if x > 0 else 0.0


def fit_heights(n, t):
    """Fit a monotone, piecewise linear inverse material-ratio curve."""
    if n == 1:
        return np.zeros(1, dtype=np.float32)
    if t.get("Sq") == 0 or (t.get("Sa") == 0 and "Sq" not in t):
        return np.zeros(n, dtype=np.float32)

    scale = (positive(t, "Sq") or 1.2533 * positive(t, "Sa")
             or positive(t, "Sk") / 2.6 or positive(t, "Sz") / 7
             or max(positive(t, "Sp"), positive(t, "Sv")) / 4
             or 1.0)
    tail = 0.5 / n
    low = np.array([.000001, .000005, .00002, .00008, .00025, .0007,
                    .0018, .004, .008, .015, .025, .04, .06, .08, .10,
                    .125, .15, .175, .20, .23, .26, .29, .32, .35,
                    .38, .41, .44, .47])
    extra = [1 - t[k] / 100 for k in ("Smr1", "Smr2") if k in t]
    p = np.unique(np.clip(np.r_[tail, low, .5, 1-low, extra, 1-tail],
                          tail, 1-tail))
    # Linear interpolation basis, with flat extrapolation beyond the first
    # and last sample probabilities.
    def basis(at):
        return np.column_stack([
            np.interp(at, p, b) for b in np.eye(len(p))
        ])

    edges = np.r_[0., p, 1.]
    mid = (edges[1:] + edges[:-1]) * .5
    half = np.diff(edges) * .5
    glx, glw = np.polynomial.legendre.leggauss(3)
    g = basis((mid[:, None] + half[:, None] * glx).ravel())
    w = (half[:, None] * glw).ravel()
    mean_op = w @ g

    use_core = any(k in t for k in ("Sk", "Spk", "Svk", "Smr1", "Smr2"))
    if use_core:
        starts = np.linspace(0, .6, 301)
        sec_op = (basis(starts + .4) - basis(starts)) / .4
        x = np.linspace(0, .4, 25)
        xw = np.ones(len(x))
        xw[[0, -1]] = .5
        xw /= xw.sum()
        ga = basis((starts[:, None] + x).ravel()).reshape(
            len(starts), len(x), len(p))
        slope_op = np.einsum("j,ijk->ik", xw * (x - .2), ga)
        slope_op /= np.dot(xw, (x - .2)**2)
        intercept_op = np.einsum("j,ijk->ik", xw, ga)
        intercept_op -= (starts + .2)[:, None] * slope_op

    normal = special.ndtri(p)
    nd = np.diff(normal)
    gnd = np.log(np.maximum(nd, 1e-9))

    floors = {"Sa": .16, "Sq": .22, "Ssk": .30, "Sku": 1.0,
              "Sp": .5, "Sv": .5, "Sz": .8, "Sk": .4,
              "Spk": .07, "Svk": .07, "Smr1": 4., "Smr2": 15.,
              "Vmp": .012, "Vmc": .08, "Vvc": .08, "Vvv": .018}
    dimless = {"Ssk", "Sku", "Smr1", "Smr2"}
    target = {k: t[k] if k in dimless else t[k] / scale
              for k in floors if k in t}
    weight = {k: 1 / max(abs(v), floors[k]) for k, v in target.items()}
    for k in ("Sa", "Sq", "Sp", "Sv"):
        if k in weight:
            weight[k] *= 1.7
    if "Smr2" in weight:
        weight["Smr2"] = 1. / max(6., min(abs(target["Smr2"]),
                                             abs(100-target["Smr2"])))
    temp = .018

    def get_q(logd):
        q = np.r_[0., np.cumsum(np.exp(logd))]
        return q - np.dot(mean_op, q)

    def residual(logd):
        q = get_q(logd)
        a = np.r_[q[0], q, q[-1]]
        integ = np.r_[0., np.cumsum(np.diff(edges) * (a[1:] + a[:-1]) * .5)]

        def integral(u):
            u = np.clip(u, 0., 1.)
            i = min(len(edges)-2, max(0, np.searchsorted(edges, u)-1))
            h = u - edges[i]
            z = a[i] + h * (a[i+1]-a[i]) / (edges[i+1]-edges[i])
            return integ[i] + .5 * h * (a[i] + z)

        y = g @ q
        y2 = y*y
        m2 = max(np.dot(w, y2), 1e-20)
        q2, q9 = np.interp([.2, .9], p, q)
        i2, i9 = integral(.2), integral(.9)
        vmp = integ[-1] - i9 - .1*q9
        vvv = .2*q2 - i2
        val = {
            "Sa": -2*integral(np.interp(0., q, p)), "Sq": np.sqrt(m2),
            "Ssk": np.dot(w, y2*y) / m2**1.5,
            "Sku": np.dot(w, y2*y2) / m2**2,
            "Sp": q[-1], "Sv": -q[0], "Sz": q[-1]-q[0],
            "Vmp": vmp, "Vvv": vvv,
            "Vmc": integ[-1]-i2-.8*q2-vmp,
            "Vvc": .9*q9-i9-vvv,
        }
        if use_core:
            s = sec_op @ q
            v = np.exp(np.maximum(-80., -(s-s.min())/temp))
            v /= v.sum()
            sk = v @ (slope_op @ q)
            bottom = v @ (intercept_op @ q)
            top = bottom + sk
            up, dn = np.interp([top, bottom], a, edges)
            val.update(
                Sk=sk, Smr1=100*(1-up), Smr2=100*(1-dn),
                Spk=2*(integ[-1]-integral(up)-(1-up)*top)/max(1-up, 1e-12),
                Svk=2*(dn*bottom-integral(dn))/max(dn, 1e-12),
            )
        r = [(val[k] - v) * weight[k] for k, v in target.items()]
        if "Sq" not in target:
            r.append(.025*(np.sqrt(m2)-1))
        lrel = logd - gnd
        return np.r_[r, .006*lrel, .022*np.diff(lrel), .012*np.diff(lrel, 2)]

    logd = gnd.copy()
    if target:
        for temperature, count in ((.018, 105), (.003, 70), (.00065, 55)):
            temp = temperature
            sol = optimize.least_squares(
                residual, logd, bounds=(-24, 5), max_nfev=count,
                ftol=5e-7, xtol=5e-7, gtol=5e-7)
            logd = sol.x
            if not use_core:
                break
    q = get_q(logd)
    h = np.interp((np.arange(n, dtype=np.float64)+.5)/n, p, q) * scale
    h -= h.mean()
    return h.astype(np.float32)


def standard(z):
    z = np.asarray(z, dtype=np.float32, order="C")
    z = z - z.mean(dtype=np.float64)
    z /= max(float(z.std()), 1e-20)
    return z


def rank_map(z, h):
    ind = np.argsort(z.ravel(), kind="quicksort")
    a = np.empty_like(h)
    a[ind] = h
    return a.reshape(z.shape)


def spectral_grid(shape):
    ny, nx = shape
    y = fft.fftfreq(ny).astype(np.float32)[:, None]
    x = fft.rfftfreq(nx).astype(np.float32)[None, :]
    return y, x, y*y+x*x


def gradient_metrics(z, dx, area=False):
    g2 = np.zeros_like(z)
    if z.shape[0] > 1:
        g = np.gradient(z, dx, axis=0)
        np.square(g, out=g)
        g2 += g
    if z.shape[1] > 1:
        g = np.gradient(z, dx, axis=1)
        np.square(g, out=g)
        g2 += g
    sdq = math.sqrt(float(g2.mean(dtype=np.float64)))
    if area:
        # Rationalized sqrt(1+s)-1 avoids cancellation for shallow surfaces.
        sdr = 100 * np.mean(g2 / (np.sqrt(1+g2)+1), dtype=np.float64)
    else:
        sdr = 0.
    return sdq, sdr


def angle_diff(a, b):
    return (a-b+np.pi*.5) % np.pi - np.pi*.5


class ACF:
    def __init__(self, z, linear=False):
        self.ny, self.nx = z.shape
        self.linear = linear
        shape = (fft.next_fast_len(2*self.ny-1),
                 fft.next_fast_len(2*self.nx-1)) if linear else z.shape
        f = fft.rfft2(z - z.mean(), s=shape)
        ac = fft.irfft2(f.real*f.real+f.imag*f.imag, s=shape)
        self.ac = ac / max(float(ac[0, 0]), 1e-30)

    def limit(self, th):
        mul = .91 if self.linear else .5
        cy = mul*self.ny if self.ny > 1 else 0.
        cx = mul*self.nx if self.nx > 1 else 0.
        ay, ax = np.abs(np.sin(th)), np.abs(np.cos(th))
        return np.minimum(np.where(ay < 1e-8, np.inf, cy/np.maximum(ay, 1e-8)),
                          np.where(ax < 1e-8, np.inf, cx/np.maximum(ax, 1e-8)))

    def value(self, r, th):
        y, x = r*np.sin(th), r*np.cos(th)
        sh = np.broadcast(y, x).shape
        coords = np.array([np.broadcast_to(y, sh).ravel(),
                           np.broadcast_to(x, sh).ravel()])
        v = ndimage.map_coordinates(self.ac, coords, order=1,
                                    mode="grid-wrap", prefilter=False).reshape(sh)
        if self.linear:
            overlap = (1-np.abs(y)/self.ny)*(1-np.abs(x)/self.nx)
            v = v / np.sqrt(np.maximum(overlap, .02))
        return v

    def ray(self, th):
        th = np.atleast_1d(th)
        cap = self.limit(th)
        rm = max(float(cap.max()), 1.0)
        steps = np.r_[np.arange(0., 4., .25),
                      np.geomspace(4., max(4.01, rm), 180)]
        r = np.minimum(steps[None, :], cap[:, None])
        v = self.value(r, th[:, None])
        hit = v < .2
        j = hit.argmax(axis=1)
        rows = np.arange(len(th))
        j0 = np.maximum(0, j-1)
        u, l = v[rows, j0], v[rows, j]
        a, b = r[rows, j0], r[rows, j]
        rc = a + (b-a)*np.clip((u-.2)/np.maximum(u-l, 1e-12), 0, 1)
        return np.where(hit.any(axis=1), rc, cap)

    def measure(self, hint):
        if min(self.nx, self.ny) == 1:
            a = 0. if self.nx > 1 else np.pi/2
            l = float(self.ray(a)[0])
            return l, l, a
        d = np.pi/180
        a = np.r_[np.arange(180)*d, hint+np.arange(-8, 9)*d/4]
        r = self.ray(a)
        i, j = np.argmin(r), np.argmax(r)
        left = optimize.minimize_scalar(
            lambda b: self.ray(b)[0], bounds=(a[i]-d, a[i]+d),
            method="bounded", options={"xatol": .0008})
        right = optimize.minimize_scalar(
            lambda b: -self.ray(b)[0], bounds=(a[j]-d, a[j]+d),
            method="bounded", options={"xatol": .00025})
        if -right.fun > r[j]:
            return min(r[i], left.fun), -right.fun, right.x % np.pi
        return min(r[i], left.fun), r[j], a[j] % np.pi


def catchments(z, threshold, want_volume):
    """Steepest-ascent watershed and topographic-prominence pruning."""
    ny, nx = z.shape
    ix = np.arange(z.size, dtype=np.int32).reshape(z.shape)
    parent = ix.copy()
    grade = np.zeros_like(z)
    links = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ay = slice(max(0, -dy), min(ny, ny-dy))
        ax = slice(max(0, -dx), min(nx, nx-dx))
        by = slice(max(0, dy), min(ny, ny+dy))
        bx = slice(max(0, dx), min(nx, nx+dx))
        a, b = (ay, ax), (by, bx)
        links.append((a, b))
        d = z[b] - z[a]
        if dx and dy:
            d *= .70710678
        u = d > grade[a]
        grade[a][u] = d[u]
        parent[a][u] = ix[b][u]
        d *= -1
        u = d > grade[b]
        grade[b][u] = d[u]
        parent[b][u] = ix[a][u]
    p = parent.ravel()
    while True:
        pp = p[p]
        if np.array_equal(pp, p):
            break
        p = pp
    roots = np.flatnonzero(parent.ravel() == ix.ravel())
    k = len(roots)
    LUT = np.empty(z.size, dtype=np.int32)
    LUT[roots] = np.arange(k, dtype=np.int32)
    lab = LUT[p].reshape(z.shape)
    birth = z.ravel()[roots]
    keys, levels = [], []
    for a, b in links:
        u, v = lab[a], lab[b]
        mask = u != v
        u, v = u[mask], v[mask]
        keys.append(np.minimum(u,v).astype(np.int64)*k+np.maximum(u,v))
        levels.append(np.minimum(z[a][mask], z[b][mask]))
    keys = np.concatenate(keys)
    levels = np.concatenate(levels)
    death = np.full(k, float(z.min()), dtype=np.float32)
    elder = np.full(k, -1, dtype=np.int32)
    if keys.size:
        o = np.argsort(keys)
        keys = keys[o]
        levels = levels[o]
        ii = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1]
        levels = np.maximum.reduceat(levels, ii)
        keys = keys[ii]
        o = np.argsort(levels)[::-1]
        l1, l2 = (keys[o]//k).tolist(), (keys[o]%k).tolist()
        lev = levels[o].tolist()
        uf = list(range(k))
        bval = birth.tolist()
        for a, b, s in zip(l1, l2, lev):
            while uf[a] != a:
                uf[a] = uf[uf[a]]
                a = uf[a]
            while uf[b] != b:
                uf[b] = uf[uf[b]]
                b = uf[b]
            if a == b:
                continue
            if bval[a] < bval[b]:
                a, b = b, a
            uf[b] = a
            elder[b] = a
            death[b] = s
    keep = (birth-death >= threshold) | (elder < 0)
    vol = 0.
    if want_volume:
        ids = np.arange(k, dtype=np.int32)
        merged = np.where(keep, ids, elder)
        while True:
            a = merged[merged]
            if np.array_equal(a, merged):
                break
            merged = a
        # Integrate the part of each basin above its merge contour.
        vol = np.maximum(z - death[merged[lab]], 0).sum(dtype=np.float64)
    return roots[keep], vol


def peak_curvature(z, roots, dx):
    ny, nx = z.shape
    y, x = np.divmod(roots, nx)
    inside = (y > 0) & (y < ny-1) & (x > 0) & (x < nx-1)
    y, x = y[inside], x[inside]
    if y.size == 0:
        return 0.
    c = z[y, x]
    l, r = z[y, x-1], z[y, x+1]
    u, d = z[y-1, x], z[y+1, x]
    zx, zy = (r-l)/(2*dx), (d-u)/(2*dx)
    zxx, zyy = (l+r-2*c)/dx**2, (u+d-2*c)/dx**2
    zxy = (z[y+1,x+1]-z[y+1,x-1]-z[y-1,x+1]+z[y-1,x-1])/(4*dx**2)
    curv = ((1+zy*zy)*zxx-2*zx*zy*zxy+(1+zx*zx)*zyy)
    curv /= 2*(1+zx*zx+zy*zy)**1.5
    return -1000*float(curv.mean())


def features(z, dx, volumes=False):
    th = .05*float(np.ptp(z))
    tops, vp = catchments(z, th, volumes)
    lows, vd = catchments(-z, th, volumes)
    pa = dx*dx
    a = z.size*pa
    npk, ndl = max(len(tops), 1), max(len(lows), 1)
    return {
        "Spd": npk*1e6/a, "Sha": a/npk, "Sda": a/ndl,
        "Spc": peak_curvature(z, tops, dx),
        "Shv": vp*pa/npk, "Sdv": vd*pa/ndl,
    }, tops, lows


class Synthesis:
    def __init__(self, shape, dx, h, t, rng):
        self.shape, self.dx, self.h, self.t = shape, dx, h, t
        self.rng = rng
        ny, nx = shape
        self.ny, self.nx = shape
        self.white = rng.standard_normal(shape, dtype=np.float32)
        self.f = fft.rfft2(self.white)
        self.ky, self.kx, self.k2 = spectral_grid(shape)
        fmin = 1.8 / max(ny, nx)
        filt = np.exp(-5*self.k2) / np.sqrt(self.k2 + fmin*fmin)
        filt[0,0] = 0
        self.anchor = standard(fft.irfft2(self.f*filt, s=shape))

    def prepare(self):
        t, dx = self.t, self.dx
        ny, nx = self.shape
        self.sq = float(np.std(self.h))
        self.has_area = positive(t, "Sdr") > 0
        q = positive(t, "Sdq")
        v = positive(t, "Sdr") / 100
        q2 = math.sqrt(v*(2+v)) if v > 0 else 0.
        self.ggoal = (q**.72*q2**.28 if q > 0 and q2 > 0 else q or q2)
        self.has_grad = self.ggoal > 0
        self.has_spatial = any(k in t for k in ("Sal", "Str", "Std"))
        emin = max(1., min(ny, nx))
        area = ny*nx*dx*dx
        spacing = math.sqrt(1e6/positive(t,"Spd"))/dx if positive(t,"Spd") else 0.
        if not spacing:
            v = positive(t, "Sha") or positive(t, "Sda")
            spacing = math.sqrt(v)/dx if v else 0.
        self.spacing = spacing
        roughness_length = (2.2*self.sq/(self.ggoal*dx)
                            if self.has_grad else 0.)
        self.short = positive(t, "Sal") / dx
        if not self.short:
            self.short = np.clip(roughness_length or .42*spacing or .025*emin,
                                 .85, max(1., .3*emin))
        asp = positive(t, "Str") or (.72 if "Std" in t else .92)
        self.ratio = float(np.clip(asp, .001, 1.))
        self.th = np.deg2rad(t.get("Std", 0.)) % np.pi
        self.long = max(self.short, self.short/self.ratio)
        cap = min(.5*ny/max(abs(np.sin(self.th)), 1e-10),
                  .5*nx/max(abs(np.cos(self.th)), 1e-10))
        self.linear = self.long > 1.006*cap and (positive(t, "Str") > 0)
        self.long = min(self.long, (1.80 if self.linear else .997)*cap)
        self.short = min(self.short, self.long)
        self.angle_weight = min(1., 4*(1-self.ratio)) if "Std" in t else 0.
        if ny == 1 or nx == 1:
            self.th = 0. if nx > 1 else np.pi/2
            self.angle_weight = 0.
            self.long = self.short
        self.anchw = .115
        if self.has_grad:
            ga, _ = gradient_metrics(self.anchor, dx)
            self.anchw = min(self.anchw, .32*self.ggoal/max(ga*self.sq, 1e-20))

        ypad = min(ny, int(1.45*self.long*abs(np.sin(self.th))+.9*self.short))
        xpad = min(nx, int(1.45*self.long*abs(np.cos(self.th))+.9*self.short))
        if ypad < .12*ny:
            ypad = 0
        if xpad < .12*nx:
            xpad = 0
        self.bigshape = (fft.next_fast_len(ny+ypad) if ypad else ny,
                         fft.next_fast_len(nx+xpad) if xpad else nx)
        if self.bigshape != self.shape:
            yy = (self.bigshape[0]-ny)//2
            xx = (self.bigshape[1]-nx)//2
            self.crop = (slice(yy,yy+ny), slice(xx,xx+nx))
            w = self.rng.standard_normal(self.bigshape, dtype=np.float32)
            w[self.crop] = self.white
            self.bigf = fft.rfft2(w)
            self.by, self.bx, _ = spectral_grid(self.bigshape)
        else:
            self.bigf, self.by, self.bx = self.f, self.ky, self.kx
            self.crop = (slice(None),slice(None))
        self.mkey, self.ukey = None, None
        self.fnames = [k for k in ("Spd","Sha","Sda","Spc","Sdv","Shv")
                       if positive(t,k)]
        self.volumes = "Sdv" in self.fnames or "Shv" in self.fnames
        self.deadline = time.monotonic() + 440

    def macro(self, pars):
        if pars != self.mkey:
            sm, sl, ang = pars
            sn, cs = np.sin(ang), np.cos(ang)
            a = self.by*cs-self.bx*sn
            b = self.by*sn+self.bx*cs
            exponent = -2*np.pi**2*(sm*sm*a*a+sl*sl*b*b)
            fil = np.exp(exponent - exponent.flat[1:].max()
                         if exponent.size > 1 else exponent)
            fil[0,0] = 0
            z = fft.irfft2(fil*self.bigf, s=self.bigshape)[self.crop]
            self.mkey, self.mz = pars, standard(z)
        return self.mz

    def micro(self, width, aspect, ang):
        key = (width, aspect, 0. if aspect == 1 else ang)
        if key != self.ukey:
            if aspect == 1:
                k = self.k2
            else:
                sn, cs = np.sin(ang), np.cos(ang)
                k = (self.ky*cs-self.kx*sn)**2
                k += aspect**2*(self.ky*sn+self.kx*cs)**2
            ex = 2*np.pi**2*width*width*k
            win = np.exp(-ex)*(-np.expm1(-10*ex))
            w = standard(fft.irfft2(self.f*win, s=self.shape))
            self.ukey, self.uz = key, w
        return self.uz

    def gvalue(self, z):
        q, a = gradient_metrics(z, self.dx, self.has_area)
        if not self.has_area:
            return q
        a /= 100
        q2 = math.sqrt(a*(2+a))
        if positive(self.t, "Sdq"):
            return q**.72*q2**.28
        return q2

    def render(self, macro, detail, amp):
        width, beta, aspect = detail
        m = self.macro(macro)
        u = self.micro(width, aspect, macro[2])
        a = m + self.anchw*self.anchor
        if beta != 0:
            u = standard(u*np.exp(beta*np.clip(m, -2.6, 2.6)))

        def surface(v):
            return rank_map(a+v*u, self.h)

        if not self.has_grad:
            return surface(amp), amp, 0.
        gg = self.ggoal
        x = float(np.clip(amp, .0, 12.))
        z = surface(x)
        g = self.gvalue(z)
        best = abs(math.log(max(g, 1e-30)/gg)), z, x
        if best[0] < .007:
            return z, x, best[0]

        # A low-frequency/high-frequency mixture is nearly linear in
        # squared gradient versus detail power, but use measured values.
        if g > gg:
            y = x*.60
        else:
            y = max(x*1.45, x+.045)
        lower, upper = None, None
        values = [(x, g)]
        for _ in range(6):
            y = float(np.clip(y, 0., 20.))
            z = surface(y)
            gy = self.gvalue(z)
            values.append((y, gy))
            err = abs(math.log(max(gy, 1e-30)/gg))
            if err < best[0]:
                best = err, z, y
            if err < .007:
                break
            for vv, gv in values[-2:]:
                if gv <= gg and (lower is None or vv > lower[0]):
                    lower = (vv, gv)
                if gv >= gg and (upper is None or vv < upper[0]):
                    upper = (vv, gv)
            if lower is not None and upper is not None and upper[0] > lower[0]:
                x0, g0 = lower
                x1, g1 = upper
                frac = (gg*gg-g0*g0)/max(g1*g1-g0*g0, 1e-30)
                y = math.sqrt(x0*x0+np.clip(frac,.08,.92)*(x1*x1-x0*x0))
            elif gy > gg:
                if y <= .002:
                    break
                y = y*.38 if y > .03 else 0.
            else:
                if y >= 19.:
                    break
                y = max(y*1.85, y+.06)
        return best[1], best[2], best[0]

    def spatial_error(self, z, hint):
        ac = ACF(z, self.linear)
        sm, sl, th = ac.measure(hint)
        es = math.log(max(sm, .08)/max(self.short, .08))
        el = math.log(max(sl, .08)/max(self.long, .08))
        ea = angle_diff(th, self.th)
        score = es*es + el*el + (2.7*self.angle_weight*ea)**2
        # The ray can be censored at the edge of the available ACF.
        # The value at the requested lag gives a direction for the update.
        rr = min(self.long, .999*float(ac.limit(self.th)))
        rlong = float(ac.value(rr, self.th))
        if sl >= .98*float(ac.limit(th)) and rlong > .20:
            el = max(el, .5*math.log(1.60944/max(.03, -math.log(min(.999, rlong)))))
            score += .35*el*el
        return score, es, el, ea

    def tune_spatial(self, macro, detail, amp, steps):
        best = None
        use = self.has_spatial
        for it in range(steps if use else 1):
            z, amp, ge = self.render(macro, detail, amp)
            if use:
                se, es, el, ea = self.spatial_error(z, macro[2])
            else:
                se = es = el = ea = 0.
            cost = se + 2.4*ge*ge
            if best is None or cost < best[0]:
                best = cost, macro, amp, z
            if cost < .00018 or time.monotonic() > self.deadline:
                break
            sm, sl, angle = macro
            fac = .84 if it < 4 else .63
            # If only a subset of the spatial parameters was supplied,
            # the unspecified values serve as mild shape defaults.
            sm *= math.exp(-fac*np.clip(es, -.64, .64))
            sl *= math.exp(-fac*np.clip(el, -.72, .72))
            if self.angle_weight:
                angle -= min(.90, .45+.55*self.angle_weight)*np.clip(ea, -.60, .60)
            lim = 1.45*max(self.shape)
            sm = float(np.clip(sm, .17, lim))
            sl = float(np.clip(max(sm, sl), .17, lim))
            macro = (sm, sl, angle % np.pi)
        return best

    def feature_cost(self, met):
        score = 0.
        wt = {"Spd": 1.0, "Sha": .8, "Sda": .9,
              "Spc": .23, "Shv": .10, "Sdv": .10}
        if "Spd" in self.fnames and "Sha" in self.fnames:
            wt["Sha"] = .23
        for k in self.fnames:
            r = max(met[k]/self.t[k], .015)
            score += wt[k] * math.log(r)**2
        return score

    def make_stage2(self):
        self.prepare()
        m = (max(.18, self.short/2.30),
             max(.18, self.long/2.16), self.th)
        w0 = .077*self.spacing if self.spacing else .18*self.short
        wmax = max(1., .18*min(self.shape))
        w0 = float(np.clip(w0, .48, min(18., wmax)))
        d = (w0, 0., 1.)
        amp = .28
        sc, m, amp, z = self.tune_spatial(m, d, amp, 9)
        if not self.fnames:
            return self.finish(z, need_features=("S10z" in self.t))

        # Profile the short-wavelength bandwidth at nearly fixed gradient,
        # then fit separate hill/dale counts by varying the local variance.
        best = None
        tried = set()
        mref, aref = m, amp

        def trial(d, m=mref, amp=aref):
            nonlocal best
            w, b, ar = d
            d = (float(np.clip(w, .36, wmax)),
                 float(np.clip(b, -.94, .94)), float(ar))
            key = (tuple(round(v, 4) for v in d), m)
            if key in tried or time.monotonic() > self.deadline:
                return
            tried.add(key)
            z, a, ge = self.render(m, d, amp)
            f, _, _ = features(z, self.dx, self.volumes)
            se = self.spatial_error(z, m[2])[0] if self.has_spatial else 0.
            score = self.feature_cost(f) + 3.0*ge*ge + .65*se
            if best is None or score < best[0]:
                best = score, d, m, a, z, f

        trial(d)
        for k in (.64, 1.47, .43, 2.15, 2.95, .83, 1.22):
            trial((w0*k, 0., 1.))
        if best is None:
            return self.finish(z, need_features=True)
        for step in (.51, .28, .14):
            if time.monotonic() > self.deadline:
                break
            _, (w,b,a), mm, aa, _, _ = best
            for wd, bd in ((0,1), (0,-1), (1,0), (-1,0)):
                trial((w*math.exp(.75*step*wd), b+step*bd, a), mm, aa)
        _, (w,b,a), mm, aa, _, _ = best
        for ar in (1.65, .61):
            trial((w,b,ar), mm, aa)
        _, d, m, amp, zpre, fpre = best

        sp, m, amp, z = self.tune_spatial(m, d, amp, 9)
        f, _, _ = features(z, self.dx, self.volumes)
        if self.has_spatial:
            spp = self.spatial_error(zpre, m[2])[0]
        else:
            spp = 0.
        # Keep the spatial correction unless it substantially damages
        # the counts and buys very little improvement in the ACF.
        if self.feature_cost(f)+1.8*sp > self.feature_cost(fpre)+1.8*spp+.018:
            z = zpre
        return self.finish(z, need_features=True)

    def finish(self, z, need_features):
        t, dx = self.t, self.dx
        if not need_features or z.size < 9:
            return z
        goal = positive(t, "Spc")
        if goal and min(z.shape) > 2:
            _, tops, _ = features(z, dx, False)
            c = peak_curvature(z, tops, dx)
            if c > 0 and abs(c-goal)/goal > .022:
                old = z
                z = z.copy()
                ny, nx = z.shape
                y, x = np.divmod(tops, nx)
                good = (y>0)&(x>0)&(y<ny-1)&(x<nx-1)
                y, x = y[good], x[good]
                if c < goal:
                    bump = min((goal-c)*dx*dx/2000, .16*self.sq)
                    z[y,x] += bump
                else:
                    frac = np.clip(1-goal/c, 0, .62)
                    zp = z[y,x].copy()
                    for dy, ddx in ((0,1),(0,-1),(1,0),(-1,0)):
                        ix = (y+dy,x+ddx)
                        zn = old[ix]
                        np.maximum.at(z, ix, zn+frac*np.maximum(zp-zn, 0))
                z = rank_map(z, self.h)

        goal10 = positive(t, "S10z")
        if goal10:
            th = .05*float(np.ptp(z))
            high, _ = catchments(z, th, False)
            low, _ = catchments(-z, th, False)
            z = z.copy()
            flat = z.ravel()
            hi = high[np.argsort(flat[high])[-5:]]
            lo = low[np.argsort(-flat[low])[-5:]]
            if len(hi) > 1 and len(lo) > 1:
                H, L = float(flat[hi].mean()), float(-flat[lo].mean())
                gap = goal10-H-L
                if gap > 0:
                    cap = float(np.ptp(z))-H-L
                    a = np.clip(gap/max(cap,1e-20), 0., .999)
                    for ids, sign in ((hi,1), (lo,-1)):
                        v = sign*flat[ids]
                        flat[ids] = sign*(v+a*(v[-1]-v))
                elif -gap > .001*self.sq:
                    # Compress only the tails. Preserve the highest summit
                    # and the lowest pit, including the measured Sp and Sv.
                    for ids, sign in ((hi,1), (lo,-1)):
                        f = sign*flat
                        v = f[ids]
                        k = len(ids)
                        drop = -gap*.5*k/(k-1)
                        pivot = max(0., float(v[0])-max(.10*self.sq, 1.1*drop))
                        denom = max(float(np.mean(v[:-1]))-pivot, 1e-20)
                        a = np.clip(drop/denom, 0., .75)
                        fnew = f - a*np.maximum(f-pivot,0.)
                        fnew[ids[-1]] = v[-1]
                        flat[:] = sign*fnew
                    # Preserve endpoints while removing the very small mean
                    # shift caused by the tail edit.
                    loh, hih = float(self.h[0]), float(self.h[-1])
                    z = np.clip(z, loh, hih)
        return z


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python program.py input.json output_dir")
    with open(sys.argv[1], encoding="utf-8") as f:
        inp = json.load(f)
    rows, cols = int(inp["rows"]), int(inp["cols"])
    dx = float(inp["dx_um"])
    if rows < 1 or cols < 1 or not np.isfinite(dx) or dx <= 0:
        raise ValueError("rows, cols and dx_um must be positive")
    t1 = numbers(inp.get("stage1_params", {}))
    t2 = numbers(inp.get("stage2_params", {}))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    h = fit_heights(rows*cols, t1)
    rng = np.random.default_rng()
    gen = Synthesis((rows,cols), dx, h, t2, rng)
    stage1 = rank_map(gen.anchor, h)
    np.savetxt(os.path.join(out,"stage1.csv"), stage1, delimiter=",", fmt="%.9g")
    if not t2 or h[0] == h[-1] or rows*cols < 9:
        stage2 = stage1
    else:
        stage2 = gen.make_stage2()
    np.savetxt(os.path.join(out,"stage2.csv"), stage2, delimiter=",", fmt="%.9g")


if __name__ == "__main__":
    main()
```
FINAL