```python
import json
import math
import os
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy import fft, ndimage, optimize, sparse, special


HEIGHT_KEYS = {
    "sa", "sq", "sp", "sv", "sz", "sk", "spk", "svk",
    "vmp", "vmc", "vvc", "vvv"
}


def read_params(data):
    out = {}
    for key, value in data.items():
        try:
            value = float(value)
        except (ValueError, TypeError, OverflowError):
            continue
        if np.isfinite(value):
            out[key.lower()] = value
    return out


class Quantiles:
    """Fit a decreasing piecewise-linear height vs. material ratio curve."""

    def __init__(self, n, target):
        self.n = n
        self.scale = next((v for v in (
            target.get("sq", 0), 1.25 * target.get("sa", 0),
            target.get("sz", 0) / 7,
            (target.get("sp", 0) + target.get("sv", 0)) / 7,
            target.get("sk", 0) / 2,
            target.get("vmc", 0), target.get("vvc", 0),
            target.get("spk", 0), target.get("svk", 0),
            4 * target.get("vvv", 0), 10 * target.get("vmp", 0),
        ) if v > 0), 1.)
        self.t = {k: v / self.scale if k in HEIGHT_KEYS else v
                  for k, v in target.items()}
        tail = np.array([.0001, .00025, .0006, .0014, .003, .006, .011, .018])
        ends = np.minimum(np.array([.5, 2, 7, 22]) / n, .49)
        if n <= 90:
            self.p = (np.arange(n) + .5) / n
            self.p[0], self.p[-1] = 0., 1.
        else:
            self.p = np.unique(np.r_[
                0., 1., np.linspace(.025, .975, 39), .1, .8,
                tail, 1 - tail, ends, 1 - ends,
                np.clip([target.get("smr1", 10) / 100,
                         target.get("smr2", 80) / 100], 0, 1)
            ])

        self.dp = np.diff(self.p)
        self.m = len(self.dp)
        # Integrate the piecewise-linear curve for the volumes. For small
        # rasters use the actual output sample positions for height moments.
        self.meanw = self.integral(1.)
        if n <= 16384:
            pp = (np.arange(n) + .5) / n
            pp[0], pp[-1] = 0., 1.
            self.qmat = sparse.csr_matrix(self.at(pp))
            self.qw = np.full(n, 1. / n)
            center = self.qw @ self.qmat
        else:
            nodes, weights = np.polynomial.legendre.leggauss(4)
            qp = self.p[:-1, None] + self.dp[:, None] * (nodes + 1) / 2
            self.qmat = self.at(qp.ravel())
            self.qw = (self.dp[:, None] * weights / 2).ravel()
            center = self.meanw
        self.step = ((np.arange(self.m + 1)[:, None] <= np.arange(self.m))
                     - np.cumsum(center)[None, :-1])
        eps = min(.01, .25 / n)
        ideal = special.ndtri(1 - np.clip(self.p, eps, 1 - eps))
        self.nom = np.maximum(-np.diff(ideal), .03 * self.dp)

        self.starts = np.linspace(0, .6, 121)
        self.sec = (self.at(self.starts) - self.at(self.starts + .4)) / .4
        u, w = np.polynomial.legendre.leggauss(32)
        design = self.at((self.starts[:, None] + .2 + .2 * u).ravel())
        design = design.reshape(len(self.starts), len(u), -1)
        avg = np.einsum("j,ijk->ik", w / 2, design)
        slope = np.einsum("j,ijk->ik", 7.5 * w * u, design)
        self.upper = avg - (self.starts + .2)[:, None] * slope
        self.lower = self.upper + slope

        self.v10 = self.integral(.1) - .1 * self.at(.1)
        self.v80 = self.integral(.8) - .8 * self.at(.8)
        self.o10 = self.integral(.1) - self.meanw + .9 * self.at(.1)
        self.o80 = self.integral(.8) - self.meanw + .2 * self.at(.8)
        eye = np.eye(self.m)
        self.reg = np.r_[.0025 * np.diff(eye, n=2, axis=0), .00065 * eye]
        self.need_core = bool(set(target) & {"sk", "spk", "svk", "smr1", "smr2"})

    def at(self, p):
        a = np.asarray(p)
        v = a.ravel()
        j = np.clip(np.searchsorted(self.p, v, side="right") - 1, 0, self.m - 1)
        f = np.clip((v - self.p[j]) / self.dp[j], 0, 1)
        out = np.zeros((len(v), self.m + 1))
        out[np.arange(len(v)), j] = 1 - f
        out[np.arange(len(v)), j + 1] = f
        return out.reshape(a.shape + (self.m + 1,))

    def integral(self, p):
        d = np.clip(p - self.p[:-1], 0, self.dp)
        b = .5 * d * (d / self.dp)
        return np.r_[d - b, 0.] + np.r_[0., b]

    def model(self, x, core, regularize):
        inc = self.nom * np.exp(x)
        y = self.step @ inc
        jmat = self.step * inc[None, :]
        yy = self.qmat @ y
        rr, gg = [], []

        def add(k, v, dv, floor, weight=1.):
            if k in self.t:
                factor = weight / max(abs(self.t[k]), floor)
                rr.append((v - self.t[k]) * factor)
                gg.append((dv @ jmat) * factor)

        sq = math.sqrt(max(self.qw @ (yy * yy), 1.e-20))
        dq = (self.qw * yy) @ self.qmat / sq
        add("sa", self.qw @ abs(yy), (self.qw * np.sign(yy)) @ self.qmat, .15)
        add("sq", sq, dq, .2, 1.3)
        for power, key in ((3, "ssk"), (4, "sku")):
            v = (self.qw @ yy**power) / sq**power
            g = power * ((self.qw * yy**(power - 1)) @ self.qmat /
                         sq**power - v * dq / sq)
            add(key, v, g, 1. if power == 3 else 3.)
        add("sp", y[0], self.at(0), .35, 1.2)
        add("sv", -y[-1], -self.at(1), .35, 1.2)
        add("sz", y[0] - y[-1], self.at(0) - self.at(1), .7, .9)
        for k, a in (("vmp", self.v10), ("vmc", self.v80 - self.v10),
                     ("vvc", self.o10 - self.o80), ("vvv", self.o80)):
            add(k, a @ y, a, .008)

        secs = self.sec @ y
        actual_core = int(np.argmin(secs))
        c = actual_core if core is None else core
        if self.need_core:
            au, al = self.upper[c], self.lower[c]
            top, bottom = au @ y, al @ y
            add("sk", top - bottom, au - al, .25, 1.3)

            def cross(level, a):
                p = float(np.interp(-level, -y, self.p))
                if p <= 0 or p >= 1:
                    return p, np.zeros_like(y)
                i = np.clip(np.searchsorted(self.p, p) - 1, 0, self.m - 1)
                slope = min(-1.e-16, (y[i+1] - y[i]) / self.dp[i])
                return p, (a - self.at(p)) / slope

            p, gp = cross(top, au)
            q, gq = cross(bottom, al)
            for k, a in (("smr1", au), ("smr2", al)):
                if k in self.t:
                    r = np.clip(self.t[k] / 100., 0., 1.)
                    b = self.at(r) - a
                    f = 1. / max(.10, 2. * min(r, 1 - r))
                    rr.append((b @ y) * f)
                    gg.append(b @ jmat * f)

            if p > 1.e-10:
                b = self.integral(p)
                v = 2 * (b @ y / p - top)
                g = 2 * (b / p - au) - v * gp / p
            else:
                v, g = 0., np.zeros_like(y)
            add("spk", v, g, .025)

            if q < 1 - 1.e-10:
                b = self.meanw - self.integral(q)
                v = 2 * (bottom - b @ y / (1 - q))
                g = 2 * (al - b / (1 - q)) + v * gq / (1 - q)
            else:
                v, g = 0., np.zeros_like(y)
            add("svk", v, g, .025)

            if regularize and core is not None:
                d = secs[c] - secs
                fac = 5. / np.sqrt(len(secs))
                rr.extend(fac * np.maximum(d, 0))
                gg.extend(fac * ((self.sec[c] - self.sec) @ jmat) * (d > 0)[:, None])
                a = self.at(self.starts[c]) + self.starts[c] * self.sec[c]
                for b in (au - a, al - a + self.sec[c]):
                    rr.append(.09 * (b @ y))
                    gg.append(.09 * (b @ jmat))

        if regularize:
            rr.extend(self.reg @ x)
            gg.extend(self.reg)
        return np.asarray(rr), np.asarray(gg), actual_core, y

    def fit(self):
        n = self.n
        if self.t.get("sq") == 0 or (self.t.get("sa") == 0 and "sq" not in self.t):
            return np.zeros(n)
        x0 = np.zeros(self.m)
        initial = self.model(x0, None, False)
        if not len(initial[0]):
            y = initial[3]
        else:
            best = [np.inf, x0, initial[3]]

            def solve(x, c, limit):
                last = [None, None]

                def call(v):
                    if last[0] is None or not np.array_equal(last[0], v):
                        last[:] = [v.copy(), self.model(v, c, True)]
                    return last[1]

                opt = optimize.least_squares(
                    lambda v: call(v)[0], x, jac=lambda v: call(v)[1],
                    bounds=(-8., 6.), max_nfev=limit, ftol=1.e-8,
                    xtol=1.e-8, gtol=2.e-7)
                r, _, i, y = self.model(opt.x, None, False)
                reg = self.reg @ opt.x
                score = r @ r + .23 * (reg @ reg)
                if score < best[0]:
                    best[:] = [score, opt.x, y]
                return opt.x, i

            _, c = solve(x0, None, 85)
            if self.need_core:
                tried = set()
                for c in (c, 18, 32, 46, 59, 72, 88, 104, 7, 116):
                    if c in tried:
                        continue
                    tried.add(c)
                    x, i = solve(.72 * best[1] + .28 * x0, c, 88)
                    if i not in tried and abs(i - c) > 2:
                        tried.add(i)
                        solve(x, i, 45)
                    if best[0] < 4.e-6:
                        break
                solve(best[1], None, 48)
            y = best[2]

        v = np.interp((np.arange(n) + .5) / n, self.p, y)
        v[0], v[-1] = y[0], y[-1]
        v -= v.mean()
        return (v[::-1] * self.scale).copy()


def describe_levels(levels):
    """Diagnostic estimates using the sampled material ratio curve."""
    sq = levels.std()
    out = dict(sa=np.mean(abs(levels)), sq=sq, sp=levels[-1],
               sv=-levels[0], sz=np.ptp(levels))
    if sq == 0:
        return out
    norm = levels / sq
    out.update(ssk=np.mean(norm**3), sku=np.mean(norm**4))
    n = len(levels)
    z = levels[::-1]
    p = (np.arange(n) + .5) / n
    p[0], p[-1] = 0., 1.
    sums = np.r_[0., np.cumsum(.5 * (z[1:] + z[:-1]) * np.diff(p))]

    def integ(q):
        j = np.clip(np.searchsorted(p, q, side="right") - 1, 0, n-2)
        zq = np.interp(q, p, z)
        return sums[j] + (q-p[j])*(zq+z[j])*.5, zq

    v10, h10 = integ(.1)
    v80, h80 = integ(.8)
    m10, m80 = v10-.1*h10, v80-.8*h80
    o10, o80 = v10+.9*h10-sums[-1], v80+.2*h80-sums[-1]
    out.update(vmp=m10, vmc=m80-m10, vvc=o10-o80, vvv=o80)

    starts = np.linspace(0., .6, 121)
    start = starts[np.argmin(np.interp(starts, p, z) -
                             np.interp(starts+.4, p, z))]
    u, w = np.polynomial.legendre.leggauss(32)
    zz = np.interp(start+.2+.2*u, p, z)
    slope = 7.5*np.dot(w*u, zz)
    top = np.dot(w*.5, zz) - (start+.2)*slope
    bot = top+slope
    a, b = np.interp([-top, -bot], -z, p)
    out.update(sk=top-bot, smr1=100*a, smr2=100*b,
               spk=2*(integ(a)[0]/a-top) if a > 0 else 0.,
               svk=2*(bot-(sums[-1]-integ(b)[0])/(1-b)) if b < 1 else 0.)
    return out


def rank_map(a, levels):
    ix = np.argsort(a.ravel(), kind="quicksort")
    z = np.empty(a.size, dtype=np.float64)
    z[ix] = levels
    return z.reshape(a.shape)


def wrap_angle(theta):
    return (theta + np.pi / 2) % np.pi - np.pi / 2


def basins(z, dx, prune, volumes, curvature):
    """Eight-neighbor catchments, merged in descending order of saddle height."""
    nr, nc = z.shape
    n = z.size
    ix = np.arange(n, dtype=np.int32).reshape(z.shape)
    ptr = ix.copy()
    slope = np.zeros(z.shape)
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))

    def views(di, dj):
        return (slice(max(0, -di), min(nr, nr - di)),
                slice(max(0, -dj), min(nc, nc - dj))), (
                slice(max(0, di), min(nr, nr + di)),
                slice(max(0, dj), min(nc, nc + dj)))

    for di, dj in directions:
        a, b = views(di, dj)
        grad = (z[b] - z[a]) * (.7071067811865476 if di and dj else 1.)
        ga, gb = slope[a], slope[b]
        ma, mb = grad > ga, -grad > gb
        np.copyto(ptr[a], ix[b], where=ma)
        np.copyto(ptr[b], ix[a], where=mb)
        np.copyto(ga, grad, where=ma)
        np.copyto(gb, -grad, where=mb)

    p = ptr.ravel()
    pk = np.flatnonzero(p == ix.ravel())
    root_lookup = np.empty(n, dtype=np.int32)
    root_lookup[pk] = np.arange(len(pk), dtype=np.int32)
    while True:
        pp = p[p]
        if np.array_equal(pp, p):
            break
        p = pp
    labels = root_lookup[p].reshape(z.shape)
    del ptr, p, pp, root_lookup, slope, ix

    m = len(pk)
    zf = z.ravel()
    height = zf[pk]
    codes, passes = [], []
    for di, dj in directions:
        a, b = views(di, dj)
        l, r = labels[a], labels[b]
        diff = l != r
        ll, rr = l[diff], r[diff]
        codes.append(np.minimum(ll, rr).astype(np.int64) * m + np.maximum(ll, rr))
        passes.append(np.minimum(z[a][diff], z[b][diff]))
    keys = np.concatenate(codes)
    saddles = np.concatenate(passes)
    del codes, passes
    if len(keys):
        si = np.argsort(keys)
        keys, saddles = keys[si], saddles[si]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        keys = keys[starts]
        saddles = np.maximum.reduceat(saddles, starts)
        l, r = keys // m, keys % m
    else:
        l = r = np.empty(0, dtype=np.int64)

    uf = list(range(m))
    higher = np.full(m, -1, dtype=np.int32)
    prominence = np.full(m, np.inf)
    hl = height.tolist()

    def find(a):
        while uf[a] != a:
            uf[a] = uf[uf[a]]
            a = uf[a]
        return a

    for k in np.argsort(-saddles):
        a, b = find(int(l[k])), find(int(r[k]))
        if a == b:
            continue
        if hl[a] < hl[b] or (hl[a] == hl[b] and a < b):
            a, b = b, a
        uf[b] = a
        higher[b] = a
        prominence[b] = hl[b] - saddles[k]

    alive = prominence >= prune
    count = int(alive.sum())
    keep = pk[alive]
    h = height[alive]
    top5 = float(np.sort(h)[-5:].mean()) if len(h) else 0.
    vol, curv = None, None

    if volumes:
        owner = np.arange(m, dtype=np.int32)
        for b in np.lexsort((-np.arange(m), -height)):
            if not alive[b] and higher[b] >= 0:
                owner[b] = owner[higher[b]]
        aa, bb = owner[l], owner[r]
        use = aa != bb
        base = np.full(m, zf.min())
        np.maximum.at(base, aa[use], saddles[use])
        np.maximum.at(base, bb[use], saddles[use])
        level = base[owner[labels]]
        vol = float(np.maximum(z - level, 0).sum() * dx**2 / max(1, count))

    if curvature:
        i, j = np.divmod(keep, nc)
        use = (i > 0) & (i < nr - 1) & (j > 0) & (j < nc - 1)
        i, j = i[use], j[use]
        if len(i):
            axial = z[i-1, j] + z[i+1, j] + z[i, j-1] + z[i, j+1]
            diag = z[i-1, j-1] + z[i-1, j+1] + z[i+1, j-1] + z[i+1, j+1]
            cross = (4 * z[i, j] - axial) / 2
            quad = (4 * z[i, j] + axial - 2 * diag) / 6
            curv = float(np.maximum(.78 * cross + .22 * quad, 0).mean()
                         * 1000 / dx**2)
        else:
            curv = 0.
    return count, top5, vol, curv


class Field:
    def __init__(self, shape, dx, levels, rng):
        self.shape, self.dx, self.levels, self.rng = shape, dx, levels, rng
        self.nr, self.nc = shape
        self.n = self.nr * self.nc
        self.sq = np.std(levels)
        self.workers = min(2, os.cpu_count() or 1)
        padding = 1.50 if self.n < 2400000 else 1.22
        self.pad = tuple(fft.next_fast_len(max(k, int(k * padding)), real=True)
                         for k in shape)
        self.crop = tuple(slice((p-k)//2, (p-k)//2 + k)
                          for p, k in zip(self.pad, shape))
        self.fy = fft.fftfreq(self.pad[0]).astype(np.float32)[:, None]
        self.fx = fft.rfftfreq(self.pad[1]).astype(np.float32)[None, :]
        self.fsq = self.fy**2 + self.fx**2
        self.seeds = []
        for k in range(3):
            w = rng.standard_normal(self.pad, dtype=np.float32)
            g = fft.rfft2(w, workers=self.workers)
            if k == 0:
                amp = np.abs(g) / math.sqrt(w.size)
                g /= np.maximum(amp, .08)**.53
            g[0, 0] = 0.
            self.seeds.append(g)
        self.cache = [{}, {}, {}]

    def configure(self, t, scale_free):
        self.t = t
        self.scale_free = scale_free
        self.angle = np.deg2rad(t.get("std", self.rng.uniform(0, 180)) % 180)
        self.sal = max(.3, t.get("sal", self.dx * min(self.shape) / 26) / self.dx)
        self.stratio = np.clip(t.get("str", .65), .001, 1.)
        self.long = self.sal / self.stratio
        cc, ss = abs(np.cos(self.angle)), abs(np.sin(self.angle))
        along = min(max(1, self.nc - 1) / max(cc, 1.e-6),
                    max(1, self.nr - 1) / max(ss, 1.e-6))
        self.linear = self.long > .505 * along
        self.long = min(self.long, (.86 if self.linear else .5) * along)
        self.angle_step = np.clip(3 * self.stratio, .083, .40)
        self.useacf = bool(set(t) & {"sal", "str", "std"})
        self.usehyb = bool(set(t) & {"sdq", "sdr"})
        self.usehill = bool(set(t) & {"spd", "sha", "spc", "shv", "s10z"})
        self.usedale = bool(set(t) & {"sda", "sdv", "s10z"})
        self.usefeat = self.usehill or self.usedale
        self.best = [np.inf, None, None, {}]
        self.area = self.n * self.dx**2
        self.prune = .05 * (self.levels[-1] - self.levels[0])
        self.acpad = tuple(fft.next_fast_len(2*k-1, real=True) for k in self.shape)

    def component(self, k, w, length=None, angle=0., band=0.):
        key = (w,) if length is None else (w, length, angle, band)
        cache = self.cache[k]
        if key in cache:
            return cache[key]
        if length is None:
            expo = (-(np.pi * w)**2) * self.fsq
        else:
            ca, sa = np.cos(angle), np.sin(angle)
            normal = ((np.pi * w) * (self.fy * ca - self.fx * sa))**2
            tangent = ((np.pi * length) * (self.fx * ca + self.fy * sa))**2
            expo = -(normal + tangent)
            if abs(band) > 1.e-7:
                expo += band * np.log1p(3 * (normal + self.stratio**2 * tangent))
        spec = np.exp(np.maximum(expo, -82.)) * self.seeds[k]
        a = fft.irfft2(spec, s=self.pad, workers=self.workers)[self.crop].copy()
        a -= a.mean(dtype=np.float64)
        a /= max(float(a.std()), 1.e-25)
        if len(cache) >= (6 if self.n <= 1500000 else 3):
            cache.pop(next(iter(cache)))
        cache[key] = a
        return a

    def first(self):
        m = min(self.shape)
        a = self.component(0, max(1.2, m / 95))
        b = self.component(0, max(2., m / 26))
        c = self.component(0, max(3., m / 8))
        d = self.component(1, max(1., m / 185))
        e = self.component(2, max(.55, m / 650))
        u = .69*a + .35*b + .18*c + .36*d + .14*e
        u -= u.mean(dtype=np.float64)
        u /= max(float(u.std()), 1.e-25)
        self.anchor = u
        self.z1 = rank_map(u, self.levels)
        return self.z1

    def generate(self, x):
        short, long, wm, am, wf, af, shared = np.exp(x[[0, 1, 3, 4, 5, 6, 8]])
        angle = self.angle + self.angle_step * x[2]
        a = self.component(0, short, long, angle, x[11])
        b = self.component(1, wm)
        c = self.component(2, wf)
        base = a + shared*self.anchor
        if abs(x[7]) + abs(x[9]) <= 1.e-7:
            u = base + am*b + af*c
        else:
            tone = np.tanh(base / np.sqrt(1 + shared**2))
            u = base + am*b*np.exp(x[7]*tone) + af*c*np.exp(x[9]*tone)
        return rank_map(u, self.levels)

    def spatial(self, z):
        work_shape = self.acpad if self.linear else self.shape
        f = fft.rfft2(z.astype(np.float32), s=work_shape, workers=self.workers)
        a = fft.irfft2(f.real**2 + f.imag**2, s=work_shape, workers=self.workers)
        a /= max(float(a[0, 0]), 1.e-24)

        def samples(r, phi):
            cy, cx = np.broadcast_arrays(r * np.sin(phi), r * np.cos(phi))
            coords = np.vstack((cy.ravel(), cx.ravel()))
            ac = ndimage.map_coordinates(a, coords, order=1, mode="grid-wrap",
                                         prefilter=False).reshape(cy.shape)
            if self.linear:
                ac = ac / np.maximum(.045, (1 - abs(cy) / self.nr) *
                                      (1 - abs(cx) / self.nc))
            return ac

        frac = .87 if self.linear else .5
        limy, limx = frac * self.nr, frac * self.nc

        def limits(phi):
            return np.minimum(limy / np.maximum(1.e-6, abs(np.sin(phi))),
                              limx / np.maximum(1.e-6, abs(np.cos(phi))))

        def cross(phi):
            cap = limits(phi)
            m = max(48, min(560, int(3 * np.sqrt(np.max(cap))) + 16))
            r = cap[:, None] * np.linspace(0., 1., m)[None, :]**1.55
            ac = samples(r, phi[:, None])
            hit = ac <= .2
            j = np.maximum(1, hit.argmax(axis=1))
            i = np.arange(len(phi))
            ca, cb = ac[i, j-1], ac[i, j]
            t = np.clip((ca - .2) / np.maximum(1.e-8, ca - cb), 0., 1.)
            return np.where(hit.any(axis=1), r[i, j-1] + t*(r[i, j] - r[i, j-1]), cap)

        phi = np.arange(180) * np.pi / 180
        rad = cross(phi)
        smallangle, bigangle = phi[rad.argmin()], phi[rad.argmax()]
        d = np.linspace(-1.6, 1.6, 41) * np.pi / 180
        sr = float(min(rad.min(), cross(smallangle + d).min()))
        br = float(max(rad.max(), cross(bigangle + d).max()))
        r0 = min(max(1., .73 * self.long), .84 * float(limits(self.angle)))

        def ridge(theta):
            cap = limits(theta)
            return (.72*samples(np.minimum(r0, cap), theta) +
                    .28*samples(np.minimum(.58*r0, cap), theta))

        ang0 = phi[np.argmax(ridge(phi))]
        fine = ang0 + d
        arv = ridge(fine)
        k = int(arv.argmax())
        direction = fine[k]
        if 0 < k < len(d) - 1:
            qa, qb, qc = arv[k-1:k+2]
            den = qa - 2*qb + qc
            if den < -1.e-9:
                direction += np.clip(.5*(qa-qc)/den, -.75, .75) * (d[1]-d[0])
        s_ac = float(samples(np.minimum(self.sal, limits(phi)), phi).min())
        l_ac = float(samples(min(self.long, float(limits(direction))), direction))
        return sr, br, direction, s_ac, l_ac

    def score(self, x, full, exact_map=None):
        if time.monotonic() > self.deadline:
            raise TimeoutError
        z = self.generate(x) if exact_map is None else exact_map
        amp = np.exp(x[10]) if self.scale_free else 1.
        r, measured = [], {}
        t = self.t

        def logerr(key, value, weight, floor):
            measured[key] = float(value)
            want = t.get(key)
            if want is not None:
                if want > 0:
                    r.append(weight * np.log((max(0., value) + floor) / (want + floor)))
                else:
                    r.append(weight * value / floor)

        if self.useacf:
            sal, lon, lay, sac, lac = self.spatial(z)
            logerr("sal", sal*self.dx, 3.8, .07*self.dx)
            logerr("str", min(1., sal/max(lon, sal)), 3.5, .0015)
            measured["std"] = float(np.rad2deg(lay) % 180)
            if "std" in t:
                err = wrap_angle(lay-self.angle)
                r.append(err * (5. if self.stratio < .7 else 1.5) /
                         np.clip(.45 + .5*self.stratio, .45, .95))
            if "sal" in t:
                r.append(.66*(sac - .2))
            if "str" in t and "sal" in t and self.stratio < .9:
                r.append(.42*(lac - .2))

        if self.usehyb:
            gx = np.gradient(z, self.dx, axis=1) if self.nc > 1 else 0.
            gy = np.gradient(z, self.dx, axis=0) if self.nr > 1 else 0.
            g2 = (gx*gx + gy*gy) * amp**2
            logerr("sdq", np.sqrt(np.mean(g2)), 4.1, .00008)
            logerr("sdr", 100 * np.mean(g2 / (np.sqrt(1+g2)+1)), 1.95, .00004)

        if full and self.usefeat:
            h5 = d5 = 0.
            if self.usehill:
                nh, h5, hv, pc = basins(z, self.dx, self.prune,
                                         "shv" in t, "spc" in t)
                logerr("spd", 1.e6*nh/self.area, 2., .3)
                logerr("sha", self.area/max(nh, 1),
                       1.35 if "spd" in t else 2.1, self.dx**2)
                if pc is not None:
                    logerr("spc", amp*pc, 1.7, .05)
                if hv is not None:
                    logerr("shv", amp*hv, 1.55, .04)
            if self.usedale:
                nd, d5, dv, _ = basins(-z, self.dx, self.prune, "sdv" in t, False)
                logerr("sda", self.area/max(nd, 1), 2.15, self.dx**2)
                if dv is not None:
                    logerr("sdv", amp*dv, 1.55, .04)
            if "s10z" in t:
                logerr("s10z", amp*(h5+d5), 2.5, 1.e-6)

        corr = float(np.dot(self.z1.ravel(), z.ravel()) /
                     max(self.n * self.sq**2, 1.e-300))
        measured["correlation"] = corr
        r.extend((.53*max(0., .70-corr), .70*max(0., .50-corr),
                  .009*x[7], .009*x[9], .003*x[4], .003*x[6],
                  .010*x[11], .0005*x[10]))
        r = np.asarray(r)
        if full:
            self.last = measured
            merit = r @ r
            if merit < self.best[0]:
                self.best = [merit, np.array(x, copy=True), z, measured]
        return r

    def start(self):
        scale = max(float(self.sq), 1.e-12)
        q = self.t.get("sdq", np.sqrt(max(0., self.t.get("sdr", 0))/50))
        if q <= 0:
            q = scale / max(self.dx, self.sal*self.dx*.7)
        density = self.t.get("spd", 0) / 1.e6
        if density <= 0:
            density = 1 / max(self.dx**2, self.t.get("sha",
                            self.t.get("sda", (2*self.sal*self.dx)**2)))
        spacing = 1. / np.sqrt(density) / self.dx
        m = min(self.shape)
        s = np.clip(self.sal / 1.70, .5, max(1, m*.65))
        l = np.clip(self.long / 1.70, .5, max(1, max(self.shape)*.7))
        if "sal" not in self.t and "str" not in self.t:
            s = np.clip(spacing*.52, .65, max(1., m*.25))
            l = s * 1.35
        w = np.clip(.20*spacing, .8, max(1.4, m*.13))
        f = np.clip(.35*w, .58, max(1.1, m*.035))
        amp = 1.
        if self.scale_free:
            if self.t.get("s10z", 0) > 0:
                amp = self.t["s10z"] / max(1.e-12, .9*np.ptp(self.levels))
            elif self.usehyb:
                amp = q * self.dx * max(s, 1.) / scale
            amp = np.clip(amp, np.exp(-12.), np.exp(12.))
        b = np.clip(.62*q*f*self.dx/(amp*scale), .025, 1.3)
        anchor = .48 if self.stratio < .22 else .65
        x = np.array([np.log(s), np.log(l), 0., np.log(w), np.log(.29),
                      np.log(f), np.log(b), 0., np.log(anchor), 0.,
                      np.log(amp), 0.])
        top = max(self.shape)
        self.lo = np.array([np.log(.33), np.log(.33), -np.pi/self.angle_step,
                            np.log(.38), -6.4, np.log(.28), -6.4, -1.8,
                            -5.0, -1.8, -12., -1.3])
        self.hi = np.array([np.log(max(1., top*.88)), np.log(max(1., top*1.5)),
                            np.pi/self.angle_step, np.log(max(1.2, m*.38)), 1.5,
                            np.log(max(1., m*.23)), 1.4, 1.8, 1.85, 1.8, 12., 2.8])
        return np.clip(x, self.lo, self.hi)

    def search(self, x, full, inds, rounds, radius, fine=False):
        """Damped least squares with finite-difference and secant updates."""
        x = np.clip(x, self.lo, self.hi)
        f = self.score(x, full)
        merit = f @ f
        inds = np.asarray(inds, dtype=int)
        jmat = None
        damping = .035
        failures = 0
        for it in range(rounds):
            if merit < 2.e-5 or not len(inds):
                break
            if jmat is None or it % (3 if full else 2) == 0:
                cols = []
                for k in inds:
                    step = min(.095, .27*radius + .025) if full else .045
                    if k == 2:
                        step = .045
                    if fine:
                        step *= .48
                    if x[k]+step > self.hi[k]:
                        step = -step
                    xh = x.copy()
                    xh[k] += step
                    fh = self.score(xh, full)
                    if fine and self.lo[k] <= x[k]-step <= self.hi[k]:
                        xh[k] = x[k] - step
                        fl = self.score(xh, full)
                        cols.append((fh - fl) / (2*step))
                    else:
                        cols.append((fh - f) / step)
                jmat = np.array(cols).T

            gj = jmat.T @ f
            h = jmat.T @ jmat
            dn = np.maximum(.028, np.diag(h))
            improved = False
            for _ in range(4):
                step = np.linalg.solve(h + np.diag(damping*dn + .001), -gj)
                step *= min(1., radius / max(1.e-9, np.max(abs(step))))
                if np.linalg.norm(step) < .0025:
                    break
                xt = x.copy()
                xt[inds] += step
                xt = np.clip(xt, self.lo, self.hi)
                d = (xt-x)[inds]
                if np.linalg.norm(d) < .0015:
                    break
                ft = self.score(xt, full)
                mt = ft @ ft
                if mt < merit - 1.e-7:
                    delta = ft - f - jmat @ d
                    jmat += .8*np.outer(delta, d) / max(1.e-12, d @ d)
                    x, f, merit = xt, ft, mt
                    damping = max(.006, damping*.56)
                    radius = min(.87, radius*1.12)
                    improved = True
                    break
                damping *= 3.
                radius = max(.045, .78*radius)
            if improved:
                failures = 0
            else:
                failures += 1
                jmat = None
                damping = .05
                if failures >= (3 if full else 2):
                    break
        return x, merit

    def tail_polish(self):
        want = self.t.get("s10z", 0.)
        if want <= 0:
            return
        for frac in (.0015, .006, .018):
            current = self.best[3].get("s10z", 0.)
            if abs(current-want) < .0016*want:
                break
            z = self.best[2]
            x = self.best[1]
            count = int(frac*self.n)
            if count < 12:
                continue
            low, high = self.levels[count], self.levels[-count-1]
            lo, hi = z < low, z > high
            if not (lo.any() and hi.any()):
                continue
            width = 2*int(np.clip(round(np.exp(x[3])), 2, 15)) + 1
            near_low = ndimage.minimum_filter(z, size=width)[lo] - low
            near_hi = ndimage.maximum_filter(z, size=width)[hi] - high
            llog = np.log(np.maximum(1.e-3, near_low / (self.levels[0]-low)))
            hlog = np.log(np.maximum(1.e-3, near_hi / (self.levels[-1]-high)))
            lz, hz = z[lo], z[hi]
            sl, sh = len(lz), len(hz)
            lvals, hvals = self.levels[:sl], self.levels[-sh:]
            limit = .036*self.sq*np.sqrt(self.n)

            def attempt(pl, ph):
                lv, hv = np.empty(sl), np.empty(sh)
                lv[np.argsort((lz-low)*np.exp(pl*llog))] = lvals
                hv[np.argsort((hz-high)*np.exp(ph*hlog))] = hvals
                if np.dot(lv-lz, lv-lz) + np.dot(hv-hz, hv-hz) > limit**2:
                    return None
                candidate = z.copy()
                candidate[lo], candidate[hi] = lv, hv
                self.score(x, True, candidate)
                return self.last["s10z"]

            powers = (-.2, -.45, -.78) if current < want else (.18, .50, 1.2)
            prev, last_h = 0., current
            for power in powers:
                h = attempt(power, power)
                if h is None:
                    continue
                if (h-want)*(last_h-want) < 0.:
                    a, b = prev, power
                    ha, hb = last_h, h
                    for _ in range(4):
                        p = a+(b-a)*np.clip((want-ha)/(hb-ha), .15, .85)
                        h2 = attempt(p, p)
                        if h2 is None or abs(h2-want) < .0016*want:
                            break
                        if (h2-want)*(ha-want) > 0.:
                            a, ha = p, h2
                        else:
                            b, hb = p, h2
                    break
                prev, last_h = power, h
            if abs(self.best[3]["s10z"]-want) > .004*want:
                attempt(powers[1], 0.)
                attempt(0., powers[1])

    def second(self, deadline):
        if not (self.useacf or self.usehyb or self.usefeat):
            return self.z1
        self.deadline = deadline
        x = self.start()
        try:
            self.score(x, True, self.z1)
            self.score(x, True)
            indices = [8]
            if self.useacf:
                indices.extend([0, 1, 2])
            if self.usehyb or self.useacf:
                indices.extend([4, 6])
            if self.usehyb and not self.useacf:
                indices.extend([3, 5])
            if self.usehyb and self.scale_free:
                indices.append(10)
            if self.useacf or self.usehyb:
                x, _ = self.search(x, False, indices, 15, .56)
            self.score(x, True)
            if self.usefeat:
                trials = []
                for shift in ((-.46, .22, -.1, .15), (.50, .18, -.3, -.15),
                              (-.27, -.33, .18, .18), (.25, .5, -.45, -.24),
                              (.05, -.08, .04, .0)):
                    y = x.copy()
                    y[[3, 4, 6, 8]] += shift
                    y = np.clip(y, self.lo, self.hi)
                    f = self.score(y, True)
                    trials.append((f@f, y))
                fullinds = list(range(11 if self.scale_free else 10))
                if not self.useacf:
                    fullinds.remove(2)
                self.search(self.best[1], True, fullinds, 24, .56)
                if self.best[0] > .003:
                    y = min(trials, key=lambda v: v[0])[1].copy()
                    y[[3, 5, 7, 9]] += (.32, -.26, .14, -.24)
                    self.search(y, True, fullinds, 17, .55)
                if self.best[0] > .004:
                    y = self.best[1].copy()
                    y[[1, 3, 4, 5, 6, 7, 8, 9]] += (
                        .20, -.21, -.13, .18, .12, -.30, .22, .38)
                    self.search(y, True, fullinds, 17, .43)
                if self.best[0] > .009 and self.useacf:
                    fullinds.append(11)
                    for band in (.55, -.5, 1.25):
                        y = self.best[1].copy()
                        y[11] = band
                        self.search(y, True, fullinds, 16, .48)
                        if self.best[0] < .004:
                            break
                if self.best[0] > .001:
                    self.search(self.best[1], True, fullinds, 14, .20, fine=True)
                self.tail_polish()
            elif self.best[0] > .00008:
                fullinds = sorted(set(indices + [3, 5]))
                self.search(self.best[1], True, fullinds, 20, .40)
                if self.best[0] > .007 and self.useacf:
                    self.search(self.best[1], True, fullinds + [11], 20, .5)
        except TimeoutError:
            pass
        if self.best[2] is None:
            return self.z1
        if self.scale_free:
            return self.best[2] * np.exp(self.best[1][10])
        return self.best[2]


def main():
    start = time.monotonic()
    with open(sys.argv[1], "r") as f:
        inp = json.load(f)
    output = sys.argv[2]
    os.makedirs(output, exist_ok=True)
    rows, cols = int(inp["rows"]), int(inp["cols"])
    dx = float(inp["dx_um"])
    if rows < 1 or cols < 1 or not np.isfinite(dx) or dx <= 0:
        raise ValueError("The grid must have positive dimensions and spacing.")
    n = rows * cols
    p1 = read_params(inp.get("stage1_params", {}))
    p2 = read_params(inp.get("stage2_params", {}))
    levels = Quantiles(n, p1).fit() if n > 1 else np.zeros(1)
    rng = np.random.default_rng()

    field = None
    if n < 9 or levels[-1] == levels[0]:
        z1 = rng.permutation(levels).reshape(rows, cols)
    else:
        field = Field((rows, cols), dx, levels, rng)
        z1 = field.first()
    np.savetxt(os.path.join(output, "stage1.csv"), z1, delimiter=",", fmt="%.10g")

    z2 = z1
    if field is not None and p2:
        scale_free = not bool(p1.keys() & HEIGHT_KEYS)
        field.configure(p2, scale_free)
        deadline = start + max(40., 564. - 4. * n / 1.e6)
        z2 = field.second(deadline)
    np.savetxt(os.path.join(output, "stage2.csv"), z2, delimiter=",", fmt="%.10g")
    print("Stage 1 estimates:", {k: round(float(v), 7)
                                 for k, v in describe_levels(levels).items()})
    if field is not None and p2:
        print("Stage 2 estimates:", {k: round(v, 7) for k, v in field.best[3].items()})
        print("Stage 2 objective:", field.best[0])


if __name__ == "__main__":
    main()
```