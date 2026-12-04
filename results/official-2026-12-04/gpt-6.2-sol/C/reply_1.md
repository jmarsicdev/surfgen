```python
import os
import sys
import json
import time
import math

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy import fft, ndimage, optimize, special


def read_params(d):
    out = {}
    for k, v in d.items():
        try:
            v = float(v)
            if np.isfinite(v):
                out[k.lower()] = v
        except (ValueError, TypeError):
            pass
    return out


class Quantiles:
    """Fit a descending, piecewise linear material ratio curve."""

    def __init__(self, n, target):
        self.n = n
        self.scale = next((v for v in (
            target.get("sq", 0), 1.25 * target.get("sa", 0),
            target.get("sz", 0) / 7,
            (target.get("sp", 0) + target.get("sv", 0)) / 7,
            target.get("sk", 0) / 2
        ) if v > 0), 1.0)
        unitless = {"ssk", "sku", "smr1", "smr2"}
        self.t = {k: v if k in unitless else v / self.scale
                  for k, v in target.items()}
        self.p = np.unique(np.r_[
            0, 1, np.linspace(.025, .975, 39), .1, .8,
            [.0001, .00025, .0006, .0014, .003, .006, .011, .018],
            1 - np.array([.0001, .00025, .0006, .0014, .003, .006, .011, .018]),
            np.clip(np.array([.5, 2, 7, 22]) / n, 0, .49),
            1 - np.clip(np.array([.5, 2, 7, 22]) / n, 0, .49),
            np.clip([target.get("smr1", 10) / 100,
                     target.get("smr2", 80) / 100], 0, 1)
        ])
        self.dp = np.diff(self.p)
        self.m = len(self.dp)
        nodes, weights = np.polynomial.legendre.leggauss(4)
        qp = self.p[:-1, None] + self.dp[:, None] * (nodes + 1) / 2
        self.qmat = self.at(qp.ravel())
        self.qw = (self.dp[:, None] * weights / 2).ravel()
        self.meanw = self.qw @ self.qmat
        self.step = ((np.arange(self.m + 1)[:, None] <= np.arange(self.m))
                     - np.cumsum(self.meanw)[None, :-1])
        eps = min(.01, .25 / n)
        ideal = special.ndtri(1 - np.clip(self.p, eps, 1 - eps))
        self.nom = np.maximum(-np.diff(ideal), .03 * self.dp)
        self.starts = np.linspace(0, .6, 121)
        self.sec = (self.at(self.starts) - self.at(self.starts + .4)) / .4
        # The secant selects the core window; use the least-squares line
        # within that window to extrapolate the two core boundaries.
        u, w = np.polynomial.legendre.leggauss(32)
        design = self.at((self.starts[:, None] + .2 + .2 * u).ravel())
        design = design.reshape(len(self.starts), len(u), -1)
        avg = np.einsum("j,ijk->ik", w / 2, design)
        slope = np.einsum("j,ijk->ik", 7.5 * w * u, design)
        self.upper = avg - (self.starts + .2)[:, None] * slope
        self.lower = self.upper + slope
        self.v10 = self.integral(.1) - .1 * self.at(.1)
        self.v80 = self.integral(.8) - .8 * self.at(.8)
        self.o10 = (self.meanw - self.integral(.1)) * -1 + .9 * self.at(.1)
        self.o80 = (self.meanw - self.integral(.8)) * -1 + .2 * self.at(.8)
        self.eye = np.eye(self.m)
        self.reg = np.r_[.0025 * np.diff(self.eye, n=2, axis=0), .00065 * self.eye]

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
        J = self.step * inc[None, :]
        yy = self.qmat @ y
        rr = []
        gg = []

        def add(k, v, dv, floor, weight=1.):
            if k in self.t:
                factor = weight / max(abs(self.t[k]), floor)
                rr.append((v - self.t[k]) * factor)
                gg.append((dv @ J) * factor)

        m2 = self.qw @ (yy * yy)
        sq = math.sqrt(max(m2, 1.e-20))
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

        if any(k in self.t for k in ("sk", "spk", "svk", "smr1", "smr2")):
            au, al = self.upper[c], self.lower[c]
            top, bottom = au @ y, al @ y
            add("sk", top - bottom, au - al, .25, 1.3)

            def cross(level, a):
                p = float(np.interp(-level, -y, self.p))
                if p <= 0 or p >= 1:
                    return p, np.zeros_like(y)
                i = np.clip(np.searchsorted(self.p, p) - 1, 0, self.m - 1)
                return p, (a - self.at(p)) * (self.dp[i] / (y[i + 1] - y[i]))

            p, gp = cross(top, au)
            q, gq = cross(bottom, al)

            # Residuals for the intersections are continuous even if a
            # trial line does not intersect the sampled height range.
            for k, a in (("smr1", au), ("smr2", al)):
                if k in self.t:
                    r = np.clip(self.t[k] / 100., 0., 1.)
                    b = self.at(r) - a
                    f = 1. / max(.10, 2.0 * min(r, 1 - r))
                    rr.append((b @ y) * f)
                    gg.append(b @ J * f)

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
                # Enforce a minimum near the chosen core window, so that
                # optimization need not differentiate an argmin.
                fac = 5.0 / np.sqrt(len(secs))
                rr.extend(fac * np.maximum(d, 0))
                gg.extend(fac * ((self.sec[c] - self.sec) @ J) * (d > 0)[:, None])
                # Small penalty for disagreement with secant extrapolation.
                a = self.at(self.starts[c]) + self.starts[c] * self.sec[c]
                for b in (au - a, al - a + self.sec[c]):
                    rr.append(.09 * (b @ y))
                    gg.append(.09 * (b @ J))

        if regularize:
            rr.extend(self.reg @ x)
            gg.extend(self.reg)
        return np.asarray(rr), np.asarray(gg), actual_core, y

    def fit(self):
        n = self.n
        if self.t.get("sq") == 0 or (self.t.get("sa") == 0 and "sq" not in self.t):
            return np.zeros(n)
        x0 = np.zeros(self.m)
        if not len(self.model(x0, None, False)[0]):
            y = self.model(x0, None, False)[3]
        else:
            best = [np.inf, x0, self.model(x0, None, False)[3]]
            need_core = any(k in self.t for k in ("sk", "spk", "svk", "smr1", "smr2"))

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

            x, c = solve(x0, None, 85)
            if need_core:
                candidates = [c, 18, 32, 46, 59, 72, 88, 104, 7, 116]
                tried = set()
                for c in candidates:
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
        if n >= 2:
            v[0], v[-1] = y[0], y[-1]
        v -= v.mean()
        return (v[::-1] * self.scale).astype(np.float64)


def rank_map(a, levels):
    ix = np.argsort(a.ravel(), kind="quicksort")
    z = np.empty(a.size, dtype=np.float64)
    z[ix] = levels
    return z.reshape(a.shape)


def wrap_angle(x):
    return (x + np.pi / 2) % np.pi - np.pi / 2


def basins(z, dx, prune, volumes, curvature):
    """Eight-neighbor catchments, joined at the highest available pass."""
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
    if len(keys):
        si = np.argsort(keys)
        keys, saddles = keys[si], saddles[si]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        keys = keys[starts]
        saddles = np.maximum.reduceat(saddles, starts)
        l, r = keys // m, keys % m
    else:
        l = r = np.empty(0, dtype=np.int64)

    # Persistence pairing. A component's representative is always its
    # highest summit, and the joining pass sets the lower summit's depth.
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
        # Resolve only pruned peaks to an ancestor that survives.
        for b in np.lexsort((-np.arange(m), -height)):
            if not alive[b] and higher[b] >= 0:
                owner[b] = owner[higher[b]]
        aa, bb = owner[l], owner[r]
        use = aa != bb
        base = np.full(m, zf.min())
        np.maximum.at(base, aa[use], saddles[use])
        np.maximum.at(base, bb[use], saddles[use])
        lev = base[owner[labels]]
        vol = float(np.maximum(z - lev, 0).sum() * dx * dx / max(1, count))
    if curvature:
        i, j = np.divmod(keep, nc)
        use = (i > 0) & (i < nr - 1) & (j > 0) & (j < nc - 1)
        i, j = i[use], j[use]
        if len(i):
            axial = z[i-1, j] + z[i+1, j] + z[i, j-1] + z[i, j+1]
            diag = z[i-1, j-1] + z[i+1, j+1] + z[i-1, j+1] + z[i+1, j-1]
            cross = (4 * z[i, j] - axial) / 2
            quad = (4 * z[i, j] + axial - 2 * diag) / 6
            curv = float(np.maximum(.78 * cross + .22 * quad, 0).mean()
                         * 1000 / (dx * dx))
        else:
            curv = 0.
    return count, top5, vol, curv


class Field:
    def __init__(self, shape, dx, t, levels, rng):
        self.shape, self.dx, self.t, self.levels = shape, dx, t, levels
        self.nr, self.nc = shape
        self.n = self.nr * self.nc
        self.rng = rng
        self.workers = min(2, os.cpu_count() or 1)
        padding = 1.50 if self.n < 2400000 else 1.22
        self.pad = tuple(fft.next_fast_len(max(k, int(k * padding)), real=True)
                         for k in shape)
        self.crop = tuple(slice((p-k)//2, (p-k)//2 + k)
                          for p, k in zip(self.pad, shape))
        fy = fft.fftfreq(self.pad[0]).astype(np.float32)[:, None]
        fx = fft.rfftfreq(self.pad[1]).astype(np.float32)[None, :]
        self.fy, self.fx = fy, fx
        self.fsq = fy * fy + fx * fx
        self.seeds = []
        for k in range(3):
            w = rng.standard_normal(self.pad, dtype=np.float32)
            g = fft.rfft2(w, workers=self.workers)
            if k == 0:
                # Moderately flatten the random periodogram, retaining
                # phase variation and avoiding a few dominant low modes.
                amp = np.abs(g) / math.sqrt(w.size)
                g /= np.maximum(amp, .08)**.53
            g[0, 0] = 0.
            self.seeds.append(g)
        self.cache = [{}, {}, {}]

        self.angle = np.deg2rad(t.get("std", rng.uniform(0, 180)) % 180)
        self.sal = max(.3, t.get("sal", dx * min(shape) / 26) / dx)
        self.stratio = np.clip(t.get("str", .65), .001, 1.)
        self.long = self.sal / self.stratio
        cc, ss = abs(np.cos(self.angle)), abs(np.sin(self.angle))
        along = min((self.nc - 1) / max(cc, 1.e-6),
                    (self.nr - 1) / max(ss, 1.e-6))
        self.linear = self.long > .505 * along
        self.long = min(self.long, .86 * along if self.linear else .5 * along)
        self.angle_step = np.clip(3 * self.stratio, .083, .40)
        self.fkeys = {"spd", "spc", "s10z", "sda", "sha", "sdv", "shv"}
        self.useacf = bool(set(t) & {"sal", "str", "std"})
        self.usehyb = bool(set(t) & {"sdq", "sdr"})
        self.usefeat = bool(set(t) & self.fkeys)
        self.usehill = bool(set(t) & {"spd", "sha", "spc", "shv", "s10z"})
        self.usedale = bool(set(t) & {"sda", "sdv", "s10z"})
        self.best = [np.inf, None, None, {}]
        self.area = self.n * dx * dx
        self.prune = .05 * (levels[-1] - levels[0])
        self.acpad = tuple(fft.next_fast_len(2*k-1, real=True) for k in shape)
        self.deadline = np.inf

    def component(self, k, w, length=None, angle=0.):
        key = (w,) if length is None else (w, length, angle)
        cache = self.cache[k]
        if key in cache:
            return cache[key]
        if length is None:
            expo = (-(np.pi * w)**2) * self.fsq
        else:
            ca, sa = np.cos(angle), np.sin(angle)
            normal = (np.pi * w) * (self.fy * ca - self.fx * sa)
            tangent = (np.pi * length) * (self.fx * ca + self.fy * sa)
            expo = -(normal * normal + tangent * tangent)
        spec = np.exp(np.maximum(expo, -82.)) * self.seeds[k]
        a = fft.irfft2(spec, s=self.pad, workers=self.workers)[self.crop].copy()
        a -= a.mean(dtype=np.float64)
        a /= max(float(a.std()), 1.e-25)
        if len(cache) >= (5 if self.n <= 1500000 else 3):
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
        return rank_map(.69*a + .35*b + .18*c + .36*d + .14*e, self.levels)

    def generate(self, x):
        short, long, wm, am, wf, af = np.exp(x[[0, 1, 3, 4, 5, 6]])
        angle = self.angle + self.angle_step * x[2]
        a = self.component(0, short, long, angle)
        b = self.component(1, wm)
        c = self.component(2, wf)
        if abs(x[7]) > 1.e-7:
            env = np.exp(x[7] * np.tanh(a))
            u = a + env * (am*b + af*c)
        else:
            u = a + am*b + af*c
        return rank_map(u, self.levels)

    def spatial(self, z):
        if self.linear:
            f = fft.rfft2(z.astype(np.float32), self.acpad, workers=self.workers)
        else:
            f = fft.rfft2(z.astype(np.float32), workers=self.workers)
        a = fft.irfft2(f.real**2 + f.imag**2,
                       s=self.acpad if self.linear else z.shape,
                       workers=self.workers)
        a /= max(float(a[0, 0]), 1.e-24)

        def samples(r, phi):
            cy = r * np.sin(phi)
            cx = r * np.cos(phi)
            ac = ndimage.map_coordinates(a, np.array(np.broadcast_arrays(cy, cx)),
                                         order=1, mode="grid-wrap", prefilter=False)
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
            # Fine near the origin, progressively coarser at large lags.
            m = max(48, min(560, int(3 * np.sqrt(np.max(cap))) + 16))
            fracr = np.linspace(0., 1., m)**1.55
            r = cap[:, None] * fracr[None, :]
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

        # Locate the axial ridge at a radius safely inside the ACF window.
        r0 = min(max(1., .73 * self.long), .84 * float(limits(self.angle)))
        ring = samples(np.minimum(r0, limits(phi)), phi)
        ang0 = phi[np.argmax(ring)]
        fine = ang0 + d
        arv = samples(np.minimum(r0, limits(fine)), fine)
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
        r = []
        measured = {}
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
            logerr("sal", sal*self.dx, 3.6, .07*self.dx)
            logerr("str", min(1., sal/max(lon, sal)), 3.3, .0015)
            measured["std"] = np.rad2deg(lay) % 180
            if "std" in t:
                err = wrap_angle(lay-self.angle)
                r.append(err * (2.1 if self.stratio < .7 else .9) /
                         np.clip(.45 + .5*self.stratio, .45, .95))
            if "sal" in t:
                r.append(.9*(sac - .2))
            if "str" in t and "sal" in t and self.stratio < .9:
                r.append(.6*(lac - .2))

        if self.usehyb:
            if self.nc > 1:
                gx = np.gradient(z, self.dx, axis=1)
            else:
                gx = np.zeros_like(z)
            if self.nr > 1:
                gy = np.gradient(z, self.dx, axis=0)
            else:
                gy = np.zeros_like(z)
            g2 = gx*gx + gy*gy
            logerr("sdq", np.sqrt(g2.mean()), 4.1, .00008)
            logerr("sdr", 100 * np.mean(g2 / (np.sqrt(1+g2)+1)), 1.95, .00004)

        if full and self.usefeat:
            h5 = d5 = 0.
            if self.usehill:
                nh, h5, hv, pc = basins(z, self.dx, self.prune,
                                         "shv" in t, "spc" in t)
                logerr("spd", 1.e6*nh/self.area, 1.95, .3)
                logerr("sha", self.area/max(nh, 1),
                       1.35 if "spd" in t else 2.1, self.dx**2)
                if pc is not None:
                    logerr("spc", pc, 1.4, .05)
                if hv is not None:
                    logerr("shv", hv, 1.18, .04)
            if self.usedale:
                nd, d5, dv, _ = basins(-z, self.dx, self.prune, "sdv" in t, False)
                logerr("sda", self.area/max(nd, 1), 2.15, self.dx**2)
                if dv is not None:
                    logerr("sdv", dv, 1.18, .04)
            if "s10z" in t:
                logerr("s10z", h5+d5, 2.5, 1.e-6)

        # Make non-identifiable degrees of freedom weakly regular.
        r.extend((.018*x[7], .004*x[4], .004*x[6]))
        r = np.array(r)
        if full:
            merit = r @ r
            if merit < self.best[0]:
                self.best = [merit, np.array(x, copy=True), z, measured]
        return r

    def start(self):
        scale = max(float(np.std(self.levels)), 1.e-12)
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
        a = .36
        b = np.clip(.62*q*f*self.dx/scale, .025, 1.3)
        x = np.array([np.log(s), np.log(l), 0., np.log(w), np.log(a),
                      np.log(f), np.log(b), 0.])
        top = max(self.shape)
        lo = np.array([np.log(.33), np.log(.33), -np.pi/self.angle_step,
                       np.log(.38), -5.7, np.log(.28), -6.2, -1.65])
        hi = np.array([np.log(max(1., top*.88)), np.log(max(1., top*1.4)),
                       np.pi/self.angle_step, np.log(max(1.2, m*.38)), 1.5,
                       np.log(max(1., m*.23)), 1.3, 1.65])
        self.lo, self.hi = lo, hi
        return np.clip(x, lo, hi)

    def search(self, x, full, inds, rounds, radius):
        """Damped local least squares with finite differences and secant updates."""
        x = np.clip(x, self.lo, self.hi)
        f = self.score(x, full)
        merit = f @ f
        inds = np.asarray(inds, dtype=int)
        jmat = None
        damping = .035
        failures = 0
        for it in range(rounds):
            if merit < 2.0e-5 or not len(inds):
                break
            if jmat is None or it % (3 if full else 2) == 0:
                cols = []
                for k in inds:
                    step = (.080 if full else .045) if k != 2 else .075
                    if x[k]+step > self.hi[k]:
                        step = -step
                    xh = x.copy()
                    xh[k] += step
                    fh = self.score(xh, full)
                    cols.append((fh - f) / step)
                jmat = np.array(cols).T
            gj = jmat.T @ f
            h = jmat.T @ jmat
            dn = np.maximum(.028, np.diag(h))
            improved = False
            for tries in range(4):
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
                damping *= 3.0
                radius = max(.07, .78*radius)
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
        if "s10z" not in self.t or self.best[2] is None:
            return
        current = self.best[3].get("s10z", 0)
        target = self.t["s10z"]
        z = self.best[2]
        if target <= 0 or abs(current-target) < .017*target:
            return
        x = self.best[1]
        # Tiny, monotone adjustments of the extreme tails. No interior
        # ordering or summit position is changed.
        levels = self.levels
        for fraction in (.0015, .004, .009):
            p = max(0, min(len(levels)-1, int(fraction*len(levels))))
            low, high = levels[p], levels[-p-1]
            a, b = z.min(), z.max()
            if low <= a or high >= b:
                continue
            err = (target-current)/max(1.e-9, (low-a)+(b-high))
            for magnify in (2., 5.):
                power = np.exp(np.clip(-magnify*err, -1.4, 1.4))
                s = z.copy()
                m = z < low
                s[m] = low - (low-a)*((low-z[m])/(low-a))**power
                m = z > high
                s[m] = high + (b-high)*((z[m]-high)/(b-high))**power
                d = s-z
                sq = float(z.std())
                if np.sqrt(np.mean(d*d)) <= .022*sq:
                    s -= d.mean()
                    self.score(x, True, s)

    def second(self, z1, deadline):
        if not (self.useacf or self.usehyb or self.usefeat) or self.n < 9:
            return z1
        self.deadline = deadline
        x = self.start()
        try:
            self.score(x, True)
            indices = []
            if self.useacf:
                indices.extend([0, 1, 2])
            if self.usehyb or self.useacf:
                indices.extend([4, 6])
            if self.usehyb and not self.useacf:
                indices.extend([3, 5])
            if indices:
                x, _ = self.search(x, False, indices, 11, .55)
            self.score(x, True)
            if self.usefeat:
                trials = []
                for a, b, c in ((-.56, .27, -.1), (.47, .18, -.3),
                                (-.22, -.38, .18), (.20, .55, -.45),
                                (.05, -.08, .04)):
                    y = x.copy()
                    y[[3, 4, 6]] += (a, b, c)
                    y = np.clip(y, self.lo, self.hi)
                    f = self.score(y, True)
                    trials.append((f@f, y))
                fullinds = list(range(8))
                if not self.useacf:
                    fullinds.remove(2)
                xb = self.best[1].copy()
                self.search(xb, True, fullinds, 20, .55)
                if self.best[0] > .006:
                    # Try a different allocation of roughness among the
                    # wavelengths, then refit all parameters jointly.
                    y = min(trials, key=lambda v: v[0])[1].copy()
                    y[3] += .37 if y[3] > self.best[1][3] else -.36
                    y[5] -= .27
                    self.search(y, True, fullinds, 12, .55)
                if self.best[0] > .0025:
                    self.search(self.best[1], True, fullinds, 12, .24)
                self.tail_polish()
            elif self.best[0] > 8.e-5:
                fullinds = sorted(set(indices + [3, 5]))
                self.search(self.best[1], True, fullinds, 14, .40)
        except TimeoutError:
            pass
        return self.best[2] if self.best[2] is not None else z1


def main():
    start = time.monotonic()
    with open(sys.argv[1], "r") as f:
        inp = json.load(f)
    output = sys.argv[2]
    os.makedirs(output, exist_ok=True)
    rows, cols = int(inp["rows"]), int(inp["cols"])
    dx = float(inp["dx_um"])
    if rows < 1 or cols < 1 or dx <= 0:
        raise ValueError("The grid must have positive dimensions and spacing.")
    p1 = read_params(inp.get("stage1_params", {}))
    p2 = read_params(inp.get("stage2_params", {}))
    levels = Quantiles(rows*cols, p1).fit()
    rng = np.random.default_rng()

    if rows*cols < 9 or levels[-1] == levels[0]:
        z1 = rng.permutation(levels).reshape(rows, cols)
        z2 = z1
        np.savetxt(os.path.join(output, "stage1.csv"), z1, delimiter=",", fmt="%.10g")
    else:
        # Initial layout deliberately receives no stage-2 measurements.
        field = Field((rows, cols), dx, {}, levels, rng)
        z1 = field.first()
        np.savetxt(os.path.join(output, "stage1.csv"), z1, delimiter=",", fmt="%.10g")
        if p2:
            # Reuse the original phase fields rather than drawing a second
            # unrelated surface. Only their spatial weighting is changed.
            seeds, pad, crop = field.seeds, field.pad, field.crop
            field.seeds = []
            field.cache = [{}, {}, {}]
            del field
            # Use a separate configuration stream; the three phase arrays
            # are replaced by those already used in the initial layout.
            field = Field((rows, cols), dx, p2, levels, rng)
            if field.pad == pad and field.crop == crop:
                field.seeds = seeds
            z2 = field.second(z1, start + 563.)
        else:
            z2 = z1
    np.savetxt(os.path.join(output, "stage2.csv"), z2, delimiter=",", fmt="%.10g")


if __name__ == "__main__":
    main()
```
FINAL