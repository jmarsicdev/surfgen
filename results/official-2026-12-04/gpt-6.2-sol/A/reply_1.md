```python
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import sys
import time
from collections import OrderedDict

import numpy as np
from scipy import fft, ndimage, optimize, special


def parameters(d):
    result = {}
    for k, v in d.items():
        try:
            v = float(v)
            if np.isfinite(v):
                result[k.lower()] = v
        except (ValueError, TypeError):
            pass
    return result


def height_curve(n, targets):
    """Fit a descending, piecewise linear inverse material-ratio curve."""
    t = targets
    scales = [(t.get("sq", 0), 1), (t.get("sa", 0), .8),
              (t.get("sk", 0), 2.3), (t.get("sz", 0), 9),
              (t.get("sp", 0), 4), (t.get("sv", 0), 4),
              (t.get("vmc", 0), .7), (t.get("vvc", 0), .7)]
    scale = next((a / b for a, b in scales if a > 0), 1.)
    dimensional = ("sa sq sp sv sz sk spk svk vmp vmc vvc vvv").split()
    if any(k in t for k in dimensional) and all(t.get(k, 0) == 0 for k in dimensional):
        return np.zeros(n)
    d = {k: v / scale if k in dimensional else v for k, v in t.items()}
    e = 1. / max(2, n - 1)
    tails = np.r_[e * np.array([1, 3, 8, 20, 50, 125]),
                  .00015, .0004, .001, .002, .004, .008, .014, .024, .039]
    tails = tails[(tails < .049) & (tails >= e * .99)]
    p = np.unique(np.round(np.r_[0., tails, np.linspace(.05, .95, 37),
                                  .1, .8, 1 - tails, 1.], 12))
    m = len(p)

    def basis(x):
        x = np.atleast_1d(x)
        j = np.clip(np.searchsorted(p, x, side="right") - 1, 0, m - 2)
        f = (x - p[j]) / (p[j + 1] - p[j])
        mat = np.zeros((len(x), m))
        ii = np.arange(len(x))
        mat[ii, j] = 1 - f
        mat[ii, j + 1] = f
        return mat

    ga, gw = np.polynomial.legendre.leggauss(5)

    def quadrature(a, b):
        knots = np.r_[a, p[(p > a) & (p < b)], b]
        mid = (knots[:-1] + knots[1:]) * .5
        rad = (knots[1:] - knots[:-1]) * .5
        q = (mid[:, None] + rad[:, None] * ga).ravel()
        w = (rad[:, None] * gw).ravel()
        return q, w

    qpos, w = quadrature(0., 1.)
    if n <= 4096:
        qpos = np.linspace(0., 1., n)
        w = np.full(n, 1. / n)
    B = basis(qpos)
    mean = w @ B
    B -= mean

    def integral(a, b):
        x, ww = quadrature(a, b)
        return ww @ basis(x)

    mean_integral = integral(0., 1.)
    I = np.eye(m)
    centered = I - mean
    g = special.ndtri(1. - ((n - 1) * p + .5) / max(n, 1))
    g -= mean @ g
    diff = I[:-1] - I[1:]
    smooth = diff / np.maximum(g[:-1] - g[1:], 1.e-10)[:, None]
    smooth = (smooth[:-1] - smooth[1:]) * .006
    prior = np.vstack((smooth, .006 * centered, mean[None, :] * .1))
    prior_goal = np.r_[np.zeros(len(smooth)), .006 * g, 0.]
    vol_m10 = integral(0., .1) - .1 * basis(.1)[0]
    vol_m80 = integral(0., .8) - .8 * basis(.8)[0]
    vol_v10 = .9 * basis(.1)[0] - integral(.1, 1.)
    vol_v80 = .2 * basis(.8)[0] - integral(.8, 1.)
    rows = dict(sp=centered[0], sv=-centered[-1], sz=I[0] - I[-1],
                vmp=vol_m10, vmc=vol_m80 - vol_m10,
                vvc=vol_v10 - vol_v80, vvv=vol_v80)
    linear = []
    wanted = []
    for k, r in rows.items():
        if k in d:
            den = max(abs(d[k]), .015 if k.startswith("v") else .12)
            linear.append(r / den)
            wanted.append(d[k] / den)
    A0 = np.asarray(linear).reshape(-1, m)
    b0 = np.asarray(wanted)
    moments = [k for k in ("sa", "sq", "ssk", "sku") if k in d]
    core_names = [k for k in ("sk", "spk", "svk", "smr1", "smr2") if k in d]
    wi = np.linspace(0, .6, 121)
    fine_wi = np.linspace(0, .6, 601)
    cuts = basis(wi) - basis(wi + .4)
    finecuts = basis(fine_wi) - basis(fine_wi + .4)

    def core(s):
        x, weights = quadrature(s, s + .4)
        bb = basis(x)
        middle = s + .2
        height = weights @ bb / .4
        slope = (weights * (x - middle)) @ bb / (.4 ** 3 / 12)
        return height - middle * slope, height + (1. - middle) * slope

    def core_values(z):
        s = fine_wi[np.argmin(finecuts @ z)]
        U, L = core(s)
        h1, h2 = U @ z, L @ z
        # Strictness here only resolves inversions on plateaus.
        zi = z - np.arange(m) * 1.e-11
        r1, r2 = np.interp([h1, h2], zi[::-1], p[::-1])
        a = max(r1, 1.e-8)
        b = min(r2, 1 - 1.e-8)
        return dict(sk=h1-h2, smr1=r1*100., smr2=r2*100.,
                    spk=2. * (integral(0., a) @ z / a - h1),
                    svk=2. * (h2 - integral(b, 1.) @ z / (1.-b))), s

    def moment_residual(z, jac):
        if not moments:
            return [], []
        v = B @ z
        v2 = v * v
        sig = np.sqrt(max(w @ v2, 1.e-20))
        ds = ((w * v) @ B) / sig if jac else None
        ar, aj = [], []
        for k in moments:
            if k == "sa":
                val = w @ np.abs(v)
                der = (w * np.sign(v)) @ B if jac else None
            elif k == "sq":
                val, der = sig, ds
            else:
                power = 3 if k == "ssk" else 4
                vp = v2 if power == 3 else v2 * v
                val = (w @ (vp * v)) / sig**power
                der = (power * ((w * vp) @ B) / sig**power
                       - power * val * ds / sig) if jac else None
            den = max(abs(d[k]), .8 if k == "ssk" else .1)
            ar.append((val - d[k]) / den)
            if jac:
                aj.append(der / den)
        return ar, aj

    def solve(start, s=None, fallback_ratios=(.1, .85), maxiter=135):
        aa, bb = [A0, prior], [b0, prior_goal]
        cons = [diff]
        lb = [np.maximum(1.e-11, (p[1:] - p[:-1]) * 1.e-7)]
        if s is not None:
            U, L = core(s)
            R1 = np.clip(d.get("smr1", fallback_ratios[0]*100.) / 100., 1.e-7, 1.-2.e-7)
            R2 = np.clip(d.get("smr2", fallback_ratios[1]*100.) / 100., R1+1.e-7, 1.-1.e-7)
            cr = dict(sk=(U-L, d.get("sk", 0.)),
                      smr1=(basis(R1)[0]-U, 0.), smr2=(basis(R2)[0]-L, 0.),
                      spk=(2*(integral(0., R1)/R1-U), d.get("spk", 0.)),
                      svk=(2*(L-integral(R2, 1.)/(1.-R2)), d.get("svk", 0.)))
            tests, vals = [], []
            for k in core_names:
                a, b = cr[k]
                den = .35 if k.startswith("smr") else max(abs(b), .11)
                tests.append(a/den)
                vals.append(b/den)
            aa.append(np.array(tests))
            bb.append(np.array(vals))
            cc = cuts - (basis(s)-basis(s+.4))
            select = np.abs(wi-s) > 1.e-6
            cons.append(cc[select])
            lb.append(.015 * (wi[select]-s)**2 - .000014)
        A = np.vstack(aa)
        b = np.concatenate(bb)
        C = np.vstack(cons)
        lower = np.concatenate(lb)

        def objective(z):
            lr = A @ z - b
            mr, mj = moment_residual(z, True)
            mr = np.asarray(mr)
            grad = A.T @ lr
            if len(mr):
                grad += mr @ np.asarray(mj)
            return .5 * (lr @ lr + mr @ mr), grad

        opt = optimize.minimize(objective, start, jac=True, method="SLSQP",
                                constraints=[{"type": "ineq",
                                              "fun": lambda z: C @ z - lower,
                                              "jac": lambda z: C}],
                                options={"maxiter": maxiter, "ftol": 3.e-11})
        return opt.x if np.all(np.isfinite(opt.x)) else start

    base = solve(g)
    best = base

    def merit(z):
        val = float(np.sum((A0 @ z - b0)**2))
        val += np.sum(np.asarray(moment_residual(z, False)[0])**2)
        val += .22 * np.sum((prior @ z - prior_goal)**2)
        if core_names:
            cv, here = core_values(z)
            for k in core_names:
                den = (max(2.5, min(d[k], 100.-d[k])) if k.startswith("smr")
                       else max(abs(d[k]), .11))
                val += ((cv[k] - d[k])/den)**2
        return val

    if core_names:
        cv0, core0 = core_values(base)
        ratios = (cv0["smr1"]/100, cv0["smr2"]/100)
        init = [round(core0/.005)*.005]
        # Rank several locations by their core-line agreement before solving
        # the constrained fit. A wide search is useful on mixed textures.
        starts = np.linspace(0., .6, 13)
        quality = []
        for s in starts:
            U, L = core(s)
            r1 = np.clip(d.get("smr1", ratios[0]*100)/100, 0, 1)
            r2 = np.clip(d.get("smr2", ratios[1]*100)/100, 0, 1)
            err = 0.
            if "smr1" in d:
                err += ((basis(r1)[0]-U) @ base)**2
            if "smr2" in d:
                err += ((basis(r2)[0]-L) @ base)**2
            if "sk" in d:
                err += .4*((U-L) @ base-d["sk"])**2
            quality.append(err)
        init += list(starts[np.argsort(quality)])
        best_score = merit(base)
        best_s = core0
        tried = []
        for s in init:
            if min([abs(s-v) for v in tried] + [1.]) < .003:
                continue
            tried.append(s)
            z = solve(base, s, ratios)
            score = merit(z)
            if score < best_score:
                best, best_score, best_s = z, score, s
            if best_score < .000045 and len(tried) >= 3:
                break
        cv, s_actual = core_values(best)
        for s in np.unique(np.clip(np.r_[best_s-.015, best_s+.015, s_actual], 0., .6)):
            r = (cv["smr1"]/100., cv["smr2"]/100.)
            z = solve(best, s, r, maxiter=100)
            score = merit(z)
            if score < best_score:
                best, best_score = z, score

    out = np.interp(np.linspace(0., 1., n), p, best[::-1][::-1])[::-1] * scale
    out = np.maximum.accumulate(out)
    out -= out.mean()
    return out


def unit(z):
    z = np.asarray(z, dtype=np.float32)
    z = z - z.mean(dtype=np.float64)
    return z / max(float(z.std(dtype=np.float64)), 1.e-12)


def rank_heights(field, curve):
    order = np.argsort(field, axis=None, kind="stable")
    z = np.empty(len(curve), dtype=np.float64)
    z[order] = curve
    return z.reshape(field.shape)


def fast_heights(field, curve):
    flat = field.ravel()
    lower, upper = float(flat.min()), float(flat.max())
    if lower >= upper or curve[-1] == curve[0]:
        return np.zeros_like(field)
    bins = 8192
    b = (flat-lower) * ((bins-1.001) / (upper-lower))
    bi = b.astype(np.int32)
    hist = np.bincount(bi, minlength=bins)
    cum = np.cumsum(hist) - hist
    f = np.clip((cum[bi] + hist[bi] * (b-bi) - .5) /
                max(1, len(flat)-1), 0., 1.)
    q = f * (len(curve)-1)
    j = np.minimum(q.astype(np.int32), len(curve)-2)
    return (curve[j] + (q-j)*(curve[j+1]-curve[j])).astype(np.float32).reshape(field.shape)


class FieldGenerator:
    def __init__(self, shape, rng):
        self.shape = shape
        nr, nc = shape
        self.workers = min(2, os.cpu_count() or 1)
        yy, xx = (fft.next_fast_len(max(4, int(np.ceil(1.65 * n))), real=True)
                  for n in shape)
        self.padshape = (yy, xx)
        iy, ix = (yy-nr)//2, (xx-nc)//2
        self.crop = (slice(iy, iy+nr), slice(ix, ix+nc))
        self.main_noise = fft.rfft2(rng.standard_normal(self.padshape, dtype=np.float32),
                                    workers=self.workers)
        medium_noise = rng.standard_normal(shape, dtype=np.float32)
        hf_noise = rng.standard_normal(shape, dtype=np.float32)
        scale = np.clip((min(shape)/450.)**.23, .52, 1.4)
        self.anchor = unit(ndimage.gaussian_filter(medium_noise, 4.1*scale, mode="reflect"))
        self.detail_noise = fft.rfft2(hf_noise, workers=self.workers)
        self.fine = unit(ndimage.gaussian_filter(rng.standard_normal(shape, dtype=np.float32),
                                                 .51, mode="reflect"))
        self.main_cache = OrderedDict()
        self.detail_cache = OrderedDict()
        self.coord_cache = OrderedDict()
        self.stage1_field = (.75*self.anchor + .52*self.detail(1.60*scale, 1.60*scale, 0.)
                             + .47*self.main(11.*scale, 11.*scale, 0.) + .055*self.fine)

    def coords(self, shape, theta):
        key = (shape, theta)
        if key in self.coord_cache:
            self.coord_cache.move_to_end(key)
            return self.coord_cache[key]
        xy = fft.rfftfreq(shape[1]).astype(np.float32)[None, :]
        yy = fft.fftfreq(shape[0]).astype(np.float32)[:, None]
        co, si = np.cos(theta), np.sin(theta)
        scales = (np.float32(2*np.pi**2) * (co*yy-si*xy)**2,
                  np.float32(2*np.pi**2) * (si*yy+co*xy)**2)
        self.coord_cache[key] = scales
        while len(self.coord_cache) > 6:
            self.coord_cache.popitem(last=False)
        return scales

    def filter(self, a, b, theta, shape, noise, crop, cache):
        theta = theta if abs(a-b) > 1.e-7 else 0.
        key = (a, b, theta)
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        u2, v2 = self.coords(shape, theta)
        w = np.exp((-(a*a))*u2 - (b*b)*v2)
        w[0, 0] = 0.
        z = fft.irfft2(noise*w, s=shape, workers=self.workers)
        z = unit(z[crop] if crop is not None else z)
        cache[key] = z
        while len(cache) > 9:
            cache.popitem(last=False)
        return z

    def main(self, a, b, theta):
        return self.filter(a, b, theta, self.padshape, self.main_noise,
                           self.crop, self.main_cache)

    def detail(self, a, b, theta):
        return self.filter(a, b, theta, self.shape, self.detail_noise,
                           None, self.detail_cache)

    def surface(self, x, theta):
        a, b = np.exp(x[:2])
        direction = theta + np.deg2rad(8. * x[2])
        h, amp, fine = np.exp(x[3:6])
        slow = self.main(a, b, direction) + np.exp(x[7])*self.anchor
        fast = self.detail(h, h*np.exp(x[8]), direction)
        if abs(x[9]) > 1.e-8:
            fast = unit(fast * (.45 + fast*fast)**(.25*x[9]))
        if abs(x[6]) > 1.e-8:
            fast = fast * np.exp(.55*x[6]*np.clip(slow, -2.5, 2.5))
        return slow + amp * fast + fine * self.fine


class Autocorrelation:
    def __init__(self, shape, dx, targets):
        self.dx = dx
        self.shape = shape
        self.workers = min(2, os.cpu_count() or 1)
        self.theta = np.linspace(0., np.pi, 360, endpoint=False)
        self.cost = np.cos(self.theta)
        self.sint = np.sin(self.theta)
        self.rr = np.arange(0., np.hypot(shape[0]//2, shape[1]//2) + 2.,
                            max(.45, np.hypot(*shape)/1650.))
        c = self.rr[:, None] * self.cost
        r = self.rr[:, None] * self.sint
        self.inside = ((np.abs(c) <= shape[1]//2+.00001)
                       & (np.abs(r) <= shape[0]//2+.00001))
        self.coords = np.array([r, c], dtype=np.float32)
        self.end = np.maximum(self.inside.sum(axis=0)-1, 0)
        self.col = np.arange(len(self.theta))
        self.sref = targets.get("sal", 0.)/dx
        self.lref = self.sref / max(targets.get("str", 1.), 1.e-6)
        self.direction = np.deg2rad(targets.get("std", 0.)) if "std" in targets else None

    def measure(self, z):
        z = np.asarray(z, dtype=np.float32)
        z = z - z.mean()
        S = fft.rfft2(z, workers=self.workers)
        cc = fft.irfft2(S.real*S.real + S.imag*S.imag, s=self.shape, workers=self.workers)
        if cc[0, 0] <= 0:
            return dict(sal=0., str=1., std=0., long=0.)
        cc /= cc[0, 0]
        vals = ndimage.map_coordinates(cc, self.coords, order=1,
                                       mode="grid-wrap", prefilter=False)
        cross = (vals < .2) & self.inside
        j = np.argmax(cross, axis=0)
        missing = ~np.any(cross, axis=0)
        j[missing] = self.end[missing]
        prev = np.maximum(j-1, 0)
        y0 = vals[prev, self.col]
        y1 = vals[j, self.col]
        f = np.clip((y0-.2)/np.maximum(y0-y1, 1.e-8), 0., 1.)
        lens = self.rr[prev] + f * (self.rr[j]-self.rr[prev])
        lens[missing] = self.rr[j[missing]]
        shortest, longest = float(lens.min()), float(lens.max())
        # Use the central lobe for lay, rather than an isolated distant
        # pixel of autocorrelation at the end of a long lag.
        radial = (self.rr * np.exp(-.5*(self.rr/max(1., 2.6*shortest))**2))
        power = np.sum(radial[:, None]*np.maximum(vals, 0.)*self.inside, axis=0)
        power -= np.percentile(power, 15.)
        power = np.maximum(power, 0.)
        moment = np.sum(power* (self.cost+1j*self.sint)**2)
        angle = (np.rad2deg(np.angle(moment))/2.) % 180.
        res = dict(sal=shortest*self.dx, long=longest*self.dx,
                   str=shortest/max(longest, 1.e-7), std=angle)
        if self.direction is not None and self.sref > 0:
            ang = self.direction
            rad = np.r_[self.sref, self.lref]
            dirs = np.array([ang+np.pi*.5, ang])
            pos = np.array([rad*np.sin(dirs), rad*np.cos(dirs)])
            sample = ndimage.map_coordinates(cc, pos, order=1, mode="grid-wrap",
                                             prefilter=False)
            res["cross_short"], res["cross_long"] = sample
        return res


def gradient_params(z, dx):
    z = np.asarray(z, dtype=np.float32)
    rows, cols = z.shape
    g2 = np.zeros_like(z)
    if cols > 2:
        g2[:, 1:-1] = ((z[:, 2:] - z[:, :-2])/(2*dx))**2
    if cols > 1:
        g2[:, 0] = ((z[:, 1]-z[:, 0])/dx)**2
        g2[:, -1] = ((z[:, -1]-z[:, -2])/dx)**2
    if rows > 2:
        g2[1:-1] += ((z[2:]-z[:-2])/(2*dx))**2
    if rows > 1:
        g2[0] += ((z[1]-z[0])/dx)**2
        g2[-1] += ((z[-1]-z[-2])/dx)**2
    return dict(sdq=np.sqrt(g2.mean(dtype=np.float64)),
                sdr=100.*np.mean(g2/(np.sqrt(1.+g2)+1.), dtype=np.float64))


class Segmentation:
    """Ascent basins, saddle graph, and height-prominence pruning."""
    def __init__(self, shape, dx):
        self.shape = shape
        self.dx = dx
        self.id = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
        self.neighbours = []
        self.half = []
        R, C = shape
        for i, j in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                     (0, 1), (1, -1), (1, 0), (1, 1)):
            if (i and R < 2) or (j and C < 2):
                continue
            sl = (slice(max(-i, 0), R-max(i, 0)), slice(max(-j, 0), C-max(j, 0)))
            sr = (slice(max(i, 0), R-max(-i, 0)), slice(max(j, 0), C-max(-j, 0)))
            self.neighbours.append((sl, sr, .70710678 if i and j else 1.))
            if i > 0 or (i == 0 and j > 0):
                self.half.append((sl, sr))

    def measure(self, z, threshold, volume):
        z = np.asarray(z, dtype=np.float32)
        best = np.zeros_like(z)
        parent = self.id.copy()
        for l, r, factor in self.neighbours:
            gradient = (z[r]-z[l])*factor
            update = gradient > best[l]
            best[l][update] = gradient[update]
            parent[l][update] = self.id[r][update]
        roots = np.flatnonzero(parent.ravel() == self.id.ravel())
        links = parent.ravel()
        for _ in range(45):
            pp = links[links]
            if np.array_equal(links, pp):
                break
            links = pp
        lookup = np.empty(z.size, dtype=np.int32)
        k = len(roots)
        lookup[roots] = np.arange(k, dtype=np.int32)
        labels = lookup[links].reshape(z.shape)
        peakheight = z.ravel()[roots]
        xy = []
        ht = []
        for l, r in self.half:
            A, B = labels[l], labels[r]
            use = A != B
            a, b = A[use], B[use]
            xy.append(np.minimum(a, b).astype(np.int64)*k+np.maximum(a, b))
            ht.append(np.minimum(z[l][use], z[r][use]))
        if k > 1 and xy:
            key, h = np.concatenate(xy), np.concatenate(ht)
            ordering = np.argsort(key, kind="stable")
            key = key[ordering]
            h = h[ordering]
            if len(key):
                ix = np.r_[0, np.flatnonzero(key[1:] != key[:-1])+1]
                key = key[ix]
                h = np.maximum.reduceat(h, ix)
            a, b = (key//k).astype(np.int32), (key % k).astype(np.int32)
            order = np.argsort(-h, kind="stable")
            tree = list(range(k))
            prune = np.arange(k, dtype=np.int32)
            ph = peakheight.tolist()
            for aa, bb, saddle in zip(a[order].tolist(), b[order].tolist(), h[order].tolist()):
                while tree[aa] != aa:
                    tree[aa] = tree[tree[aa]]
                    aa = tree[aa]
                while tree[bb] != bb:
                    tree[bb] = tree[tree[bb]]
                    bb = tree[bb]
                if aa == bb:
                    continue
                if ph[aa] < ph[bb]:
                    aa, bb = bb, aa
                tree[bb] = aa
                if ph[bb]-saddle < threshold:
                    prune[bb] = aa
            selected = np.flatnonzero(prune == np.arange(k))
            if volume:
                while True:
                    pp = prune[prune]
                    if np.array_equal(pp, prune):
                        break
                    prune = pp
                a, b = prune[a], prune[b]
                separ = a != b
                saddle = np.full(k, -np.inf, dtype=np.float32)
                np.maximum.at(saddle, a[separ], h[separ])
                np.maximum.at(saddle, b[separ], h[separ])
                saddle[~np.isfinite(saddle)] = z.min()
                reference = saddle[prune[labels]]
                vol = np.maximum(z-reference, 0.).sum(dtype=np.float64)*self.dx**2/len(selected)
            else:
                vol = 0.
        else:
            selected = np.arange(k)
            vol = (z-z.min()).sum(dtype=np.float64)*self.dx**2/max(k, 1) if volume else 0.
        return roots[selected], vol, roots

    def stats(self, z, targets):
        height = float(np.max(z)-np.min(z))
        cutoff = .05*height
        res = {}
        peaks, pits, all_peaks, all_pits = None, None, None, None
        area = z.size*self.dx**2
        if any(k in targets for k in ("spd", "sha", "shv", "spc", "s10z")):
            peaks, vol, all_peaks = self.measure(z, cutoff, "shv" in targets)
            n = max(1, len(peaks))
            res.update(spd=1.e6*n/area, sha=area/n, shv=vol)
            if "spc" in targets:
                r, c = np.unravel_index(peaks, z.shape)
                R, C = z.shape
                use = (((r > 0) & (r < R-1)) if R > 2 else np.ones_like(r, dtype=bool))
                if C > 2:
                    use &= (c > 0) & (c < C-1)
                r, c = r[use], c[use]
                h = z[r, c]
                lap = np.zeros(len(r))
                if R > 2:
                    lap += (2*h-z[r-1, c]-z[r+1, c])
                if C > 2:
                    lap += (2*h-z[r, c-1]-z[r, c+1])
                res["spc"] = max(0., float(lap.mean())*500./self.dx**2) if len(lap) else 0.
        if any(k in targets for k in ("sda", "sdv", "s10z")):
            pits, vol, all_pits = self.measure(-z, cutoff, "sdv" in targets)
            res.update(sda=area/max(1, len(pits)), sdv=vol)
        if "s10z" in targets:
            a = extrema(z, peaks, all_peaks)
            b = extrema(-z, pits, all_pits)
            res["s10z"] = np.mean(z.ravel()[a])-np.mean(z.ravel()[b])
        return res, (peaks, pits, all_peaks, all_pits)


def extrema(z, significant, all_extrema):
    v = z.ravel()
    if significant is not None and len(significant) >= 5:
        inds = significant
    elif all_extrema is not None and len(all_extrema) >= 5:
        inds = all_extrema
    else:
        n = min(5, z.size)
        inds = np.argpartition(v, -n)[-n:]
    return inds[np.argsort(-v[inds])[:5]]


def trim_ten_point(z, target, info):
    p, d, pa, da = info
    ids = [extrema(z, p, pa), extrema(-z, d, da)]
    f = z.ravel()
    signs = (1., -1.)
    profiles = [s*f[ix] for s, ix in zip(signs, ids)]
    delta = target-sum(a.mean() for a in profiles)
    if abs(delta) < 1.e-9:
        return z
    if delta > 0:
        capacities = np.array([a[0]-a.mean() for a in profiles])
        frac = min(1., delta/max(capacities.sum(), 1.e-15))
        for s, ix, a in zip(signs, ids, profiles):
            f[ix[1:]] = s*(a[1:] + frac*(a[0]-a[1:]))
    else:
        bases = np.quantile(f, [.003, .997])
        caps = [bases[1], -bases[0]]
        frac = .025

        def clipped(a, c):
            return np.minimum(a, c + frac*np.maximum(a-c, 0.))

        capacity = np.array([max(0., (a[1:]-clipped(a[1:], c)).sum()/len(a))
                             for a, c in zip(profiles, caps)])
        share = min(1., -delta/max(capacity.sum(), 1.e-15))
        for s, ix, a, low, reduction in zip(signs, ids, profiles, caps, capacity*share):
            if reduction <= 1.e-13:
                continue
            hi = a[0]
            for _ in range(30):
                mid = (low + hi)*.5
                if (a[1:]-clipped(a[1:], mid)).sum()/len(a) > reduction:
                    low = mid
                else:
                    hi = mid
            extreme = f[ix[0]]
            f[:] = s*clipped(s*f, (low+hi)*.5)
            f[ix[0]] = extreme
    return z


def regress_surface(curve, gen, first, dx, t, deadline, rng):
    shape = first.shape
    if np.ptp(curve) <= 0 or min(shape) < 2:
        return first.copy()
    n = first.size
    std = max(float(np.std(curve)), 1.e-15)
    sal = max(.55, t.get("sal", dx*9.)/dx)
    ar = np.clip(t.get("str", .65 if "std" in t else 1.), .001, 1.)
    required_long = sal/ar
    a0 = np.clip(sal/2.15, .35, max(shape)*.55)
    b0 = np.clip(required_long/2.05, .35, max(shape)*.75)
    sd = t.get("sdq", np.sqrt(max(t.get("sdr", 0.), 0.)*.02))
    if sd <= 0:
        sd = std/(dx*max(1., a0))*1.18
    fden = t.get("spd", 0.)*dx**2/1.e6
    if fden <= 0 and t.get("sha", 0.) > 0:
        fden = dx**2/t["sha"]
    h0 = np.clip(.074/np.sqrt(max(fden, .0001)), .6, 4.) if fden > 0 else 1.8
    if t.get("spc", 0.) > 0:
        curvature_len = 1.e3*sd/(dx*t["spc"])
        h0 = np.clip(.55*h0 + .45*curvature_len*1.35, .55, 5.)
    rough = sd*dx/std
    h_amp = np.clip((rough**2 - .45/max(a0, .7)**2)**.5
                    if rough**2 > .45/max(a0, .7)**2 else .12, .075, 1.2)
    h_amp = np.clip(h_amp*max(1., h0), .09, 1.65)
    theta = np.deg2rad(t.get("std", rng.uniform(0., 180.)))
    x = np.array([np.log(a0), np.log(b0), 0., np.log(h0), np.log(h_amp),
                  np.log(np.clip(.15*rough, .018, .22)), -.04, np.log(.46), 0., 0.])
    upper_len = max(5., max(shape)*1.35)
    lower = np.array([np.log(.23), np.log(.23), -7.5, np.log(.27), -5.7,
                      -8.0, -1.2, -4.2, -1.45, -1.65])
    upper = np.array([np.log(upper_len), np.log(upper_len), 7.5,
                      np.log(min(60., max(4., min(shape)*.25))), 2.5,
                      .6, 1.2, .7, 2.4, 1.75])
    x = np.clip(x, lower+.00001, upper-.00001)
    init = x.copy()
    seg = Segmentation(shape, dx)
    acf_on = any(k in t for k in ("sal", "str", "std"))
    grad_on = any(k in t for k in ("sdq", "sdr"))
    acf = Autocorrelation(shape, dx, t) if acf_on else None
    feature_names = ("spd", "spc", "sda", "sha", "sdv", "shv")
    features = {k: t[k] for k in feature_names if k in t}
    # Relative tolerances for the geometry and segmentation measurements.
    feature_tol = dict(spd=.11, spc=.14, sda=.14, sha=.17, sdv=.24, shv=.24)
    if "spd" not in t:
        feature_tol["sha"] = .12
    anchor_target = np.log(.42)
    cut_metric = 0.
    cache = OrderedDict()

    def log_error(value, target, tol, floor=1.e-12):
        if target <= 0:
            return np.arcsinh(value/max(floor, tol))
        return np.log(max(value, target*1.e-4, floor)/max(target, floor))/tol

    def evaluator(v, detail):
        nonlocal cut_metric
        key = (detail, v.tobytes())
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        z = fast_heights(gen.surface(v, theta), curve)
        residual = []
        if acf_on:
            sv = acf.measure(z)
            if "sal" in t and t["sal"] > 0:
                residual.append(log_error(sv["sal"], t["sal"], .055))
            if "str" in t and t["str"] > 0:
                if "sal" in t and t["sal"] > 0:
                    residual.append(log_error(sv["long"], t["sal"]/t["str"], .088))
                else:
                    residual.append(log_error(sv["str"], t["str"], .095))
            if "std" in t:
                diff = (sv["std"]-t["std"]+90.) % 180. - 90.
                residual.append(diff/(6.+13.*ar))
            if "cross_short" in sv:
                residual.append((sv["cross_short"]-.2)/.14)
                if "str" in t and required_long < np.hypot(*shape)*.48:
                    # A directional check discourages fits that use a
                    # lobe in the wrong direction to obtain the long lag.
                    residual.append(min(0., sv["cross_long"]-.2)/.16)
        if grad_on:
            gv = gradient_params(z, dx)
            if "sdq" in t:
                residual.append(log_error(gv["sdq"], t["sdq"], .048, std*1.e-7/dx))
            if "sdr" in t:
                residual.append(log_error(gv["sdr"], t["sdr"],
                                          .105 if "sdq" in t else .075, 1.e-12))
        if detail and features:
            sv, _ = seg.stats(z, features)
            for k, wanted in features.items():
                # Spd and Sha are nearly reciprocal on an unmasked grid.
                residual.append(log_error(sv[k], wanted, feature_tol[k]))
        residual.extend([.12*(v[7]-anchor_target), .06*(v[5]-init[5]),
                         .10*v[6], .08*v[8], .075*v[9]])
        r = np.array(residual)
        cut_metric = float(r @ r)
        cache[key] = r
        if len(cache) > 160:
            cache.popitem(last=False)
        return r

    def search(v, free, detail, rounds, start_damping=.32):
        if not free:
            return v
        free = np.array(free)
        r = evaluator(v, detail)
        score = float(r @ r)
        damp = start_damping
        failures = 0
        for iteration in range(rounds):
            if time.monotonic() > deadline or score < (.045 if detail else .03):
                break
            J = np.zeros((len(r), len(free)))
            for j, k in enumerate(free):
                if time.monotonic() > deadline:
                    return v
                ds = (.085 if detail else .055)
                if k == 2:
                    ds *= 1.8
                if k in (5, 6, 9):
                    ds *= 1.35
                if failures and (iteration % 2):
                    ds *= -1.5
                w = v.copy()
                w[k] = np.clip(v[k]+ds, lower[k]+1.e-7, upper[k]-1.e-7)
                if abs(w[k]-v[k]) < .2*abs(ds):
                    w[k] = np.clip(v[k]-ds, lower[k]+1.e-7, upper[k]-1.e-7)
                if abs(w[k]-v[k]) > 1.e-10:
                    J[:, j] = (evaluator(w, detail)-r)/(w[k]-v[k])
            H = J.T @ J
            g = J.T @ r
            accepted = False
            for mu in (damp, damp*5., damp*22.):
                step = np.linalg.solve(H+np.diag(.13+mu*(.3+.14*H.diagonal())), -g)
                lim = .72 if iteration < 4 else .54
                step *= min(1., lim/max(np.max(np.abs(step)), 1.e-12))
                for alpha in (1., .43):
                    w = v.copy()
                    w[free] = np.clip(v[free]+alpha*step, lower[free], upper[free])
                    if np.max(np.abs(w-v)) < .0006 or time.monotonic() > deadline:
                        continue
                    rr = evaluator(w, detail)
                    ss = float(rr @ rr)
                    if ss < score - 1.e-6:
                        damp = max(.025, mu*.43)
                        accepted = True
                        break
                if accepted:
                    break
            if not accepted and detail and failures < 3:
                for _ in range(5):
                    w = v.copy()
                    w[free] = np.clip(v[free]+rng.normal(0, .105, len(free)),
                                      lower[free], upper[free])
                    if time.monotonic() > deadline:
                        break
                    rr = evaluator(w, detail)
                    ss = float(rr @ rr)
                    if ss < score-1.e-6:
                        accepted = True
                        break
            if accepted:
                improvement = score-ss
                v, r, score = w, rr, ss
                failures = 0 if improvement > .002 else failures+1
            else:
                failures += 1
                damp = min(15., damp*2.8)
            if failures >= 3:
                break
        return v

    if acf_on or grad_on or features:
        if acf_on or grad_on:
            free = [0, 1, 4] if acf_on else [3, 4, 5]
            if "std" in t:
                free.append(2)
            if acf_on and not features:
                free += [3, 5, 7]
            x = search(x, free, False, 9)
        if features:
            free = [0, 1, 3, 4, 5, 6, 7, 8, 9]
            if "std" in t:
                free += [2]
            x = search(x, free, True, 15)
            # Refine the main length scales after tuning the hills and
            # dales, without allowing the texture direction to drift.
            if time.monotonic() < deadline - 8:
                x = search(x, free, True, 5, .9)
        z = rank_heights(gen.surface(x, theta), curve)
    else:
        z = first.copy()

    if "s10z" in t and t["s10z"] > 0:
        _, info = seg.stats(z, {"s10z": t["s10z"]})
        z = trim_ten_point(z, t["s10z"], info)
        z -= z.mean()
    return z


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python program.py input.json output_dir")
    begin = time.monotonic()
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    rows, cols = int(cfg["rows"]), int(cfg["cols"])
    dx = float(cfg["dx_um"])
    if rows < 1 or cols < 1 or dx <= 0 or not np.isfinite(dx):
        raise ValueError("rows, cols and dx_um must be positive")
    t1 = parameters(cfg.get("stage1_params", {}))
    t2 = parameters(cfg.get("stage2_params", {}))
    directory = sys.argv[2]
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng()
    n = rows * cols
    if n < 2:
        z1 = z2 = np.zeros((rows, cols))
        np.savetxt(os.path.join(directory, "stage1.csv"), z1, fmt="%.9g", delimiter=",")
    else:
        curve = height_curve(n, t1)
        maker = FieldGenerator((rows, cols), rng)
        z1 = rank_heights(maker.stage1_field, curve)
        np.savetxt(os.path.join(directory, "stage1.csv"), z1, fmt="%.9g", delimiter=",")
        z2 = regress_surface(curve, maker, z1, dx, t2, begin + 530., rng)
    np.savetxt(os.path.join(directory, "stage2.csv"), z2, fmt="%.9g", delimiter=",")


if __name__ == "__main__":
    main()
```
FINAL