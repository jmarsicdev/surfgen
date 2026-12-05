```python
import sys
import os
import json
import time
import math
import numpy as np
from scipy import ndimage, optimize


class _StopOpt(Exception):
    """Internal exception for clean early stopping on convergence or time budget."""
    pass


# =============================================================================
# ISO 25178-2 Parameter Measurement Functions
# =============================================================================

def plane_coeffs(z):
    """Return least-squares plane coefficients (mean, cx, cy) on [-1, 1] grid."""
    rows, cols = z.shape
    y = np.linspace(-1.0, 1.0, rows)
    x = np.linspace(-1.0, 1.0, cols)
    m = float(np.mean(z))
    zm = z - m
    cx = float(np.sum(np.mean(zm, axis=0) * x) / np.sum(x * x))
    cy = float(np.sum(np.mean(zm, axis=1) * y) / np.sum(y * y))
    return m, cx, cy


def remove_mean_plane(z):
    """Subtract least-squares plane so both mean and linear tilt are zero."""
    rows, cols = z.shape
    y = np.linspace(-1.0, 1.0, rows)
    x = np.linspace(-1.0, 1.0, cols)
    m, cx, cy = plane_coeffs(z)
    return (z - m) - cy * y[:, None] - cx * x[None, :]


def rank_match(field, z_desc):
    """Map field monotonically onto descending target heights z_desc."""
    flat = field.ravel()
    order = np.argsort(flat)[::-1]
    out = np.empty_like(z_desc)
    out[order] = z_desc
    return out.reshape(field.shape)


def rank_match_zero_plane(field, z_desc, n_tilt_iter=4):
    """
    Rank-match field to z_desc while adjusting a tiny linear tilt before ranking
    so the resulting rank-matched surface has BOTH exact sorted values z_desc
    AND near-zero least-squares plane tilt.
    """
    rows, cols = field.shape
    y = np.linspace(-1.0, 1.0, rows)
    x = np.linspace(-1.0, 1.0, cols)
    f = remove_mean_plane(field)
    f_std = float(np.std(f)) + 1e-30
    z_std = float(np.std(z_desc)) + 1e-30
    scale = f_std / z_std

    z = rank_match(f, z_desc)
    for _ in range(n_tilt_iter):
        _, cx, cy = plane_coeffs(z)
        if abs(cx) < 1e-5 * z_std and abs(cy) < 1e-5 * z_std:
            break
        f = f - (cx * scale) * x[None, :] - (cy * scale) * y[:, None]
        z = rank_match(f, z_desc)
    return z


def compute_stage1_from_sorted_desc(z_desc):
    """Compute all 16 Stage 1 ISO 25178-2 parameters from descending sorted heights."""
    n = len(z_desc)
    mean_z = float(np.mean(z_desc))
    z = z_desc - mean_z

    Sa = float(np.mean(np.abs(z)))
    z2 = z * z
    Sq = float(math.sqrt(np.mean(z2)))
    if Sq > 0:
        Ssk = float(np.mean(z2 * z) / (Sq ** 3))
        Sku = float(np.mean(z2 * z2) / (Sq ** 4))
    else:
        Ssk = 0.0
        Sku = 0.0

    Sp = float(z[0])
    Sv = float(-z[-1])
    Sz = Sp + Sv

    if n > 2001:
        idx = np.linspace(0, n - 1, 2001)
        p = np.linspace(0.0, 1.0, 2001)
        h = np.interp(idx, np.arange(n), z)
    else:
        p = np.linspace(0.0, 1.0, n)
        h = z

    m = len(h) - 1
    w = int(round(0.40 * m))
    diffs = h[:m - w + 1] - h[w:]
    i0 = int(np.argmin(diffs))
    p0 = p[i0]
    p1_w = p[i0 + w]
    slope = (h[i0 + w] - h[i0]) / (p1_w - p0)
    c_top = h[i0] - slope * p0
    c_bot = c_top + slope
    Sk = float(c_top - c_bot)

    neg_h = -h
    mr1 = float(np.interp(-c_top, neg_h, p))
    mr2 = float(np.interp(-c_bot, neg_h, p))
    Smr1 = mr1 * 100.0
    Smr2 = mr2 * 100.0

    if mr1 > 1e-12:
        A1 = float(np.trapezoid(np.maximum(h - c_top, 0.0), p))
        Spk = float(2.0 * A1 / mr1)
    else:
        Spk = 0.0

    if (1.0 - mr2) > 1e-12:
        A2 = float(np.trapezoid(np.maximum(c_bot - h, 0.0), p))
        Svk = float(2.0 * A2 / (1.0 - mr2))
    else:
        Svk = 0.0

    i10 = int(round(0.10 * m))
    i80 = int(round(0.80 * m))
    h10 = float(h[i10])
    h80 = float(h[i80])

    Vm10 = float(np.trapezoid(h[:i10 + 1] - h10, p[:i10 + 1]))
    Vm80 = float(np.trapezoid(h[:i80 + 1] - h80, p[:i80 + 1]))
    Vv10 = float(np.trapezoid(h10 - h[i10:], p[i10:]))
    Vv80 = float(np.trapezoid(h80 - h[i80:], p[i80:]))

    Vmp = Vm10
    Vmc = Vm80 - Vm10
    Vvc = Vv10 - Vv80
    Vvv = Vv80

    return {
        "Sa": Sa, "Sq": Sq, "Ssk": Ssk, "Sku": Sku,
        "Sp": Sp, "Sv": Sv, "Sz": Sz,
        "Sk": Sk, "Spk": Spk, "Svk": Svk, "Smr1": Smr1, "Smr2": Smr2,
        "Vmp": Vmp, "Vmc": Vmc, "Vvc": Vvc, "Vvv": Vvv,
    }


def compute_stage1_params(z):
    z0 = z - np.mean(z)
    z_desc = np.sort(z0.ravel())[::-1]
    return compute_stage1_from_sorted_desc(z_desc)


def compute_spatial_params(z, dx_um, compute_std=True, mode="biased"):
    """Compute Sal, Str, (and optionally Std) from 2D surface z."""
    rows, cols = z.shape
    z0 = (z - np.mean(z)).astype(np.float32 if not compute_std else np.float64)
    var = float(np.sum(z0.astype(np.float64) ** 2))
    if var <= 0:
        return {"Sal": 0.0, "Str": 1.0, "Std": 0.0}

    if mode == "biased":
        pr = 2 * rows
        pc = 2 * cols
        F = np.fft.rfft2(z0, s=(pr, pc))
        acf_full = np.fft.irfft2(F * np.conj(F), s=(pr, pc))
        acf_full = np.fft.fftshift(acf_full) / var
        cy, cx = pr // 2, pc // 2
        hr, hc = rows // 2, cols // 2
        acf = acf_full[cy - hr:cy + hr + 1, cx - hc:cx + hc + 1]
    else:
        F = np.fft.rfft2(z0)
        acf_full = np.fft.irfft2(F * np.conj(F), s=(rows, cols))
        acf_full = np.fft.fftshift(acf_full) / var
        cy, cx = rows // 2, cols // 2
        hr, hc = rows // 2 - 1, cols // 2 - 1
        acf = acf_full[cy - hr:cy + hr + 1, cx - hc:cx + hc + 1]

    ar, ac = acf.shape
    oy, ox = ar // 2, ac // 2
    max_r = min(oy, ox)

    n_angles = 180 if not compute_std else 360
    angles = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    step = 1.0 if not compute_std else 0.5
    radii = np.arange(0.0, float(max_r) + 1e-9, step)
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]
    xs = ox + radii[None, :] * cos_a
    ys = oy + radii[None, :] * sin_a

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = xs - x0
    fy = ys - y0
    x1 = np.clip(x0 + 1, 0, ac - 1)
    y1 = np.clip(y0 + 1, 0, ar - 1)
    x0 = np.clip(x0, 0, ac - 1)
    y0 = np.clip(y0, 0, ar - 1)

    vals = (
        (1.0 - fy) * ((1.0 - fx) * acf[y0, x0] + fx * acf[y0, x1])
        + fy * ((1.0 - fx) * acf[y1, x0] + fx * acf[y1, x1])
    )

    below = vals <= 0.2
    has_cross = np.any(below, axis=1)
    first_idx = np.argmax(below, axis=1)
    r_cross = np.full(n_angles, float(max_r), dtype=np.float64)

    valid = has_cross & (first_idx > 0)
    if np.any(valid):
        vi = np.nonzero(valid)[0]
        vk = first_idx[vi]
        v0 = vals[vi, vk - 1]
        v1 = vals[vi, vk]
        denom = np.where((v0 - v1) > 1e-12, v0 - v1, 1.0)
        frac = np.where((v0 - v1) > 1e-12, (v0 - 0.2) / denom, 0.0)
        r_cross[vi] = radii[vk - 1] + frac * (radii[vk] - radii[vk - 1])
    r_cross[has_cross & (first_idx == 0)] = 0.0

    r_min = float(np.min(r_cross))
    r_max = float(np.max(r_cross))
    Sal = r_min * dx_um
    Str = r_min / r_max if r_max > 0 else 1.0

    Std = 0.0
    if compute_std:
        wy = np.hanning(rows)
        wx = np.hanning(cols)
        zw = z0 * (wy[:, None] * wx[None, :])
        P = np.abs(np.fft.fftshift(np.fft.fft2(zw))) ** 2
        fy_g = np.fft.fftshift(np.fft.fftfreq(rows))
        fx_g = np.fft.fftshift(np.fft.fftfreq(cols))
        FX, FY = np.meshgrid(fx_g, fy_g)
        R2 = FX * FX + FY * FY
        rmax_f = 0.45
        mask = (R2 > (1.5 / min(rows, cols)) ** 2) & (R2 <= rmax_f ** 2)
        ang = (np.degrees(np.arctan2(FY[mask], FX[mask])) + 90.0) % 180.0
        bins = np.clip(np.floor(ang * 2.0).astype(np.int32), 0, 359)
        aps = np.bincount(bins, weights=P[mask], minlength=360)
        aps_pad = np.concatenate([aps[-10:], aps, aps[:10]])
        aps_sm = ndimage.gaussian_filter1d(aps_pad, sigma=2.0)[10:-10]
        best_bin = int(np.argmax(aps_sm))
        Std = float((best_bin + 0.5) * 0.5) % 180.0

    return {"Sal": Sal, "Str": Str, "Std": Std}


def compute_hybrid_params(z, dx_um):
    """Compute Sdq and Sdr (ISO 25178-2)."""
    gx = (z[:, 1:] - z[:, :-1]) / dx_um
    gy = (z[1:, :] - z[:-1, :]) / dx_um

    Sdq = float(np.sqrt(np.mean(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)))

    gx0 = gx[:-1, :]
    gx1 = gx[1:, :]
    gy0 = gy[:, :-1]
    gy1 = gy[:, 1:]
    a1 = np.sqrt(1.0 + gx0 * gx0 + gy0 * gy0)
    a2 = np.sqrt(1.0 + gx1 * gx1 + gy1 * gy1)
    a3 = np.sqrt(1.0 + gx0 * gx0 + gy1 * gy1)
    a4 = np.sqrt(1.0 + gx1 * gx1 + gy0 * gy0)
    area_ratio = 0.25 * (a1 + a2 + a3 + a4)
    Sdr = float((np.mean(area_ratio) - 1.0) * 100.0)

    return {"Sdq": Sdq, "Sdr": Sdr}


def _watershed_wolf_dales(z, dx_um, threshold):
    """Fast exact steepest-descent watershed + Kruskal Wolf pruning for DALES (pits)."""
    rows, cols = z.shape
    n = rows * cols
    zf = np.asarray(z, dtype=np.float64)

    zp = np.pad(zf, 1, mode='constant', constant_values=np.inf)
    idx_grid = np.arange(n, dtype=np.int32).reshape(rows, cols)

    best_val = zf.copy()
    best_idx = idx_grid.copy()

    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]
    for dr, dc in offsets:
        nb_val = zp[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        nb_idx = idx_grid + (dr * cols + dc)
        better = (nb_val < best_val) | ((nb_val == best_val) & (nb_idx < best_idx))
        best_val = np.where(better, nb_val, best_val)
        best_idx = np.where(better, nb_idx, best_idx)

    parent = best_idx.ravel()
    for _ in range(18):
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt

    roots, inv = np.unique(parent, return_inverse=True)
    K = len(roots)
    labels = inv.reshape(rows, cols).astype(np.int32)
    z_flat = zf.ravel()
    min_h = z_flat[roots].copy()

    if K == 1:
        pit_r = np.array([roots[0] // cols], dtype=np.int32)
        pit_c = np.array([roots[0] % cols], dtype=np.int32)
        pit_h = np.array([min_h[0]], dtype=np.float64)
        area = np.array([n * dx_um * dx_um], dtype=np.float64)
        s_h = float(np.max(zf))
        vol = np.array([float(np.sum(s_h - zf)) * dx_um * dx_um], dtype=np.float64)
        return pit_r, pit_c, pit_h, area, vol

    edge_a = []
    edge_b = []
    edge_h = []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        if dr == 0 and dc == 1:
            l1, l2 = labels[:, :-1], labels[:, 1:]
            z1, z2 = zf[:, :-1], zf[:, 1:]
        elif dr == 1 and dc == 0:
            l1, l2 = labels[:-1, :], labels[1:, :]
            z1, z2 = zf[:-1, :], zf[1:, :]
        elif dr == 1 and dc == 1:
            l1, l2 = labels[:-1, :-1], labels[1:, 1:]
            z1, z2 = zf[:-1, :-1], zf[1:, 1:]
        else:
            l1, l2 = labels[:-1, 1:], labels[1:, :-1]
            z1, z2 = zf[:-1, 1:], zf[1:, :-1]

        diff = l1 != l2
        if np.any(diff):
            a = l1[diff]
            b = l2[diff]
            h = np.maximum(z1[diff], z2[diff])
            edge_a.append(np.minimum(a, b))
            edge_b.append(np.maximum(a, b))
            edge_h.append(h)

    ea = np.concatenate(edge_a)
    eb = np.concatenate(edge_b)
    eh = np.concatenate(edge_h)

    keys = ea.astype(np.int64) * K + eb.astype(np.int64)
    order_k = np.lexsort((eh, keys))
    keys_s = keys[order_k]
    keep = np.empty(len(keys_s), dtype=bool)
    keep[0] = True
    keep[1:] = keys_s[1:] != keys_s[:-1]
    u_idx = order_k[keep]

    ua = ea[u_idx]
    ub = eb[u_idx]
    uh = eh[u_idx]

    s_ord = np.argsort(uh)
    ua = ua[s_ord].tolist()
    ub = ub[s_ord].tolist()
    uh = uh[s_ord].tolist()

    uf_parent = list(range(K))
    uf_min = min_h.tolist()
    saddle = [math.inf] * K

    for a, b, h_s in zip(ua, ub, uh):
        ra = a
        while uf_parent[ra] != ra:
            uf_parent[ra] = uf_parent[uf_parent[ra]]
            ra = uf_parent[ra]
        rb = b
        while uf_parent[rb] != rb:
            uf_parent[rb] = uf_parent[uf_parent[rb]]
            rb = uf_parent[rb]
        if ra == rb:
            continue
        ha = uf_min[ra]
        hb = uf_min[rb]
        if ha > hb:
            ra, rb = rb, ra
            ha, hb = hb, ha
        if h_s - hb < threshold:
            uf_parent[rb] = ra
        else:
            if h_s < saddle[ra]:
                saddle[ra] = h_s
            if h_s < saddle[rb]:
                saddle[rb] = h_s

    final_map = np.empty(K, dtype=np.int32)
    for i in range(K):
        r = i
        while uf_parent[r] != r:
            uf_parent[r] = uf_parent[uf_parent[r]]
            r = uf_parent[r]
        final_map[i] = r

    surv_roots, remap = np.unique(final_map, return_inverse=True)
    M = len(surv_roots)
    final_labels = remap[labels.ravel()]

    pit_lin = roots[surv_roots]
    pit_r = (pit_lin // cols).astype(np.int32)
    pit_c = (pit_lin % cols).astype(np.int32)
    pit_h = min_h[surv_roots]

    z_max = float(np.max(zf))
    surv_saddle = np.array(
        [saddle[r] if math.isfinite(saddle[r]) else z_max for r in surv_roots],
        dtype=np.float64
    )

    dx2 = dx_um * dx_um
    counts = np.bincount(final_labels, minlength=M)
    areas_um2 = counts.astype(np.float64) * dx2

    depth = surv_saddle[final_labels] - z_flat
    np.maximum(depth, 0.0, out=depth)
    vols_um3 = np.bincount(final_labels, weights=depth, minlength=M) * dx2

    return pit_r, pit_c, pit_h, areas_um2, vols_um3


def compute_feature_params(z, dx_um, Sz=None):
    """Compute all 7 ISO 25178-2 feature parameters."""
    rows, cols = z.shape
    z0 = z - np.mean(z)
    if Sz is None:
        Sz = float(np.max(z0) - np.min(z0))
    thresh = 0.05 * Sz

    pit_r, pit_c, pit_h, dale_areas, dale_vols = _watershed_wolf_dales(z0, dx_um, thresh)
    peak_r, peak_c, neg_peak_h, hill_areas, hill_vols = _watershed_wolf_dales(-z0, dx_um, thresh)
    peak_h = -neg_peak_h

    area_mm2 = (rows * cols) * (dx_um * 1e-3) ** 2
    n_peaks = len(peak_r)
    Spd = float(n_peaks / area_mm2)
    Sha = float(np.mean(hill_areas))
    Shv = float(np.mean(hill_vols))
    Sda = float(np.mean(dale_areas))
    Sdv = float(np.mean(dale_vols))

    zp = np.pad(z0, 1, mode='edge')
    pr1 = peak_r + 1
    pc1 = peak_c + 1
    lap = (
        zp[pr1 - 1, pc1] + zp[pr1 + 1, pc1]
        + zp[pr1, pc1 - 1] + zp[pr1, pc1 + 1]
        - 4.0 * zp[pr1, pc1]
    ) / (dx_um * dx_um)
    curv_mm = -0.5 * lap * 1000.0
    Spc = float(np.mean(curv_mm))

    top_k = min(5, len(peak_h))
    bot_k = min(5, len(pit_h))
    s5p = float(np.mean(np.sort(peak_h)[-top_k:]))
    s5v = float(np.mean(-np.sort(pit_h)[:bot_k]))
    S10z = s5p + s5v

    return {
        "Spd": Spd, "Spc": Spc, "S10z": S10z,
        "Sda": Sda, "Sha": Sha, "Sdv": Sdv, "Shv": Shv,
    }


def compute_all_params(z, dx_um):
    p1 = compute_stage1_params(z)
    p_sp = compute_spatial_params(z, dx_um, compute_std=True, mode="biased")
    p_hy = compute_hybrid_params(z, dx_um)
    p_fe = compute_feature_params(z, dx_um, Sz=p1["Sz"])
    out = {}
    out.update(p1)
    out.update(p_sp)
    out.update(p_hy)
    out.update(p_fe)
    return out


# =============================================================================
# Stage 1: Exact Gauss-Legendre 1D Height Distribution Construction
# =============================================================================

def solve_height_distribution(stage1_params, n_points):
    """
    Construct a smooth, monotonically decreasing array of n_points heights
    matching all 16 Stage 1 ISO 25178-2 parameters to < 0.5% accuracy.
    Uses exact 3-point Gauss-Legendre quadrature on knot intervals for moments.
    """
    Sp = float(stage1_params["Sp"])
    Sv = float(stage1_params["Sv"])
    Sz = float(stage1_params.get("Sz", Sp + Sv))
    if abs((Sp + Sv) - Sz) > 1e-6 * Sz:
        scale = Sz / (Sp + Sv)
        Sp *= scale
        Sv *= scale

    Sa_t = float(stage1_params["Sa"])
    Sq_t = float(stage1_params["Sq"])
    Ssk_t = float(stage1_params["Ssk"])
    Sku_t = float(stage1_params["Sku"])
    Sk_t = float(stage1_params["Sk"])
    Spk_t = float(stage1_params["Spk"])
    Svk_t = float(stage1_params["Svk"])
    Smr1_t = float(stage1_params["Smr1"])
    Smr2_t = float(stage1_params["Smr2"])
    Vmp_t = float(stage1_params["Vmp"])
    Vmc_t = float(stage1_params["Vmc"])
    Vvc_t = float(stage1_params["Vvc"])
    Vvv_t = float(stage1_params["Vvv"])

    mr1_t = float(np.clip(Smr1_t / 100.0, 0.002, 0.45))
    mr2_t = float(np.clip(Smr2_t / 100.0, 0.55, 0.998))

    knots = np.unique(np.round(np.concatenate([
        np.array([0.0, 1e-4, 5e-4, 2e-3, 6e-3, 0.015, 0.035, 0.065, 0.10]),
        np.linspace(0.10, 0.90, 25),
        np.array([0.90, 0.935, 0.965, 0.985, 0.994, 0.998, 0.9995, 0.9999, 1.0]),
        np.array([mr1_t, mr2_t])
    ]), 6))
    M_knots = len(knots)
    dp_knots = np.diff(knots)

    gl_u = np.array([0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15)])
    gl_w = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0])
    W_gl = dp_knots[:, None] * gl_w[None, :]

    M_eval = 2000
    p_eval = np.linspace(0.0, 1.0, M_eval + 1)
    w40 = int(round(0.40 * M_eval))
    i10 = int(round(0.10 * M_eval))
    i80 = int(round(0.80 * M_eval))

    h10_est = Vvc_t + Vvv_t - Vmp_t
    h80_est = Vvv_t - Vmp_t - Vmc_t
    p_init = np.array([0.0, 0.003, 0.02, 0.10, 0.50, 0.80, 0.98, 0.997, 1.0])
    h_init = np.array([
        Sp,
        h10_est + 0.55 * max(Sp - h10_est, 0.01 * Sz),
        h10_est + 0.20 * max(Sp - h10_est, 0.01 * Sz),
        h10_est,
        0.5 * (h10_est + h80_est),
        h80_est,
        h80_est - 0.20 * max(h80_est + Sv, 0.01 * Sz),
        h80_est - 0.55 * max(h80_est + Sv, 0.01 * Sz),
        -Sv
    ])
    for k in range(1, len(h_init)):
        if h_init[k] >= h_init[k - 1]:
            h_init[k] = h_init[k - 1] - 1e-4 * Sz
    h0_knots = np.interp(knots, p_init, h_init)
    d0 = np.maximum(-np.diff(h0_knots), 1e-6 * Sz)
    d0 = d0 * (Sz / np.sum(d0))

    idx_hi = np.clip(np.searchsorted(knots, p_eval, side='right'), 1, M_knots - 1)
    idx_lo = idx_hi - 1
    alpha = (p_eval - knots[idx_lo]) / (knots[idx_hi] - knots[idx_lo])

    tw = np.ones(M_eval + 1) / M_eval
    tw[0] *= 0.5
    tw[-1] *= 0.5
    tw10 = tw[:i10 + 1].copy(); tw10[-1] = 0.5 / M_eval
    tw80 = tw[:i80 + 1].copy(); tw80[-1] = 0.5 / M_eval
    tw10r = tw[i10:].copy(); tw10r[0] = 0.5 / M_eval
    tw80r = tw[i80:].copy(); tw80r[0] = 0.5 / M_eval

    def residuals(d, reg_w=1e-4):
        d_sum = float(np.sum(d))
        if d_sum <= 1e-18:
            return np.full(15 + len(d) - 1, 1e3)
        d_sc = d * (Sz / d_sum)
        h_k = np.empty(M_knots, dtype=np.float64)
        h_k[0] = Sp
        h_k[1:] = Sp - np.cumsum(d_sc)

        h_gl = h_k[:-1, None] * (1.0 - gl_u[None, :]) + h_k[1:, None] * gl_u[None, :]
        mean_h = float(np.sum(W_gl * h_gl))
        h2_gl = h_gl * h_gl
        Sq = math.sqrt(max(float(np.sum(W_gl * h2_gl)), 1e-30))
        Ssk = float(np.sum(W_gl * h2_gl * h_gl)) / (Sq ** 3)
        Sku = float(np.sum(W_gl * h2_gl * h2_gl)) / (Sq ** 4)

        ha = h_k[:-1]
        hb = h_k[1:]
        same_sign = (ha * hb) >= 0.0
        seg_abs = np.where(
            same_sign,
            0.5 * (np.abs(ha) + np.abs(hb)) * dp_knots,
            0.5 * (ha * ha + hb * hb) / (np.abs(ha) + np.abs(hb) + 1e-30) * dp_knots
        )
        Sa = float(np.sum(seg_abs))

        h = (1.0 - alpha) * h_k[idx_lo] + alpha * h_k[idx_hi]
        diffs = h[:M_eval - w40 + 1] - h[w40:]
        i0 = int(np.argmin(diffs))
        slope = (h[i0 + w40] - h[i0]) / 0.40
        c_top = h[i0] - slope * p_eval[i0]
        c_bot = c_top + slope
        Sk = c_top - c_bot

        neg_h = -h
        mr1 = float(np.interp(-c_top, neg_h, p_eval))
        mr2 = float(np.interp(-c_bot, neg_h, p_eval))
        Smr1 = mr1 * 100.0
        Smr2 = mr2 * 100.0

        A1 = float(np.dot(tw, np.maximum(h - c_top, 0.0)))
        Spk = 2.0 * A1 / max(mr1, 1e-6)
        A2 = float(np.dot(tw, np.maximum(c_bot - h, 0.0)))
        Svk = 2.0 * A2 / max(1.0 - mr2, 1e-6)

        h10 = h[i10]
        h80 = h[i80]
        Vm10 = float(np.dot(tw10, h[:i10 + 1] - h10))
        Vm80 = float(np.dot(tw80, h[:i80 + 1] - h80))
        Vv10 = float(np.dot(tw10r, h10 - h[i10:]))
        Vv80 = float(np.dot(tw80r, h80 - h[i80:]))

        Vmp = Vm10
        Vmc = Vm80 - Vm10
        Vvc = Vv10 - Vv80
        Vvv = Vv80

        slopes = d_sc / dp_knots
        log_slopes = np.log(slopes + 1e-6 * Sz)
        smooth = reg_w * np.diff(log_slopes)

        res = np.array([
            80.0 * mean_h / max(Sq_t, 1e-12),
            15.0 * (d_sum - Sz) / max(Sz, 1e-12),
            35.0 * (Sa - Sa_t) / max(Sa_t, 1e-12),
            35.0 * (Sq - Sq_t) / max(Sq_t, 1e-12),
            30.0 * (Ssk - Ssk_t) / max(abs(Ssk_t), 0.5),
            30.0 * (Sku - Sku_t) / max(Sku_t, 1.0),
            25.0 * (Sk - Sk_t) / max(Sk_t, 1e-12),
            25.0 * (Spk - Spk_t) / max(Spk_t, 1e-12),
            25.0 * (Svk - Svk_t) / max(Svk_t, 1e-12),
            25.0 * (Smr1 - Smr1_t) / max(Smr1_t, 3.0),
            25.0 * (Smr2 - Smr2_t) / max(100.0 - Smr2_t, 3.0),
            25.0 * (Vmp - Vmp_t) / max(Vmp_t, 1e-12),
            25.0 * (Vmc - Vmc_t) / max(Vmc_t, 1e-12),
            25.0 * (Vvc - Vvc_t) / max(Vvc_t, 1e-12),
            25.0 * (Vvv - Vvv_t) / max(Vvv_t, 1e-12),
        ])
        return np.concatenate([res, smooth])

    # Default x_scale=1.0 works cleanly on positive increment vector d
    opt = optimize.least_squares(
        residuals, d0, args=(4e-3,), bounds=(0.0, np.inf),
        method='trf', diff_step=2e-4, ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=1500
    )
    opt = optimize.least_squares(
        residuals, opt.x, args=(3e-4,), bounds=(0.0, np.inf),
        method='trf', diff_step=5e-5, ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=2500
    )
    opt = optimize.least_squares(
        residuals, opt.x, args=(2e-5,), bounds=(0.0, np.inf),
        method='trf', diff_step=1e-5, ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2500
    )
    d_opt = opt.x * (Sz / np.sum(opt.x))
    h_k = np.empty(M_knots, dtype=np.float64)
    h_k[0] = Sp
    h_k[1:] = Sp - np.cumsum(d_opt)

    p_full = (np.arange(n_points, dtype=np.float64) + 0.5) / n_points
    p_full[0] = 0.0
    p_full[-1] = 1.0
    z_desc = np.interp(p_full, knots, h_k)
    z_desc[0] = Sp
    z_desc[-1] = -Sv
    m_res = float(np.mean(z_desc))
    z_desc[1:-1] -= m_res * (n_points / (n_points - 2))
    z_desc = np.sort(z_desc)[::-1]
    z_desc[0] = Sp
    z_desc[-1] = -Sv
    return z_desc


# =============================================================================
# Stage 1 Surface Generation
# =============================================================================

def generate_stage1(rows, cols, z_desc, rng):
    """
    Generate Stage 1 surface from stage1_params only.
    Uses a multi-scale isotropic Gaussian random field mapped to z_desc with zero plane.
    """
    w = rng.standard_normal((rows, cols))
    W = np.fft.rfft2(w)
    fy = np.fft.fftfreq(rows) * rows
    fx = np.fft.rfftfreq(cols) * cols
    FX, FY = np.meshgrid(fx, fy)
    K2 = FX * FX + FY * FY

    k0 = 4.0
    A1 = (K2 + k0 * k0) ** (-0.75) * np.exp(-K2 / (0.25 * min(rows, cols)) ** 2)
    A1[0, 0] = 0.0
    g1 = np.fft.irfft2(W * A1, s=(rows, cols))
    s1 = rank_match_zero_plane(g1, z_desc, n_tilt_iter=4)
    return s1


# =============================================================================
# Stage 2 Surface Modification (Gaussian-Cutoff Multi-Scale Spectral +
# 3-Band Height-Modulated Peak/Valley Asymmetry IAAFT + Explicit-Step Jacobian)
# =============================================================================

def build_spectrum_amplitude(FX, FY, params):
    """Build smooth, rapidly decaying 2D Fourier amplitude spectrum A(fx, fy)."""
    (L1_perp, L1_para, beta1,
     w2, L2_perp, L2_para, a2,
     w3, L3,
     L_cut,
     theta) = params

    ct = math.cos(theta)
    st = math.sin(theta)
    k_para = FX * ct + FY * st
    k_perp = -FX * st + FY * ct
    k2 = FX * FX + FY * FY

    two_pi = 2.0 * math.pi
    q1 = (two_pi * k_para * L1_para) ** 2 + (two_pi * k_perp * L1_perp) ** 2
    P1 = np.exp(-np.power(np.maximum(q1, 0.0), beta1))

    q2 = (two_pi * k_para * L2_para) ** 2 + (two_pi * k_perp * L2_perp) ** 2
    if a2 > 0.01:
        P2 = np.power(np.maximum(q2, 1e-30), a2) * np.exp(-q2)
    else:
        P2 = np.exp(-q2)

    q3 = (two_pi * L3) ** 2 * k2
    P3 = q3 * np.exp(-q3)

    P1[0, 0] = 0.0
    P2[0, 0] = 0.0
    P3[0, 0] = 0.0

    if L_cut > 1e-6:
        cutoff = np.exp(-((two_pi * L_cut) ** 2) * k2)
        P1 *= cutoff
        P2 *= cutoff
        P3 *= cutoff

    s1 = float(np.sum(P1))
    s2 = float(np.sum(P2))
    s3 = float(np.sum(P3))
    if s1 > 0:
        P1 /= s1
    if s2 > 0:
        P2 /= s2
    if s3 > 0:
        P3 /= s3

    P = P1 + w2 * P2 + w3 * P3
    P[0, 0] = 0.0
    return np.sqrt(np.maximum(P, 0.0))


def apply_height_modulation(z, c_meso, c_fine, sigma_m, sigma_f):
    """
    3-band height-modulated peak/valley asymmetry:
      z = z_low + z_mid + z_hi
      s = tanh(z_low / std(z_low))  in (-1, +1)
      z_mod = z_low + z_mid * exp(c_meso * s) + z_hi * exp(c_fine * s)
    c > 0: amplifies asperities/curvature on peaks (z > 0), smooths valleys (z < 0)
    c < 0: smooths peaks (z > 0), amplifies asperities/curvature in valleys (z < 0)
    """
    if abs(c_meso) < 1e-12 and abs(c_fine) < 1e-12:
        return z
    z_low = ndimage.gaussian_filter(z, sigma=sigma_m, mode='wrap')
    z_sf = ndimage.gaussian_filter(z, sigma=sigma_f, mode='wrap')
    z_mid = z_sf - z_low
    z_hi = z - z_sf

    std_low = float(np.std(z_low)) + 1e-30
    s = np.tanh(z_low / std_low)
    return z_low + z_mid * np.exp(c_meso * s) + z_hi * np.exp(c_fine * s)


def synthesize_iaaft_from_stage1(stage1_phase, shape, z_desc, A_target,
                                 c_meso, c_fine, sigma_m, sigma_f,
                                 n_iter=4, use_float32=True, zero_plane=False):
    """
    Modify Stage 1 into Stage 2 via IAAFT initialized from Stage 1's Fourier phases,
    with 3-band height-modulated peak/valley asymmetry.
    """
    rows, cols = shape
    if use_float32:
        ph = stage1_phase.astype(np.complex64, copy=False)
        At = A_target.astype(np.float32, copy=False)
        zd = z_desc.astype(np.float32, copy=False)
    else:
        ph = stage1_phase
        At = A_target
        zd = z_desc

    z = np.fft.irfft2(At * ph, s=(rows, cols))
    z = apply_height_modulation(z, c_meso, c_fine, sigma_m, sigma_f)
    if zero_plane and n_iter == 1:
        return rank_match_zero_plane(z.astype(np.float64), z_desc, n_tilt_iter=4)
    z = rank_match(z, zd)

    for it in range(n_iter - 1):
        Z = np.fft.rfft2(z)
        phase = Z / (np.abs(Z) + np.float32(1e-30))
        z = np.fft.irfft2(At * phase, s=(rows, cols))
        z = apply_height_modulation(z, c_meso, c_fine, sigma_m, sigma_f)
        if zero_plane and it == n_iter - 2:
            z = rank_match_zero_plane(z.astype(np.float64), z_desc, n_tilt_iter=4)
        else:
            z = rank_match(z, zd)

    return z.astype(np.float64, copy=False)


def polish_s10z(z, dx_um, target_S10z, Sz):
    """
    Tightly match S10z by adjusting ONLY extreme pixels above a high cap (or
    boosting peaks #2..#5 / pits #2..#5), touching < 0.05% of pixels so all
    16 Stage 1 parameters remain preserved to < 0.2%.
    """
    z0 = z - np.mean(z)
    Sp = float(np.max(z0))
    Sv = float(-np.min(z0))
    thresh = 0.05 * Sz

    pit_r, pit_c, pit_h, _, _ = _watershed_wolf_dales(z0, dx_um, thresh)
    peak_r, peak_c, neg_peak_h, _, _ = _watershed_wolf_dales(-z0, dx_um, thresh)
    peak_h = -neg_peak_h

    if len(peak_h) < 5 or len(pit_h) < 5:
        return z0

    top5 = np.sort(peak_h)[-5:]
    bot5 = -np.sort(pit_h)[:5]
    cur_s10z = float(np.mean(top5) + np.mean(bot5))

    if abs(cur_s10z - target_S10z) < 0.002 * target_S10z:
        return z0

    rows, cols = z0.shape
    max_pos = np.unravel_index(int(np.argmax(z0)), z0.shape)
    min_pos = np.unravel_index(int(np.argmin(z0)), z0.shape)
    rr, cc = np.ogrid[:rows, :cols]
    prot_max = ((rr - max_pos[0]) ** 2 + (cc - max_pos[1]) ** 2) <= 9
    prot_min = ((rr - min_pos[0]) ** 2 + (cc - min_pos[1]) ** 2) <= 9

    if cur_s10z > target_S10z:
        def apply_soft_cap(eta):
            arr = z0.copy()
            cap_p = Sp * (1.0 - eta)
            cap_v = Sv * (1.0 - eta)
            m_hi = (arr > cap_p) & (~prot_max)
            arr[m_hi] = cap_p + 0.03 * (arr[m_hi] - cap_p)
            m_lo = (arr < -cap_v) & (~prot_min)
            arr[m_lo] = -cap_v + 0.03 * (arr[m_lo] + cap_v)
            return arr

        lo, hi = 0.0, 0.70
        best_arr = z0
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            arr = apply_soft_cap(mid)
            _, _, ph_n, _, _ = _watershed_wolf_dales(-arr, dx_um, thresh)
            _, _, vh, _, _ = _watershed_wolf_dales(arr, dx_um, thresh)
            ph = -ph_n
            if len(ph) >= 5 and len(vh) >= 5:
                s10 = float(np.mean(np.sort(ph)[-5:]) + np.mean(-np.sort(vh)[:5]))
            else:
                s10 = target_S10z
            best_arr = arr
            if abs(s10 - target_S10z) < 0.002 * target_S10z:
                break
            if s10 > target_S10z:
                lo = mid
            else:
                hi = mid
        z_out = best_arr
    else:
        top5_idx = np.argsort(peak_h)[-5:]
        bot5_idx = np.argsort(pit_h)[:5]

        def apply_boost(alpha):
            arr = z0.copy()
            for k in range(4):
                idx = top5_idx[k]
                r0, c0 = int(peak_r[idx]), int(peak_c[idx])
                headroom = max(Sp * 0.995 - arr[r0, c0], 0.0)
                delta = alpha * headroom
                rmin, rmax = max(0, r0 - 3), min(rows, r0 + 4)
                cmin, cmax = max(0, c0 - 3), min(cols, c0 + 4)
                ry, cx_l = np.ogrid[rmin:rmax, cmin:cmax]
                w = np.exp(-((ry - r0) ** 2 + (cx_l - c0) ** 2) / 3.5)
                arr[rmin:rmax, cmin:cmax] = np.minimum(arr[rmin:rmax, cmin:cmax] + delta * w, Sp * 0.995)
            for k in range(1, 5):
                idx = bot5_idx[k]
                r0, c0 = int(pit_r[idx]), int(pit_c[idx])
                headroom = max(Sv * 0.995 + arr[r0, c0], 0.0)
                delta = alpha * headroom
                rmin, rmax = max(0, r0 - 3), min(rows, r0 + 4)
                cmin, cmax = max(0, c0 - 3), min(cols, c0 + 4)
                ry, cx_l = np.ogrid[rmin:rmax, cmin:cmax]
                w = np.exp(-((ry - r0) ** 2 + (cx_l - c0) ** 2) / 3.5)
                arr[rmin:rmax, cmin:cmax] = np.maximum(arr[rmin:rmax, cmin:cmax] - delta * w, -Sv * 0.995)
            return arr

        lo, hi = 0.0, 1.0
        best_arr = z0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            arr = apply_boost(mid)
            _, _, ph_n, _, _ = _watershed_wolf_dales(-arr, dx_um, thresh)
            _, _, vh, _, _ = _watershed_wolf_dales(arr, dx_um, thresh)
            ph = -ph_n
            if len(ph) >= 5 and len(vh) >= 5:
                s10 = float(np.mean(np.sort(ph)[-5:]) + np.mean(-np.sort(vh)[:5]))
            else:
                s10 = target_S10z
            best_arr = arr
            if abs(s10 - target_S10z) < 0.002 * target_S10z:
                break
            if s10 < target_S10z:
                lo = mid
            else:
                hi = mid
        z_out = best_arr

    return z_out - np.mean(z_out)


def generate_stage2(stage1, z_desc, dx_um, stage1_params, stage2_params, time_budget=270.0):
    """Modify Stage 1 into Stage 2 to match all Stage 1 and Stage 2 parameters."""
    t_start = time.time()
    rows, cols = stage1.shape
    Sz = float(stage1_params["Sz"])
    Sq = float(stage1_params["Sq"])
    Ssk = float(stage1_params.get("Ssk", 0.0))

    # Scale iteration counts gently for very large grids
    n_pix = rows * cols
    n_iaaft_p1 = 2 if n_pix > 1500000 else 3
    n_iaaft_p2 = 6 if n_pix > 1500000 else 10
    n_iaaft_fin = 10 if n_pix > 1500000 else 12

    Z1 = np.fft.rfft2(stage1 - np.mean(stage1))
    stage1_phase = Z1 / (np.abs(Z1) + 1e-30)

    fy = np.fft.fftfreq(rows, d=dx_um)
    fx = np.fft.rfftfreq(cols, d=dx_um)
    FX, FY = np.meshgrid(fx, fy)

    t_Sal = float(stage2_params["Sal"])
    t_Str = float(stage2_params["Str"])
    t_Std = float(stage2_params["Std"])
    t_Sdq = float(stage2_params["Sdq"])
    t_Sdr = float(stage2_params["Sdr"])
    t_Spd = float(stage2_params["Spd"])
    t_Spc = float(stage2_params["Spc"])
    t_S10z = float(stage2_params["S10z"])
    t_Sda = float(stage2_params["Sda"])
    t_Sha = float(stage2_params["Sha"])
    t_Sdv = float(stage2_params["Sdv"])
    t_Shv = float(stage2_params["Shv"])

    theta_rad = [math.radians(t_Std)]
    L_max_t = t_Sal / max(t_Str, 1e-4)

    L1_perp_0 = max(t_Sal / 2.54, dx_um * 0.5)
    L1_para_0 = max(L_max_t / 2.54, dx_um * 0.5)

    mean_spacing = math.sqrt(max(0.5 * (t_Sha + t_Sda), dx_um * dx_um))
    L2_0 = max(mean_spacing / 5.5, dx_um * 0.7)

    spacing_px = mean_spacing / dx_um
    sigma_m = float(np.clip(0.32 * spacing_px, 2.5, 16.0))
    sigma_f = float(np.clip(0.11 * spacing_px, 1.0, 5.0))

    L_slope = max(Sq / max(t_Sdq, 1e-6), dx_um * 0.5)
    L3_0 = max(min(L_slope * 0.5, L2_0 * 0.6), dx_um * 0.5)
    L_cut_0 = max(L3_0 * 0.5, dx_um * 0.4)

    # Smart initial c_meso, c_fine from skewness (neutral 0 if symmetric)
    c_init = float(np.clip(-0.15 * Ssk, -0.4, 0.4))

    # 12 optimization variables:
    # u = [log(L1_perp), log(L1_para), log(beta1),
    #      log(w2), log(L2_perp), log(L2_para), a2,
    #      log(w3), log(L3),
    #      log(L_cut), c_meso, c_fine]
    u0 = np.array([
        math.log(L1_perp_0),
        math.log(L1_para_0),
        math.log(0.85),
        math.log(0.40),
        math.log(L2_0),
        math.log(L2_0 * 1.4),
        0.6,
        math.log(0.05),
        math.log(L3_0),
        math.log(L_cut_0),
        c_init,
        c_init,
    ], dtype=np.float64)

    max_dim = max(rows, cols) * dx_um
    bounds_lo = np.array([
        math.log(dx_um * 0.15), math.log(dx_um * 0.15), math.log(0.35),
        math.log(1e-4), math.log(dx_um * 0.25), math.log(dx_um * 0.25), 0.0,
        math.log(1e-5), math.log(dx_um * 0.15),
        math.log(dx_um * 0.01), -1.6, -1.6
    ])
    bounds_hi = np.array([
        math.log(max_dim * 1.5), math.log(max_dim * 5.0), math.log(2.5),
        math.log(10.0), math.log(max_dim * 0.5), math.log(max_dim * 1.5), 2.5,
        math.log(5.0), math.log(max(t_Sal * 2.0, dx_um * 20.0)),
        math.log(max(t_Sal, dx_um * 15.0)), 1.6, 1.6
    ])
    u0 = np.clip(u0, bounds_lo + 1e-4, bounds_hi - 1e-4)

    def unpack(u):
        uc = np.clip(u, bounds_lo, bounds_hi)
        L1_perp = math.exp(uc[0])
        L1_para = math.exp(uc[1])
        beta1 = math.exp(uc[2])
        w2 = math.exp(uc[3])
        L2_perp = math.exp(uc[4])
        L2_para = math.exp(uc[5])
        a2 = float(uc[6])
        w3 = math.exp(uc[7])
        L3 = math.exp(uc[8])
        L_cut = math.exp(uc[9])
        c_meso = float(uc[10])
        c_fine = float(uc[11])
        spec_params = (L1_perp, L1_para, beta1, w2, L2_perp, L2_para, a2, w3, L3, L_cut, theta_rad[0])
        return spec_params, c_meso, c_fine

    best_cost = [math.inf]
    best_u = [u0.copy()]
    eval_count = [0]
    last_eval = [None, None]
    phase_deadline = [t_start + time_budget]
    stop_cost_thresh = [0.002]

    def eval_residuals(u, n_iaaft, use_float32):
        if time.time() > phase_deadline[0]:
            raise _StopOpt()
        eval_count[0] += 1
        spec_params, c_meso, c_fine = unpack(u)
        A = build_spectrum_amplitude(FX, FY, spec_params)
        z = synthesize_iaaft_from_stage1(
            stage1_phase, (rows, cols), z_desc, A,
            c_meso, c_fine, sigma_m, sigma_f,
            n_iter=n_iaaft, use_float32=use_float32, zero_plane=False
        )

        p_sp = compute_spatial_params(z, dx_um, compute_std=False, mode="biased")
        p_hy = compute_hybrid_params(z, dx_um)
        p_fe = compute_feature_params(z, dx_um, Sz=Sz)

        def log_err(val, tgt):
            return math.log(max(val, 1e-12) / max(tgt, 1e-12))

        r = np.array([
            1.6 * log_err(p_sp["Sal"], t_Sal),
            1.6 * log_err(p_sp["Str"], t_Str),
            1.6 * log_err(p_hy["Sdq"], t_Sdq),
            1.3 * log_err(p_hy["Sdr"], t_Sdr),
            1.6 * log_err(p_fe["Spd"], t_Spd),
            1.6 * log_err(p_fe["Spc"], t_Spc),
            1.5 * log_err(p_fe["Sda"], t_Sda),
            1.5 * log_err(p_fe["Sha"], t_Sha),
            1.5 * log_err(p_fe["Sdv"], t_Sdv),
            1.5 * log_err(p_fe["Shv"], t_Shv),
        ], dtype=np.float64)

        last_eval[0] = u.copy()
        last_eval[1] = r

        cost = float(np.sum(r * r))
        if cost < best_cost[0]:
            best_cost[0] = cost
            best_u[0] = np.clip(u, bounds_lo, bounds_hi).copy()
            max_pct = max(
                abs(p_sp["Sal"] / t_Sal - 1), abs(p_sp["Str"] / t_Str - 1),
                abs(p_hy["Sdq"] / t_Sdq - 1), abs(p_hy["Sdr"] / t_Sdr - 1),
                abs(p_fe["Spd"] / t_Spd - 1), abs(p_fe["Spc"] / t_Spc - 1),
                abs(p_fe["Sda"] / t_Sda - 1), abs(p_fe["Sha"] / t_Sha - 1),
                abs(p_fe["Sdv"] / t_Sdv - 1), abs(p_fe["Shv"] / t_Shv - 1),
            ) * 100.0
            print(
                f"  [eval {eval_count[0]:3d}, t={time.time()-t_start:5.1f}s] cost={cost:.5f} max={max_pct:5.1f}% | "
                f"Sal={p_sp['Sal']:.2f} Str={p_sp['Str']:.4f} | "
                f"Sdq={p_hy['Sdq']:.5f} Sdr={p_hy['Sdr']:.4f} | "
                f"Spd={p_fe['Spd']:.1f} Spc={p_fe['Spc']:.2f} "
                f"Sda={p_fe['Sda']:.0f} Sha={p_fe['Sha']:.0f} "
                f"Sdv={p_fe['Sdv']:.1f} Shv={p_fe['Shv']:.1f} | "
                f"cm={c_meso:+.2f} cf={c_fine:+.2f}",
                flush=True
            )
            if cost < stop_cost_thresh[0]:
                raise _StopOpt()
        return r

    def make_jac(n_iaaft, use_float32, step_vec):
        def jac(u):
            if last_eval[0] is not None and np.array_equal(u, last_eval[0]):
                r0 = last_eval[1]
            else:
                r0 = eval_residuals(u, n_iaaft, use_float32)
            D = len(u)
            J = np.empty((len(r0), D), dtype=np.float64)
            for j in range(D):
                h = step_vec[j]
                u_p = u.copy()
                if u[j] + h <= bounds_hi[j]:
                    u_p[j] += h
                    dh = h
                else:
                    u_p[j] -= h
                    dh = -h
                r_p = eval_residuals(u_p, n_iaaft, use_float32)
                J[:, j] = (r_p - r0) / dh
            return J
        return jac

    # Phase 1: TRF with explicit fixed-step Jacobian (n_iaaft_p1)
    print(f"  --- Phase 1: TRF least_squares (n_iaaft={n_iaaft_p1}) ---", flush=True)
    phase_deadline[0] = t_start + time_budget * 0.50
    stop_cost_thresh[0] = 0.008
    step_p1 = np.array([0.08, 0.08, 0.08, 0.10, 0.08, 0.08, 0.10, 0.12, 0.08, 0.08, 0.10, 0.10])
    try:
        optimize.least_squares(
            lambda u: eval_residuals(u, n_iaaft_p1, True),
            best_u[0],
            jac=make_jac(n_iaaft_p1, True, step_p1),
            bounds=(bounds_lo, bounds_hi),
            method='trf', x_scale='jac',
            ftol=1e-4, xtol=1e-3, gtol=1e-4, max_nfev=18
        )
    except _StopOpt:
        pass

    # Phase 2: High-accuracy TRF polish (n_iaaft_p2)
    if time.time() < t_start + time_budget * 0.90:
        print(f"  --- Phase 2: TRF polish (n_iaaft={n_iaaft_p2}) ---", flush=True)
        phase_deadline[0] = t_start + time_budget * 0.92
        stop_cost_thresh[0] = 0.0015
        best_cost[0] = math.inf
        last_eval[0] = None
        step_p2 = np.array([0.04, 0.04, 0.05, 0.06, 0.04, 0.04, 0.06, 0.08, 0.04, 0.04, 0.06, 0.06])
        try:
            optimize.least_squares(
                lambda u: eval_residuals(u, n_iaaft_p2, True),
                best_u[0],
                jac=make_jac(n_iaaft_p2, True, step_p2),
                bounds=(bounds_lo, bounds_hi),
                method='trf', x_scale='jac',
                ftol=1e-4, xtol=1e-3, gtol=1e-4, max_nfev=14
            )
        except _StopOpt:
            pass

    # Final synthesis (float64, exact zero-plane rank-matching)
    spec_params, c_meso, c_fine = unpack(best_u[0])
    A_best = build_spectrum_amplitude(FX, FY, spec_params)
    z_final = synthesize_iaaft_from_stage1(
        stage1_phase, (rows, cols), z_desc, A_best,
        c_meso, c_fine, sigma_m, sigma_f,
        n_iter=n_iaaft_fin, use_float32=False, zero_plane=True
    )

    # Guarded damped Std fine-tuning (only accept if Std error actually improves!)
    if t_Str < 0.75:
        sp_chk = compute_spatial_params(z_final, dx_um, compute_std=True, mode="biased")
        best_d_ang = abs(((t_Std - sp_chk["Std"] + 90.0) % 180.0) - 90.0)
        cur_theta_deg = t_Std
        for _ in range(2):
            d_ang = ((t_Std - sp_chk["Std"] + 90.0) % 180.0) - 90.0
            if abs(d_ang) <= 0.4 or abs(d_ang) >= 10.0:
                break
            cand_theta_deg = (cur_theta_deg + 0.65 * d_ang) % 180.0
            theta_rad[0] = math.radians(cand_theta_deg)
            spec_params, c_meso, c_fine = unpack(best_u[0])
            A_cand = build_spectrum_amplitude(FX, FY, spec_params)
            z_cand = synthesize_iaaft_from_stage1(
                stage1_phase, (rows, cols), z_desc, A_cand,
                c_meso, c_fine, sigma_m, sigma_f,
                n_iter=n_iaaft_fin, use_float32=False, zero_plane=True
            )
            sp_cand = compute_spatial_params(z_cand, dx_um, compute_std=True, mode="biased")
            cand_err = abs(((t_Std - sp_cand["Std"] + 90.0) % 180.0) - 90.0)
            if cand_err < best_d_ang:
                best_d_ang = cand_err
                cur_theta_deg = cand_theta_deg
                z_final = z_cand
                sp_chk = sp_cand
            else:
                break

    # Polish S10z tightly without disturbing Stage 1 parameters
    z_final = polish_s10z(z_final, dx_um, t_S10z, Sz)
    return z_final


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    t0 = time.time()
    input_path = sys.argv[1]
    output_dir = sys.argv[2]
    os.makedirs(output_dir, exist_ok=True)

    with open(input_path, 'r') as f:
        data = json.load(f)

    rows = int(data["rows"])
    cols = int(data["cols"])
    dx_um = float(data["dx_um"])
    stage1_params = data["stage1_params"]
    stage2_params = data["stage2_params"]

    print(f"Grid: {rows}x{cols}, dx={dx_um} um", flush=True)
    rng = np.random.default_rng()

    # Stage 1
    t1 = time.time()
    z_desc = solve_height_distribution(stage1_params, rows * cols)
    stage1 = generate_stage1(rows, cols, z_desc, rng)
    print(f"Stage 1 generated in {time.time() - t1:.2f}s", flush=True)

    m1 = compute_stage1_params(stage1)
    _, cx1, cy1 = plane_coeffs(stage1)
    print(f"\n--- Stage 1 Verification (plane tilt cx={cx1:.2e}, cy={cy1:.2e}) ---")
    for k, tgt in stage1_params.items():
        val = m1[k]
        rel = (val - tgt) / max(abs(tgt), 1e-12) * 100.0
        print(f"  {k:5s}: target={tgt:10.5g}  got={val:10.5g}  err={rel:+6.2f}%")

    # Stage 2
    t2 = time.time()
    stage2 = generate_stage2(stage1, z_desc, dx_um, stage1_params, stage2_params, time_budget=270.0)
    print(f"\nStage 2 generated in {time.time() - t2:.2f}s", flush=True)

    m2 = compute_all_params(stage2, dx_um)
    _, cx2, cy2 = plane_coeffs(stage2)
    corr = float(np.corrcoef(stage1.ravel(), stage2.ravel())[0, 1])

    print(f"\n--- Stage 2 Verification (corr={corr:.4f}, tilt cx={cx2:.2e}, cy={cy2:.2e}) ---")
    all_targets = {}
    all_targets.update(stage1_params)
    all_targets.update(stage2_params)
    for k, tgt in all_targets.items():
        val = m2[k]
        rel = (val - tgt) / max(abs(tgt), 1e-12) * 100.0
        print(f"  {k:5s}: target={tgt:10.5g}  got={val:10.5g}  err={rel:+6.2f}%")

    # Save outputs
    t_save = time.time()
    np.savetxt(os.path.join(output_dir, "stage1.csv"), stage1, delimiter=",", fmt="%.7g")
    np.savetxt(os.path.join(output_dir, "stage2.csv"), stage2, delimiter=",", fmt="%.7g")
    print(f"\nSaved CSVs in {time.time() - t_save:.2f}s. Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
```


