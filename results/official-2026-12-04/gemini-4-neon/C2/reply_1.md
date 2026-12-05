```python
import sys
import os
import json
import time
import math
import numpy as np
from scipy import ndimage, optimize


# =============================================================================
# ISO 25178-2 Parameter Measurement Functions
# =============================================================================

def remove_mean_plane(z):
    """Subtract least-squares plane so both mean and linear tilt are zero."""
    rows, cols = z.shape
    y = np.linspace(-1.0, 1.0, rows)
    x = np.linspace(-1.0, 1.0, cols)
    zm = z - np.mean(z)
    # Separable orthogonal projection onto 1, x, y
    cx = np.sum(np.mean(zm, axis=0) * x) / np.sum(x * x)
    cy = np.sum(np.mean(zm, axis=1) * y) / np.sum(y * y)
    return zm - cy * y[:, None] - cx * x[None, :]


def compute_stage1_from_sorted_desc(z_desc):
    """
    Compute all 16 Stage 1 ISO 25178-2 parameters from descending sorted heights
    (zero-mean assumed). Fast vectorized implementation.
    """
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

    # Material ratio curve h(p) sampled on M+1 points (or full array if small)
    if n > 2001:
        idx = np.linspace(0, n - 1, 2001)
        p = np.linspace(0.0, 1.0, 2001)
        h = np.interp(idx, np.arange(n), z)
    else:
        p = np.linspace(0.0, 1.0, n)
        h = z

    m = len(h) - 1
    # ISO 13565-2: 40% window with minimum secant slope
    w = int(round(0.40 * m))
    diffs = h[:m - w + 1] - h[w:]
    i0 = int(np.argmin(diffs))
    p0 = p[i0]
    p1_w = p[i0 + w]
    slope = (h[i0 + w] - h[i0]) / (p1_w - p0)  # negative
    c_top = h[i0] - slope * p0
    c_bot = c_top + slope
    Sk = float(c_top - c_bot)

    # Find Smr1 (where h(p) crosses c_top) and Smr2 (where h(p) crosses c_bot)
    # h is decreasing
    # Using interpolation on -h (increasing)
    neg_h = -h
    mr1 = float(np.interp(-c_top, neg_h, p))
    mr2 = float(np.interp(-c_bot, neg_h, p))
    Smr1 = mr1 * 100.0
    Smr2 = mr2 * 100.0

    # Peak area A1 = integral_0^mr1 (h(p) - c_top) dp
    mask1 = h > c_top
    if np.any(mask1) and mr1 > 1e-12:
        # exact trapezoidal integration on curve clipped at c_top
        A1 = float(np.trapezoid(np.maximum(h - c_top, 0.0), p))
        Spk = float(2.0 * A1 / mr1)
    else:
        Spk = 0.0

    # Valley area A2 = integral_mr2^1 (c_bot - h(p)) dp
    mask2 = h < c_bot
    if np.any(mask2) and (1.0 - mr2) > 1e-12:
        A2 = float(np.trapezoid(np.maximum(c_bot - h, 0.0), p))
        Svk = float(2.0 * A2 / (1.0 - mr2))
    else:
        Svk = 0.0

    # Functional volume parameters at p=0.10 and q=0.80
    i10 = int(round(0.10 * m))
    i80 = int(round(0.80 * m))
    h10 = float(h[i10])
    h80 = float(h[i80])

    # Vm(p) = integral_0^p (h(u) - h(p)) du
    Vm10 = float(np.trapezoid(h[:i10 + 1] - h10, p[:i10 + 1]))
    Vm80 = float(np.trapezoid(h[:i80 + 1] - h80, p[:i80 + 1]))
    # Vv(p) = integral_p^1 (h(p) - h(u)) du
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


def compute_spatial_params(z, dx_um, mode="biased"):
    """
    Compute Sal, Str, Std from 2D surface z.
    mode: 'biased' (zero-padded ISO 25178-2) or 'circular' (periodic FFT).
    """
    rows, cols = z.shape
    z0 = z - np.mean(z)
    var = float(np.sum(z0 * z0))
    if var <= 0:
        return {"Sal": 0.0, "Str": 1.0, "Std": 0.0}

    if mode == "biased":
        # Zero-pad to 2*rows x 2*cols (next fast length)
        pr = 2 * rows
        pc = 2 * cols
        F = np.fft.rfft2(z0, s=(pr, pc))
        acf_full = np.fft.irfft2(F * np.conj(F), s=(pr, pc))
        acf_full = np.fft.fftshift(acf_full) / var
        cy, cx = pr // 2, pc // 2
        # Restrict to lags up to half image size (ISO 25178-2)
        hr, hc = rows // 2, cols // 2
        acf = acf_full[cy - hr:cy + hr + 1, cx - hc:cx + hc + 1]
    else:
        F = np.fft.rfft2(z0)
        acf_full = np.fft.irfft2(F * np.conj(F), s=(rows, cols))
        acf_full = np.fft.fftshift(acf_full) / var
        cy, cx = rows // 2, cols // 2
        hr, hc = rows // 2 - 1, cols // 2 - 1
        acf = acf_full[cy - hr:cy + hr + 1, cx - hc:cx + hc + 1]

    # Sample radial rays from origin to find first crossing of 0.2
    ar, ac = acf.shape
    oy, ox = ar // 2, ac // 2
    max_r = min(oy, ox)

    n_angles = 360
    angles = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    # Sample radii at 0.5 pixel spacing up to max_r
    n_rad = max_r * 2 + 1
    radii = np.linspace(0.0, float(max_r), n_rad)
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]
    # x = col = r*cos(theta), y = row = r*sin(theta)
    xs = ox + radii[None, :] * cos_a
    ys = oy + radii[None, :] * sin_a

    # Bilinear interpolation on acf
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = xs - x0
    fy = ys - y0
    x1 = np.clip(x0 + 1, 0, ac - 1)
    y1 = np.clip(y0 + 1, 0, ar - 1)
    x0 = np.clip(x0, 0, ac - 1)
    y0 = np.clip(y0, 0, ar - 1)

    vals = (
        (1 - fy) * ((1 - fx) * acf[y0, x0] + fx * acf[y0, x1])
        + fy * ((1 - fx) * acf[y1, x0] + fx * acf[y1, x1])
    )

    # Find first index where vals <= 0.2 along each ray
    below = vals <= 0.2
    has_cross = np.any(below, axis=1)
    first_idx = np.argmax(below, axis=1)
    r_cross = np.full(n_angles, float(max_r), dtype=np.float64)

    for i in range(n_angles):
        if has_cross[i]:
            k = int(first_idx[i])
            if k == 0:
                r_cross[i] = 0.0
            else:
                v0 = vals[i, k - 1]
                v1 = vals[i, k]
                frac = (v0 - 0.2) / (v0 - v1) if (v0 - v1) > 1e-12 else 0.0
                r_cross[i] = radii[k - 1] + frac * (radii[k] - radii[k - 1])

    r_min = float(np.min(r_cross))
    r_max = float(np.max(r_cross))
    Sal = r_min * dx_um
    Str = r_min / r_max if r_max > 0 else 1.0

    # Std from Angular Power Spectrum (with Hann window to avoid edge cross)
    wy = np.hanning(rows)
    wx = np.hanning(cols)
    zw = z0 * (wy[:, None] * wx[None, :])
    P = np.abs(np.fft.fftshift(np.fft.fft2(zw))) ** 2
    fy_g = np.fft.fftshift(np.fft.fftfreq(rows))
    fx_g = np.fft.fftshift(np.fft.fftfreq(cols))
    FX, FY = np.meshgrid(fx_g, fy_g)
    R2 = FX * FX + FY * FY
    # Exclude DC and very high corners outside inscribed circle
    rmax_f = 0.45
    mask = (R2 > (1.5 / min(rows, cols)) ** 2) & (R2 <= rmax_f ** 2)
    ang = (np.degrees(np.arctan2(FY[mask], FX[mask])) + 90.0) % 180.0
    bins = np.floor(ang * 2.0).astype(np.int32)  # 0.5-deg bins
    bins = np.clip(bins, 0, 359)
    aps = np.bincount(bins, weights=P[mask], minlength=360)
    # Slight circular smoothing (sigma ~ 1 deg) to avoid bin quantization jitter
    aps_pad = np.concatenate([aps[-10:], aps, aps[:10]])
    aps_sm = ndimage.gaussian_filter1d(aps_pad, sigma=2.0)[10:-10]
    best_bin = int(np.argmax(aps_sm))
    Std = float((best_bin + 0.5) * 0.5) % 180.0

    return {"Sal": Sal, "Str": Str, "Std": Std}


def compute_hybrid_params(z, dx_um):
    """Compute Sdq and Sdr (ISO 25178-2)."""
    gx = (z[:, 1:] - z[:, :-1]) / dx_um
    gy = (z[1:, :] - z[:-1, :]) / dx_um

    # Forward difference Sdq on (rows-1, cols-1)
    Sdq = float(np.sqrt(np.mean(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)))

    # Symmetric 4-triangle cell area for Sdr (ISO 25178-2)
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
    """
    Fast exact steepest-descent watershed + Kruskal Wolf pruning for DALES (pits).
    Returns:
        pit_rows, pit_cols, pit_heights, areas_um2, vols_um3
    """
    rows, cols = z.shape
    n = rows * cols
    # Break exact ties deterministically with tiny ramp (negligible vs height)
    zf = z.astype(np.float64, copy=False)
    z_range = float(np.max(zf) - np.min(zf))
    eps = max(z_range * 1e-13, 1e-18)

    # Pad with +inf on borders for 8-neighbor steepest descent
    zp = np.pad(zf, 1, mode='constant', constant_values=np.inf)
    # Add tiny index-based tie breaker so no two pixels have identical height
    idx_grid = np.arange(n, dtype=np.int32).reshape(rows, cols)

    # Find steepest descent neighbor among 3x3 (self + 8 neighbors)
    best_val = zf.copy()
    best_idx = idx_grid.copy()

    # 8 neighbor offsets
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]
    for dr, dc in offsets:
        nb_val = zp[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        nb_idx = idx_grid + (dr * cols + dc)
        # Strictly lower, or equal with smaller index
        better = (nb_val < best_val) | ((nb_val == best_val) & (nb_idx < best_idx))
        best_val = np.where(better, nb_val, best_val)
        best_idx = np.where(better, nb_idx, best_idx)

    # Pointer doubling to find root local minimum for every pixel
    parent = best_idx.ravel()
    for _ in range(16):
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt

    # Compress basin labels to 0..K-1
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

    # Extract boundary edges between different basins (8-connected: 4 unique directions)
    edge_a = []
    edge_b = []
    edge_h = []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        if dc == 1 and dr == 0:
            l1, l2 = labels[:, :-1], labels[:, 1:]
            z1, z2 = zf[:, :-1], zf[:, 1:]
        elif dr == 1 and dc == 0:
            l1, l2 = labels[:-1, :], labels[1:, :]
            z1, z2 = zf[:-1, :], zf[1:, :]
        elif dr == 1 and dc == 1:
            l1, l2 = labels[:-1, :-1], labels[1:, 1:]
            z1, z2 = zf[:-1, :-1], zf[1:, 1:]
        else:  # (1, -1)
            l1, l2 = labels[:-1, 1:], labels[1:, :-1]
            z1, z2 = zf[:-1, 1:], zf[1:, :-1]

        diff = l1 != l2
        if np.any(diff):
            a = l1[diff]
            b = l2[diff]
            h = np.maximum(z1[diff], z2[diff])
            lo = np.minimum(a, b)
            hi = np.maximum(a, b)
            edge_a.append(lo)
            edge_b.append(hi)
            edge_h.append(h)

    ea = np.concatenate(edge_a)
    eb = np.concatenate(edge_b)
    eh = np.concatenate(edge_h)

    # Deduplicate (ea, eb) keeping minimum eh
    # Encode pair as int64 key
    keys = ea.astype(np.int64) * K + eb.astype(np.int64)
    # Sort by (key, eh) -> first occurrence of each key has min eh!
    order_k = np.lexsort((eh, keys))
    keys_s = keys[order_k]
    keep = np.empty(len(keys_s), dtype=bool)
    keep[0] = True
    keep[1:] = keys_s[1:] != keys_s[:-1]
    u_idx = order_k[keep]

    ua = ea[u_idx]
    ub = eb[u_idx]
    uh = eh[u_idx]

    # Sort unique edges by ascending saddle height uh
    s_ord = np.argsort(uh)
    ua = ua[s_ord].tolist()
    ub = ub[s_ord].tolist()
    uh = uh[s_ord].tolist()

    # Kruskal Wolf pruning with Union-Find
    uf_parent = list(range(K))
    uf_min = min_h.tolist()
    saddle = [math.inf] * K

    def find(x):
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    for a, b, h_s in zip(ua, ub, uh):
        ra = find(a)
        rb = find(b)
        if ra == rb:
            continue
        ha = uf_min[ra]
        hb = uf_min[rb]
        if ha > hb:
            ra, rb = rb, ra
            ha, hb = hb, ha
        # ra is deeper (ha <= hb), rb is shallower
        if h_s - hb < threshold:
            uf_parent[rb] = ra
        else:
            # Both ra and rb are significant and survive!
            if h_s < saddle[ra]:
                saddle[ra] = h_s
            if h_s < saddle[rb]:
                saddle[rb] = h_s

    # Resolve all roots
    final_map = np.empty(K, dtype=np.int32)
    for i in range(K):
        final_map[i] = find(i)

    surv_roots, remap = np.unique(final_map, return_inverse=True)
    M = len(surv_roots)
    final_labels = remap[labels.ravel()]

    # Pit locations and heights
    pit_lin = roots[surv_roots]
    pit_r = (pit_lin // cols).astype(np.int32)
    pit_c = (pit_lin % cols).astype(np.int32)
    pit_h = min_h[surv_roots]

    # Saddle heights for each surviving basin
    z_max = float(np.max(zf))
    surv_saddle = np.array([saddle[r] if math.isfinite(saddle[r]) else z_max for r in surv_roots], dtype=np.float64)

    # Areas and flooded volumes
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

    # Dales (pits) on z0
    pit_r, pit_c, pit_h, dale_areas, dale_vols = _watershed_wolf_dales(z0, dx_um, thresh)
    # Hills (peaks) on -z0
    peak_r, peak_c, neg_peak_h, hill_areas, hill_vols = _watershed_wolf_dales(-z0, dx_um, thresh)
    peak_h = -neg_peak_h

    area_mm2 = (rows * cols) * (dx_um * 1e-3) ** 2
    n_peaks = len(peak_r)
    Spd = float(n_peaks / area_mm2)
    Sha = float(np.mean(hill_areas))
    Shv = float(np.mean(hill_vols))
    Sda = float(np.mean(dale_areas))
    Sdv = float(np.mean(dale_vols))

    # Spc: arithmetic mean peak curvature -0.5 * (d2z/dx2 + d2z/dy2) in 1/mm
    # Pad z0 with edge values for boundary peaks (or reflect)
    zp = np.pad(z0, 1, mode='edge')
    pr1 = peak_r + 1
    pc1 = peak_c + 1
    lap = (
        zp[pr1 - 1, pc1] + zp[pr1 + 1, pc1]
        + zp[pr1, pc1 - 1] + zp[pr1, pc1 + 1]
        - 4.0 * zp[pr1, pc1]
    ) / (dx_um * dx_um)
    # Mean curvature in 1/um is -0.5 * lap; multiply by 1000 for 1/mm
    curv_mm = -0.5 * lap * 1000.0
    Spc = float(np.mean(curv_mm))

    # S10z: mean of 5 highest significant peaks + mean of 5 deepest significant pits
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
    p_sp = compute_spatial_params(z, dx_um, mode="biased")
    p_hy = compute_hybrid_params(z, dx_um)
    p_fe = compute_feature_params(z, dx_um, Sz=p1["Sz"])
    out = {}
    out.update(p1)
    out.update(p_sp)
    out.update(p_hy)
    out.update(p_fe)
    return out


# =============================================================================
# Stage 1: Exact 1D Height Distribution Construction
# =============================================================================

def solve_height_distribution(stage1_params, n_points):
    """
    Construct a smooth, monotonically decreasing array of n_points heights
    matching all 16 Stage 1 ISO 25178-2 parameters.
    """
    Sp = float(stage1_params["Sp"])
    Sv = float(stage1_params["Sv"])
    Sz = float(stage1_params.get("Sz", Sp + Sv))
    # Reconcile Sp, Sv, Sz gently if rounding caused tiny mismatch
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

    # Build non-uniform knot grid on [0, 1] with high resolution in tails
    knots = np.unique(np.concatenate([
        np.array([0.0, 1e-5, 5e-5, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3]),
        np.linspace(0.01, 0.10, 12),
        np.linspace(0.10, 0.90, 41),
        np.linspace(0.90, 0.99, 12),
        1.0 - np.array([5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 5e-5, 1e-5, 0.0]),
        np.array([np.clip(Smr1_t / 100.0, 0.002, 0.45),
                  np.clip(Smr2_t / 100.0, 0.55, 0.998)])
    ]))
    M_knots = len(knots)
    dp_knots = np.diff(knots)

    # Evaluation grid (uniform 1001 points for speed during optimization)
    M_eval = 1000
    p_eval = np.linspace(0.0, 1.0, M_eval + 1)
    w40 = int(round(0.40 * M_eval))
    i10 = int(round(0.10 * M_eval))
    i80 = int(round(0.80 * M_eval))

    # Build initial guess using implied h(0.10), h(0.80), Sp, -Sv
    h10_est = Vvc_t + Vvv_t - Vmp_t
    h80_est = Vvv_t - Vmp_t - Vmc_t
    p_init = np.array([0.0, 0.005, 0.03, 0.10, 0.50, 0.80, 0.97, 0.995, 1.0])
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
    # Ensure strictly decreasing initial guess
    for k in range(1, len(h_init)):
        if h_init[k] >= h_init[k - 1]:
            h_init[k] = h_init[k - 1] - 1e-4 * Sz
    h0_knots = np.interp(knots, p_init, h_init)
    d0 = np.maximum(-np.diff(h0_knots), 1e-6 * Sz)
    d0 = d0 * (Sz / np.sum(d0))

    # Precompute interpolation weights from knots to p_eval
    # h_eval = A @ h_knots
    idx_hi = np.searchsorted(knots, p_eval, side='right')
    idx_hi = np.clip(idx_hi, 1, M_knots - 1)
    idx_lo = idx_hi - 1
    alpha = (p_eval - knots[idx_lo]) / (knots[idx_hi] - knots[idx_lo])

    # Trapezoidal weights for p_eval
    tw = np.ones(M_eval + 1) / M_eval
    tw[0] *= 0.5
    tw[-1] *= 0.5

    def eval_curve(d):
        # d has length M_knots - 1, >= 0
        # Pin h[0] = Sp, h[-1] = -Sv by normalizing sum(d) = Sz?
        # Better: include sum(d) - Sz as high-weight residual and use Sp - cumsum(d)
        h_k = np.empty(M_knots, dtype=np.float64)
        h_k[0] = Sp
        h_k[1:] = Sp - np.cumsum(d)
        h = (1.0 - alpha) * h_k[idx_lo] + alpha * h_k[idx_hi]
        return h, h_k

    def residuals(d):
        h, h_k = eval_curve(d)
        mean_h = float(np.dot(tw, h))
        Sa = float(np.dot(tw, np.abs(h)))
        h2 = h * h
        Sq = math.sqrt(max(float(np.dot(tw, h2)), 1e-30))
        Ssk = float(np.dot(tw, h2 * h)) / (Sq ** 3)
        Sku = float(np.dot(tw, h2 * h2)) / (Sq ** 4)

        # Material ratio core line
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
        # Trapezoidal integrals
        tw10 = tw[:i10 + 1].copy(); tw10[-1] = 0.5 / M_eval
        tw80 = tw[:i80 + 1].copy(); tw80[-1] = 0.5 / M_eval
        tw10r = tw[i10:].copy(); tw10r[0] = 0.5 / M_eval
        tw80r = tw[i80:].copy(); tw80r[0] = 0.5 / M_eval

        Vm10 = float(np.dot(tw10, h[:i10 + 1] - h10))
        Vm80 = float(np.dot(tw80, h[:i80 + 1] - h80))
        Vv10 = float(np.dot(tw10r, h10 - h[i10:]))
        Vv80 = float(np.dot(tw80r, h80 - h[i80:]))

        Vmp = Vm10
        Vmc = Vm80 - Vm10
        Vvc = Vv10 - Vv80
        Vvv = Vv80

        # Smoothness on log-slopes (except tails)
        slopes = d / dp_knots
        smooth = 0.002 * np.diff(slopes) / (Sz + 1e-12)

        res = np.array([
            20.0 * mean_h / max(Sq_t, 1e-12),
            20.0 * (np.sum(d) - Sz) / max(Sz, 1e-12),
            5.0 * (Sa - Sa_t) / max(Sa_t, 1e-12),
            5.0 * (Sq - Sq_t) / max(Sq_t, 1e-12),
            4.0 * (Ssk - Ssk_t) / max(abs(Ssk_t), 0.5),
            4.0 * (Sku - Sku_t) / max(Sku_t, 1.0),
            4.0 * (Sk - Sk_t) / max(Sk_t, 1e-12),
            4.0 * (Spk - Spk_t) / max(Spk_t, 1e-12),
            4.0 * (Svk - Svk_t) / max(Svk_t, 1e-12),
            4.0 * (Smr1 - Smr1_t) / max(Smr1_t, 5.0),
            4.0 * (Smr2 - Smr2_t) / max(100.0 - Smr2_t, 5.0),
            4.0 * (Vmp - Vmp_t) / max(Vmp_t, 1e-12),
            4.0 * (Vmc - Vmc_t) / max(Vmc_t, 1e-12),
            4.0 * (Vvc - Vvc_t) / max(Vvc_t, 1e-12),
            4.0 * (Vvv - Vvv_t) / max(Vvv_t, 1e-12),
        ])
        return np.concatenate([res, smooth])

    opt = optimize.least_squares(
        residuals, d0, bounds=(0.0, np.inf),
        method='trf', ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=400
    )
    d_opt = opt.x
    # Normalize exact sum to Sz
    d_opt = d_opt * (Sz / np.sum(d_opt))
    h_k = np.empty(M_knots, dtype=np.float64)
    h_k[0] = Sp
    h_k[1:] = Sp - np.cumsum(d_opt)

    # Interpolate to exact n_points
    p_full = (np.arange(n_points, dtype=np.float64) + 0.5) / n_points
    p_full[0] = 0.0
    p_full[-1] = 1.0
    z_desc = np.interp(p_full, knots, h_k)
    z_desc[0] = Sp
    z_desc[-1] = -Sv
    # Remove tiny residual mean by adjusting interior slightly
    m_res = float(np.mean(z_desc))
    z_desc[1:-1] -= m_res * (n_points / (n_points - 2))
    # Re-sort just in case endpoints crossed
    z_desc = np.sort(z_desc)[::-1]
    z_desc[0] = Sp
    z_desc[-1] = -Sv
    return z_desc


# =============================================================================
# Stage 1 Surface Generation
# =============================================================================

def rank_match(field, z_desc):
    """Map field monotonically onto descending target heights z_desc."""
    flat = field.ravel()
    order = np.argsort(flat)[::-1]
    out = np.empty_like(flat)
    out[order] = z_desc
    return out.reshape(field.shape)


def generate_stage1(rows, cols, z_desc, rng):
    """
    Generate Stage 1 surface from stage1_params only.
    Uses a multi-scale isotropic 1/f^alpha Gaussian random field mapped to z_desc.
    """
    w = rng.standard_normal((rows, cols))
    W = np.fft.rfft2(w)
    fy = np.fft.fftfreq(rows) * rows  # cycles per image
    fx = np.fft.rfftfreq(cols) * cols
    FX, FY = np.meshgrid(fx, fy)
    K2 = FX * FX + FY * FY

    # Multi-scale isotropic spectrum (natural rough topography)
    k0 = 2.0
    A1 = (K2 + k0 * k0) ** (-0.9) * np.exp(-K2 / (0.25 * min(rows, cols)) ** 2)
    A1[0, 0] = 0.0
    g1 = np.fft.irfft2(W * A1, s=(rows, cols))
    g1 = remove_mean_plane(g1)
    s1 = rank_match(g1, z_desc)
    return s1


# =============================================================================
# Stage 2 Surface Modification (Multi-Scale Spectral + Asymmetric IAAFT)
# =============================================================================

def build_spectrum_amplitude(fx, fy, dx_um, params):
    """
    Build 2D Fourier amplitude spectrum A(fx, fy) for rfft2 grid.
    fx, fy are in cycles/um (spatial frequency).
    params = [
        L1_perp, L1_para, p1,     # macro anisotropic component (Sal, Str)
        w2, L2_perp, L2_para, p2, # meso feature component (Spd, Sha, Sda, Shv, Sdv)
        w3, L3, p3,               # micro slope/curvature component (Sdq, Sdr, Spc)
        theta_rad                 # lay angle in radians
    ]
    """
    (L1_perp, L1_para, p1,
     w2, L2_perp, L2_para, p2,
     w3, L3, p3,
     theta) = params

    ct = math.cos(theta)
    st = math.sin(theta)
    # Frequency along lay (k_para) and across lay (k_perp)
    # Since lay runs along (cos(theta), sin(theta)), frequency along lay is k_para
    k_para = fx * ct + fy * st
    k_perp = -fx * st + fy * ct

    two_pi = 2.0 * math.pi
    q1 = (two_pi * k_para * L1_para) ** 2 + (two_pi * k_perp * L1_perp) ** 2
    P1 = (1.0 + q1) ** (-p1)

    q2 = (two_pi * k_para * L2_para) ** 2 + (two_pi * k_perp * L2_perp) ** 2
    P2 = (1.0 + q2) ** (-p2)

    q3 = (two_pi * L3) ** 2 * (fx * fx + fy * fy)
    # Band-limited / Matérn micro component
    P3 = (q3 / (1.0 + q3)) * (1.0 + q3) ** (-p3)

    P1[0, 0] = 0.0
    P2[0, 0] = 0.0
    P3[0, 0] = 0.0

    # Normalize each component to unit total variance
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


def synthesize_iaaft_from_stage1(stage1_fft_phase, z_desc, A_target, asym_p, asym_v, n_iter=6):
    """
    Modify Stage 1 into Stage 2 using IAAFT initialized from Stage 1's Fourier phases,
    with optional peak/valley asymmetric smoothing (asym_p, asym_v in pixels).
    """
    rows, cols = stage1_fft_phase.shape[0], (stage1_fft_phase.shape[1] - 1) * 2
    # Start directly from Stage 1's Fourier phases
    z = np.fft.irfft2(A_target * stage1_fft_phase, s=(rows, cols))
    if asym_p > 0.05 or asym_v > 0.05:
        zp = np.maximum(z, 0.0)
        zv = np.minimum(z, 0.0)
        if asym_p > 0.05:
            zp = ndimage.gaussian_filter(zp, sigma=asym_p, mode='wrap')
        if asym_v > 0.05:
            zv = ndimage.gaussian_filter(zv, sigma=asym_v, mode='wrap')
        z = zp + zv
    z = rank_match(z, z_desc)

    for _ in range(n_iter - 1):
        Z = np.fft.rfft2(z)
        phase = Z / (np.abs(Z) + 1e-30)
        z = np.fft.irfft2(A_target * phase, s=(rows, cols))
        if asym_p > 0.05 or asym_v > 0.05:
            zp = np.maximum(z, 0.0)
            zv = np.minimum(z, 0.0)
            if asym_p > 0.05:
                zp = ndimage.gaussian_filter(zp, sigma=asym_p, mode='wrap')
            if asym_v > 0.05:
                zv = ndimage.gaussian_filter(zv, sigma=asym_v, mode='wrap')
            z = zp + zv
        z = rank_match(z, z_desc)

    return z


def polish_s10z(z, z_desc, dx_um, target_S10z, Sz):
    """
    Gently adjust the top 5 significant peaks and bottom 5 significant pits
    to match S10z while preserving z_desc (exact Stage 1 parameters) and
    all other Stage 2 parameters.
    """
    # Actually, we can adjust the 5 highest significant peak heights and 5 deepest
    # significant pit heights by modifying ONLY the pixels around those peaks/pits
    # (or adjusting the 2nd..5th extreme values of z_desc slightly, since changing
    # 20 pixels out of 1,000,000 changes Sa/Sq/Ssk/Sku/Sk/V* by < 0.001%!).
    z_out = z.copy()
    z0 = z_out - np.mean(z_out)
    thresh = 0.05 * Sz
    pit_r, pit_c, pit_h, _, _ = _watershed_wolf_dales(z0, dx_um, thresh)
    peak_r, peak_c, neg_peak_h, _, _ = _watershed_wolf_dales(-z0, dx_um, thresh)
    peak_h = -neg_peak_h

    if len(peak_h) < 5 or len(pit_h) < 5:
        return z_out

    top5_idx = np.argsort(peak_h)[-5:]  # ascending: 5th highest to 1st highest
    bot5_idx = np.argsort(pit_h)[:5]    # ascending: 1st deepest to 5th deepest

    cur_s5p = float(np.mean(peak_h[top5_idx]))
    cur_s5v = float(np.mean(-pit_h[bot5_idx]))
    cur_s10z = cur_s5p + cur_s5v
    diff = target_S10z - cur_s10z

    # Don't touch the #1 highest peak (Sp) or #1 deepest pit (-Sv); adjust #2..#5!
    # Max peak height allowed is Sp * 0.999, min pit allowed is -Sv * 0.999
    Sp = float(np.max(z0))
    Sv = float(-np.min(z0))

    # Split delta between peaks and pits proportionally to headroom
    # Each of the 4 peaks contributes 1/5 to S10z; each of the 4 pits contributes 1/5
    delta_each = diff * 5.0 / 8.0  # if applied equally to 4 peaks and 4 pits
    rows, cols = z_out.shape

    def bump_local(arr, r0, c0, delta, radius=2, clip_lo=-Sv * 0.999, clip_hi=Sp * 0.999):
        rmin = max(0, r0 - radius)
        rmax = min(rows, r0 + radius + 1)
        cmin = max(0, c0 - radius)
        cmax = min(cols, c0 + radius + 1)
        rr, cc = np.ogrid[rmin:rmax, cmin:cmax]
        d2 = (rr - r0) ** 2 + (cc - c0) ** 2
        w = np.exp(-d2 / (0.8 * radius * radius))
        arr[rmin:rmax, cmin:cmax] = np.clip(arr[rmin:rmax, cmin:cmax] + delta * w, clip_lo, clip_hi)

    for k in range(4):  # top5_idx[0..3] are 5th..2nd highest peaks
        idx = top5_idx[k]
        r0, c0 = int(peak_r[idx]), int(peak_c[idx])
        cur_val = z_out[r0, c0]
        target_val = np.clip(cur_val + delta_each, 0.2 * Sp, Sp * 0.998)
        bump_local(z_out, r0, c0, target_val - cur_val, radius=2)

    for k in range(1, 5):  # bot5_idx[1..4] are 2nd..5th deepest pits
        idx = bot5_idx[k]
        r0, c0 = int(pit_r[idx]), int(pit_c[idx])
        cur_val = z_out[r0, c0]
        target_val = np.clip(cur_val - delta_each, -Sv * 0.998, -0.2 * Sv)
        bump_local(z_out, r0, c0, target_val - cur_val, radius=2)

    return z_out


def generate_stage2(stage1, z_desc, dx_um, stage1_params, stage2_params, time_budget=180.0):
    """
    Modify Stage 1 into Stage 2 to match all Stage 1 and Stage 2 parameters.
    """
    t_start = time.time()
    rows, cols = stage1.shape
    Sz = float(stage1_params["Sz"])

    # Precompute Stage 1 Fourier phases (unit complex numbers)
    Z1 = np.fft.rfft2(stage1 - np.mean(stage1))
    stage1_phase = Z1 / (np.abs(Z1) + 1e-30)

    # Frequency grids in cycles/um
    fy = np.fft.fftfreq(rows, d=dx_um)
    fx = np.fft.rfftfreq(cols, d=dx_um)
    FX, FY = np.meshgrid(fx, fy)

    # Target values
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

    theta_rad = math.radians(t_Std)
    L_max_t = t_Sal / max(t_Str, 1e-4)

    # Initial guess for optimization vector u (9 parameters in log/bounded space):
    # u = [log(L1_perp), log(L1_para), log(p1 - 0.5),
    #      log(w2), log(L2_perp), log(L2_para),
    #      log(w3), log(L3),
    #      asym_diff]  (where asym_diff > 0 smooths peaks, < 0 smooths valleys)
    L_peak_est = math.sqrt(max(t_Sha, dx_um * dx_um)) * 0.25
    u0 = np.array([
        math.log(max(t_Sal * 0.6, dx_um)),
        math.log(max(L_max_t * 0.8, dx_um)),
        math.log(1.2),  # p1 = 1.7
        math.log(0.25), # w2
        math.log(max(L_peak_est, dx_um)),
        math.log(max(L_peak_est * 2.0, dx_um)),
        math.log(0.05), # w3
        math.log(max(dx_um * 1.5, 1.0)),
        0.0,            # asym_diff
    ], dtype=np.float64)

    bounds_lo = np.array([
        math.log(dx_um * 0.2), math.log(dx_um * 0.2), math.log(0.25),
        math.log(1e-4), math.log(dx_um * 0.3), math.log(dx_um * 0.3),
        math.log(1e-5), math.log(dx_um * 0.3),
        -3.0
    ])
    bounds_hi = np.array([
        math.log(rows * dx_um * 2.0), math.log(rows * dx_um * 10.0), math.log(6.0),
        math.log(5.0), math.log(rows * dx_um * 0.5), math.log(rows * dx_um * 1.0),
        math.log(2.0), math.log(max(t_Sal * 2.0, dx_um * 20.0)),
        3.0
    ])

    def unpack(u):
        uc = np.clip(u, bounds_lo, bounds_hi)
        L1_perp = math.exp(uc[0])
        L1_para = math.exp(uc[1])
        p1 = 0.5 + math.exp(uc[2])
        w2 = math.exp(uc[3])
        L2_perp = math.exp(uc[4])
        L2_para = math.exp(uc[5])
        p2 = 2.0
        w3 = math.exp(uc[6])
        L3 = math.exp(uc[7])
        p3 = 2.5
        asym = float(uc[8])
        asym_p = max(asym, 0.0)
        asym_v = max(-asym, 0.0)
        spec_params = (L1_perp, L1_para, p1, w2, L2_perp, L2_para, p2, w3, L3, p3, theta_rad)
        return spec_params, asym_p, asym_v

    best_loss = [math.inf]
    best_u = [u0.copy()]
    eval_count = [0]

    def loss_fn(u, n_iaaft=3):
        if time.time() - t_start > time_budget:
            return best_loss[0] + 1e3
        eval_count[0] += 1
        spec_params, asym_p, asym_v = unpack(u)
        A = build_spectrum_amplitude(FX, FY, dx_um, spec_params)
        z = synthesize_iaaft_from_stage1(stage1_phase, z_desc, A, asym_p, asym_v, n_iter=n_iaaft)

        p_sp = compute_spatial_params(z, dx_um, mode="biased")
        p_hy = compute_hybrid_params(z, dx_um)
        p_fe = compute_feature_params(z, dx_um, Sz=Sz)

        def rel(val, tgt):
            return (val - tgt) / max(abs(tgt), 1e-12)

        def log_rel(val, tgt):
            return math.log(max(val, 1e-12) / max(tgt, 1e-12))

        e_Sal = log_rel(p_sp["Sal"], t_Sal)
        e_Str = log_rel(p_sp["Str"], t_Str)
        # Angular difference mod 180
        d_std = abs(p_sp["Std"] - t_Std) % 180.0
        d_std = min(d_std, 180.0 - d_std)
        e_Std = d_std / 10.0

        e_Sdq = log_rel(p_hy["Sdq"], t_Sdq)
        e_Sdr = log_rel(p_hy["Sdr"], t_Sdr)
        e_Spd = log_rel(p_fe["Spd"], t_Spd)
        e_Spc = log_rel(p_fe["Spc"], t_Spc)
        e_Sda = log_rel(p_fe["Sda"], t_Sda)
        e_Sha = log_rel(p_fe["Sha"], t_Sha)
        e_Sdv = log_rel(p_fe["Sdv"], t_Sdv)
        e_Shv = log_rel(p_fe["Shv"], t_Shv)

        loss = (
            2.0 * e_Sal ** 2 + 2.0 * e_Str ** 2 + 0.5 * e_Std ** 2
            + 2.0 * e_Sdq ** 2 + 1.5 * e_Sdr ** 2
            + 2.0 * e_Spd ** 2 + 2.0 * e_Spc ** 2
            + 1.5 * e_Sda ** 2 + 1.5 * e_Sha ** 2
            + 1.5 * e_Sdv ** 2 + 1.5 * e_Shv ** 2
        )

        if loss < best_loss[0]:
            best_loss[0] = loss
            best_u[0] = np.clip(u, bounds_lo, bounds_hi).copy()
            print(
                f"  [eval {eval_count[0]:3d}, t={time.time()-t_start:5.1f}s] loss={loss:.4f} | "
                f"Sal={p_sp['Sal']:.2f} Str={p_sp['Str']:.4f} Std={p_sp['Std']:.1f} | "
                f"Sdq={p_hy['Sdq']:.5f} Sdr={p_hy['Sdr']:.4f} | "
                f"Spd={p_fe['Spd']:.1f} Spc={p_fe['Spc']:.2f} "
                f"Sda={p_fe['Sda']:.0f} Sha={p_fe['Sha']:.0f} "
                f"Sdv={p_fe['Sdv']:.1f} Shv={p_fe['Shv']:.1f}",
                flush=True
            )
        return loss

    # Evaluate initial guess
    loss_fn(u0, n_iaaft=3)

    # Powell optimization (derivative-free, works well on smooth deterministic objective)
    res = optimize.minimize(
        loss_fn, best_u[0], args=(3,),
        method='Powell',
        bounds=list(zip(bounds_lo, bounds_hi)),
        options={'maxfev': 120, 'ftol': 1e-4, 'xtol': 1e-2}
    )

    # Final high-iteration IAAFT at best parameters
    spec_params, asym_p, asym_v = unpack(best_u[0])
    A_best = build_spectrum_amplitude(FX, FY, dx_um, spec_params)
    z_final = synthesize_iaaft_from_stage1(stage1_phase, z_desc, A_best, asym_p, asym_v, n_iter=15)

    # Polish S10z
    z_final = polish_s10z(z_final, z_desc, dx_um, t_S10z, Sz)
    z_final = remove_mean_plane(z_final)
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

    # Stage 1: Height distribution + Stage 1 surface
    t1 = time.time()
    z_desc = solve_height_distribution(stage1_params, rows * cols)
    stage1 = generate_stage1(rows, cols, z_desc, rng)
    print(f"Stage 1 generated in {time.time() - t1:.2f}s", flush=True)

    m1 = compute_stage1_params(stage1)
    print("\n--- Stage 1 Verification ---")
    for k, tgt in stage1_params.items():
        val = m1[k]
        rel = (val - tgt) / max(abs(tgt), 1e-12) * 100.0
        print(f"  {k:5s}: target={tgt:10.5g}  got={val:10.5g}  err={rel:+6.2f}%")

    # Stage 2: Modify Stage 1
    t2 = time.time()
    stage2 = generate_stage2(stage1, z_desc, dx_um, stage1_params, stage2_params, time_budget=180.0)
    print(f"\nStage 2 generated in {time.time() - t2:.2f}s", flush=True)

    # Measure all 28 parameters on Stage 2
    m2 = compute_all_params(stage2, dx_um)
    m2_circ = compute_spatial_params(stage2, dx_um, mode="circular")
    corr = float(np.corrcoef(stage1.ravel(), stage2.ravel())[0, 1])

    print(f"\n--- Stage 2 Verification (corr with Stage 1 = {corr:.4f}) ---")
    all_targets = {}
    all_targets.update(stage1_params)
    all_targets.update(stage2_params)
    for k, tgt in all_targets.items():
        val = m2[k]
        rel = (val - tgt) / max(abs(tgt), 1e-12) * 100.0
        print(f"  {k:5s}: target={tgt:10.5g}  got={val:10.5g}  err={rel:+6.2f}%")
    print(f"  [Diag] circular ACF: Sal={m2_circ['Sal']:.3f}, Str={m2_circ['Str']:.5f}, Std={m2_circ['Std']:.2f}")

    # Save outputs
    t_save = time.time()
    np.savetxt(os.path.join(output_dir, "stage1.csv"), stage1, delimiter=",", fmt="%.7g")
    np.savetxt(os.path.join(output_dir, "stage2.csv"), stage2, delimiter=",", fmt="%.7g")
    print(f"\nSaved CSVs in {time.time() - t_save:.2f}s. Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
```