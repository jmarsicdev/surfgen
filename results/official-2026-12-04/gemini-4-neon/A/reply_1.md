```python
import sys
import os
import json
import time
import math
import numpy as np
from scipy import fft as sp_fft
from scipy import optimize, interpolate, ndimage


# =============================================================================
# ISO 25178-2 Parameter Measurement
# =============================================================================

def compute_stage1_params(z):
    """Compute all 16 ISO 25178-2 height & functional/volume parameters."""
    flat = np.asarray(z, dtype=np.float64).ravel()
    n = flat.size
    mean = flat.mean()
    zf = flat - mean

    Sa = float(np.mean(np.abs(zf)))
    m2 = float(np.mean(zf * zf))
    Sq = math.sqrt(m2) if m2 > 0 else 0.0
    if Sq > 0:
        Ssk = float(np.mean(zf ** 3) / (Sq ** 3))
        Sku = float(np.mean(zf ** 4) / (Sq ** 4))
    else:
        Ssk = 0.0
        Sku = 0.0

    # Descending sorted heights for Abbott-Firestone curve
    z_desc = np.sort(zf)[::-1]
    Sp = float(z_desc[0])
    Sv = float(-z_desc[-1])
    Sz = Sp + Sv

    # Evaluate MRC on M uniform quantile points for fast, accurate Sk/Spk/Svk/Smr1/Smr2
    # and exact integration for Vmp, Vmc, Vvc, Vvv
    # Exact indices for 10% and 80%
    p_grid = np.linspace(0.0, 1.0, n)
    idx10 = int(round(0.10 * (n - 1)))
    idx80 = int(round(0.80 * (n - 1)))
    c10 = float(z_desc[idx10])
    c80 = float(z_desc[idx80])

    # Volume parameters (trapezoidal integration on exact samples)
    # Vm(p) = integral_0^p (c(t) - c(p)) dt
    # Vv(p) = integral_p^1 (c(p) - c(t)) dt
    dp = 1.0 / (n - 1)
    # Use trapezoidal rule over slices
    def trapz_uniform(arr):
        if arr.size < 2:
            return 0.0
        return float((np.sum(arr) - 0.5 * (arr[0] + arr[-1])) * dp)

    Vm10 = trapz_uniform(z_desc[:idx10 + 1] - c10)
    Vm80 = trapz_uniform(z_desc[:idx80 + 1] - c80)
    Vv10 = trapz_uniform(c10 - z_desc[idx10:])
    Vv80 = trapz_uniform(c80 - z_desc[idx80:])

    Vmp = Vm10
    Vmc = Vm80 - Vm10
    Vvc = Vv10 - Vv80
    Vvv = Vv80

    # Sk family (ISO 13565-2 / ISO 25178-2)
    # Sample MRC at M=2001 points (0.05% resolution) for fast 40% minimum-secant search
    M = 2001
    p_m = np.linspace(0.0, 1.0, M)
    idx_m = np.round(p_m * (n - 1)).astype(np.int64)
    c_m = z_desc[idx_m]

    win = int(round(0.40 * (M - 1)))  # 800 steps = 40%
    diffs = c_m[:M - win] - c_m[win:]
    i_best = int(np.argmin(diffs))

    # Fit OLS straight line over [i_best, i_best + win]
    pw = p_m[i_best:i_best + win + 1]
    cw = c_m[i_best:i_best + win + 1]
    pw_mean = pw.mean()
    cw_mean = cw.mean()
    slope = float(np.sum((pw - pw_mean) * (cw - cw_mean)) / np.sum((pw - pw_mean) ** 2))
    y0 = float(cw_mean - slope * pw_mean)  # line at p=0
    y1 = float(y0 + slope)                 # line at p=1
    Sk = y0 - y1

    # Smr1: fraction where z_desc >= y0
    # z_desc is descending, so count of z_desc > y0
    k1 = int(np.searchsorted(-z_desc, -y0, side='right'))
    k1 = max(1, min(n - 1, k1))
    p1 = k1 / (n - 1)
    Smr1 = 100.0 * p1

    # Smr2: fraction where z_desc >= y1
    k2 = int(np.searchsorted(-z_desc, -y1, side='left'))
    k2 = max(1, min(n - 1, k2))
    p2 = k2 / (n - 1)
    Smr2 = 100.0 * p2

    # Spk and Svk from areas A1 and A2
    A1 = trapz_uniform(np.maximum(0.0, z_desc[:k1 + 1] - y0))
    A2 = trapz_uniform(np.maximum(0.0, y1 - z_desc[k2:]))
    Spk = float(2.0 * A1 / p1) if p1 > 1e-9 else 0.0
    Svk = float(2.0 * A2 / (1.0 - p2)) if (1.0 - p2) > 1e-9 else 0.0

    return {
        "Sa": Sa, "Sq": Sq, "Ssk": Ssk, "Sku": Sku,
        "Sp": Sp, "Sv": Sv, "Sz": Sz,
        "Sk": Sk, "Spk": Spk, "Svk": Svk, "Smr1": Smr1, "Smr2": Smr2,
        "Vmp": Vmp, "Vmc": Vmc, "Vvc": Vvc, "Vvv": Vvv,
    }


def compute_stage1_from_curve(c_vals, p_vals):
    """Fast computation of all 16 stage1 params from a fine monotonic curve c(p) on uniform p_vals."""
    n = c_vals.size
    dp = 1.0 / (n - 1)

    def trapz_u(arr):
        return float((np.sum(arr) - 0.5 * (arr[0] + arr[-1])) * dp)

    mean = trapz_u(c_vals)
    c = c_vals - mean

    Sa = trapz_u(np.abs(c))
    m2 = trapz_u(c * c)
    Sq = math.sqrt(m2) if m2 > 0 else 0.0
    if Sq > 0:
        Ssk = trapz_u(c ** 3) / (Sq ** 3)
        Sku = trapz_u(c ** 4) / (Sq ** 4)
    else:
        Ssk, Sku = 0.0, 0.0

    Sp = float(c[0])
    Sv = float(-c[-1])
    Sz = Sp + Sv

    idx10 = int(round(0.10 * (n - 1)))
    idx80 = int(round(0.80 * (n - 1)))
    c10 = float(c[idx10])
    c80 = float(c[idx80])

    Vm10 = trapz_u(c[:idx10 + 1] - c10)
    Vm80 = trapz_u(c[:idx80 + 1] - c80)
    Vv10 = trapz_u(c10 - c[idx10:])
    Vv80 = trapz_u(c80 - c[idx80:])

    Vmp = Vm10
    Vmc = Vm80 - Vm10
    Vvc = Vv10 - Vv80
    Vvv = Vv80

    win = int(round(0.40 * (n - 1)))
    diffs = c[:n - win] - c[win:]
    i_best = int(np.argmin(diffs))
    pw = p_vals[i_best:i_best + win + 1]
    cw = c[i_best:i_best + win + 1]
    pw_m = pw.mean()
    cw_m = cw.mean()
    slope = float(np.sum((pw - pw_m) * (cw - cw_m)) / np.sum((pw - pw_m) ** 2))
    y0 = float(cw_m - slope * pw_m)
    y1 = float(y0 + slope)
    Sk = y0 - y1

    # Sub-grid interpolation for p1 and p2
    k1 = int(np.searchsorted(-c, -y0, side='right'))
    k1 = max(1, min(n - 1, k1))
    # linear interp between k1-1 and k1
    denom1 = c[k1 - 1] - c[k1]
    if denom1 > 1e-15:
        frac1 = np.clip((c[k1 - 1] - y0) / denom1, 0.0, 1.0)
        p1 = ((k1 - 1) + frac1) * dp
    else:
        p1 = k1 * dp
    Smr1 = 100.0 * p1

    k2 = int(np.searchsorted(-c, -y1, side='left'))
    k2 = max(1, min(n - 1, k2))
    denom2 = c[k2 - 1] - c[k2]
    if denom2 > 1e-15:
        frac2 = np.clip((c[k2 - 1] - y1) / denom2, 0.0, 1.0)
        p2 = ((k2 - 1) + frac2) * dp
    else:
        p2 = k2 * dp
    Smr2 = 100.0 * p2

    A1 = trapz_u(np.maximum(0.0, c - y0))
    A2 = trapz_u(np.maximum(0.0, y1 - c))
    Spk = float(2.0 * A1 / p1) if p1 > 1e-9 else 0.0
    Svk = float(2.0 * A2 / (1.0 - p2)) if (1.0 - p2) > 1e-9 else 0.0

    return {
        "mean": mean,
        "Sa": Sa, "Sq": Sq, "Ssk": Ssk, "Sku": Sku,
        "Sp": Sp, "Sv": Sv, "Sz": Sz,
        "Sk": Sk, "Spk": Spk, "Svk": Svk, "Smr1": Smr1, "Smr2": Smr2,
        "Vmp": Vmp, "Vmc": Vmc, "Vvc": Vvc, "Vvv": Vvv,
    }


def compute_spatial_hybrid_params(z, dx_um, mode="biased"):
    """Compute Sal, Str, Std, Sdq, Sdr."""
    M, N = z.shape
    zm = z - np.mean(z)

    # Hybrid parameters: forward differences (ISO 25178-2)
    gx = (zm[:-1, 1:] - zm[:-1, :-1]) / dx_um
    gy = (zm[1:, :-1] - zm[:-1, :-1]) / dx_um
    g2 = gx * gx + gy * gy
    Sdq = float(np.sqrt(np.mean(g2)))
    Sdr = float(100.0 * np.mean(np.sqrt(1.0 + g2) - 1.0))

    # Spatial ACF
    if mode == "circular":
        F = sp_fft.rfft2(zm)
        acf = sp_fft.irfft2(F.real ** 2 + F.imag ** 2, s=(M, N))
        acf /= acf[0, 0]
        acf_shift = np.fft.fftshift(acf)
        cy, cx = M // 2, N // 2
    else:
        P = sp_fft.next_fast_len(2 * M - 1)
        Q = sp_fft.next_fast_len(2 * N - 1)
        F = sp_fft.rfft2(zm, s=(P, Q))
        acf_full = sp_fft.irfft2(F.real ** 2 + F.imag ** 2, s=(P, Q))
        e0 = acf_full[0, 0]
        # Shift so lag (0, 0) is at center (max_r, max_c)
        max_r = M - 1
        max_c = N - 1
        r_idx = np.concatenate([np.arange(P - max_r, P), np.arange(0, max_r + 1)])
        c_idx = np.concatenate([np.arange(Q - max_c, Q), np.arange(0, max_c + 1)])
        acf_shift = acf_full[np.ix_(r_idx, c_idx)] / e0
        if mode == "unbiased":
            dr = np.abs(np.arange(-max_r, max_r + 1))[:, None]
            dc = np.abs(np.arange(-max_c, max_c + 1))[None, :]
            overlap = ((M - dr) * (N - dc)) / float(M * N)
            acf_shift = acf_shift / np.maximum(overlap, 1e-9)
        cy, cx = max_r, max_c

    # Ray-marching along 360 angles in [0, 180) to find 0.2 crossings
    n_angles = 360
    angles = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    max_rad = min(cy, cx)
    # Sample radii at 0.5 pixel steps
    radii = np.arange(0.0, max_rad, 0.5)
    # Coordinates for bilinear interpolation
    rr = cy + np.outer(sin_a, radii)
    cc = cx + np.outer(cos_a, radii)
    r0 = np.floor(rr).astype(np.int64)
    c0 = np.floor(cc).astype(np.int64)
    r1 = np.minimum(r0 + 1, acf_shift.shape[0] - 1)
    c1 = np.minimum(c0 + 1, acf_shift.shape[1] - 1)
    r0 = np.clip(r0, 0, acf_shift.shape[0] - 1)
    c0 = np.clip(c0, 0, acf_shift.shape[1] - 1)
    fr = rr - r0
    fc = cc - c0
    vals = (
        (1 - fr) * (1 - fc) * acf_shift[r0, c0]
        + (1 - fr) * fc * acf_shift[r0, c1]
        + fr * (1 - fc) * acf_shift[r1, c0]
        + fr * fc * acf_shift[r1, c1]
    )

    # First index where vals < 0.2 along each ray
    below = vals < 0.2
    has_cross = np.any(below, axis=1)
    first_idx = np.argmax(below, axis=1)
    cross_r = np.full(n_angles, float(max_rad))
    valid = has_cross & (first_idx > 0)
    vi = np.where(valid)[0]
    fi = first_idx[vi]
    v_prev = vals[vi, fi - 1]
    v_curr = vals[vi, fi]
    denom = v_prev - v_curr
    frac = np.where(denom > 1e-12, (v_prev - 0.2) / denom, 0.0)
    cross_r[vi] = radii[fi - 1] + np.clip(frac, 0.0, 1.0) * 0.5

    r_min = float(np.min(cross_r))
    r_max = float(np.max(cross_r))
    Sal = r_min * dx_um
    Str = r_min / r_max if r_max > 0 else 1.0
    acf_angle = float(np.degrees(angles[int(np.argmax(cross_r))])) % 180.0

    # Std from Angular Power Spectrum (circularly windowed Hann to avoid axis bias)
    yy = (np.arange(M) - (M - 1) / 2.0) / (M / 2.0)
    xx = (np.arange(N) - (N - 1) / 2.0) / (N / 2.0)
    R2 = yy[:, None] ** 2 + xx[None, :] ** 2
    win = np.where(R2 < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.sqrt(np.minimum(R2, 1.0)))), 0.0)
    zw = zm * win
    F_aps = np.fft.fftshift(sp_fft.fft2(zw))
    psd = F_aps.real ** 2 + F_aps.imag ** 2
    ky = np.fft.fftshift(np.fft.fftfreq(M))
    kx = np.fft.fftshift(np.fft.fftfreq(N))
    KX, KY = np.meshgrid(kx, ky)
    KR = np.hypot(KX, KY)
    mask = (KR > 1.5 / min(M, N)) & (KR < 0.45)
    theta_psd = (np.degrees(np.arctan2(KY[mask], KX[mask])) + 90.0) % 180.0
    weights = psd[mask]
    # Smooth histogram in 180 bins (1 deg resolution, circularly smoothed)
    hist, _ = np.histogram(theta_psd, bins=180, range=(0.0, 180.0), weights=weights)
    # Circular smoothing with small kernel (sigma=1 deg)
    k_sm = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2)
    k_sm /= k_sm.sum()
    hist_ext = np.concatenate([hist[-3:], hist, hist[:3]])
    hist_sm = np.convolve(hist_ext, k_sm, mode='valid')
    best_bin = int(np.argmax(hist_sm))
    # Parabolic sub-degree refinement
    hm = hist_sm[(best_bin - 1) % 180]
    h0 = hist_sm[best_bin]
    hp = hist_sm[(best_bin + 1) % 180]
    denom_p = (hm - 2 * h0 + hp)
    delta = 0.5 * (hm - hp) / denom_p if abs(denom_p) > 1e-15 else 0.0
    Std = float((best_bin + 0.5 + np.clip(delta, -0.5, 0.5)) % 180.0)

    return {
        "Sal": Sal, "Str": Str, "Std": Std,
        "Sdq": Sdq, "Sdr": Sdr,
        "acf_angle": acf_angle,
    }


def watershed_wolf_pruning(z_in, threshold, dx_um):
    """
    Fast exact steepest-descent watershed + Wolf pruning (topological persistence)
    finding dales (local minima) on z_in.
    Returns: n_dales, areas_um2, volumes_um3, pit_indices (flat), pit_heights
    """
    M, N = z_in.shape
    n_pix = M * N
    z = np.asarray(z_in, dtype=np.float64)

    # Pad with +inf for 8-neighbor steepest descent
    zp = np.pad(z, 1, mode='constant', constant_values=np.inf)
    idx_grid = np.arange(n_pix, dtype=np.int32).reshape(M, N)
    ip = np.pad(idx_grid, 1, mode='constant', constant_values=-1)

    best_z = z.copy()
    best_idx = idx_grid.copy()

    # Check all 8 neighbors with strict tie-breaking by pixel index
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nz = zp[1 + dr:M + 1 + dr, 1 + dc:N + 1 + dc]
            ni = ip[1 + dr:M + 1 + dr, 1 + dc:N + 1 + dc]
            better = (nz < best_z) | ((nz == best_z) & (ni < best_idx))
            best_z = np.where(better, nz, best_z)
            best_idx = np.where(better, ni, best_idx)

    # Pointer jumping to find catchment root for every pixel
    parent = best_idx.ravel()
    for _ in range(16):
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt

    # Compress basin IDs to 0..K-1
    roots, raw_labels = np.unique(parent, return_inverse=True)
    K = roots.size
    raw_labels_2d = raw_labels.reshape(M, N).astype(np.int32)
    z_flat = z.ravel()
    z_min_basin = z_flat[roots].copy()

    if K <= 1:
        area = np.array([n_pix * dx_um * dx_um])
        z_max = float(z_flat.max())
        vol = np.array([float(np.sum(z_max - z_flat)) * dx_um * dx_um])
        return 1, area, vol, roots, z_min_basin

    # Collect all inter-basin boundary edges (8-connectivity: right, down, down-right, down-left)
    b1_list, b2_list, h_list = [], [], []
    # Horizontal
    m_h = raw_labels_2d[:, :-1] != raw_labels_2d[:, 1:]
    if np.any(m_h):
        b1_list.append(raw_labels_2d[:, :-1][m_h])
        b2_list.append(raw_labels_2d[:, 1:][m_h])
        h_list.append(np.maximum(z[:, :-1][m_h], z[:, 1:][m_h]))
    # Vertical
    m_v = raw_labels_2d[:-1, :] != raw_labels_2d[1:, :]
    if np.any(m_v):
        b1_list.append(raw_labels_2d[:-1, :][m_v])
        b2_list.append(raw_labels_2d[1:, :][m_v])
        h_list.append(np.maximum(z[:-1, :][m_v], z[1:, :][m_v]))
    # Diagonal down-right
    m_d1 = raw_labels_2d[:-1, :-1] != raw_labels_2d[1:, 1:]
    if np.any(m_d1):
        b1_list.append(raw_labels_2d[:-1, :-1][m_d1])
        b2_list.append(raw_labels_2d[1:, 1:][m_d1])
        h_list.append(np.maximum(z[:-1, :-1][m_d1], z[1:, 1:][m_d1]))
    # Diagonal down-left
    m_d2 = raw_labels_2d[:-1, 1:] != raw_labels_2d[1:, :-1]
    if np.any(m_d2):
        b1_list.append(raw_labels_2d[:-1, 1:][m_d2])
        b2_list.append(raw_labels_2d[1:, :-1][m_d2])
        h_list.append(np.maximum(z[:-1, 1:][m_d2], z[1:, :-1][m_d2]))

    b1 = np.concatenate(b1_list)
    b2 = np.concatenate(b2_list)
    he = np.concatenate(h_list)

    # Deduplicate edges keeping minimum saddle height between each basin pair
    lo = np.minimum(b1, b2).astype(np.int64)
    hi = np.maximum(b1, b2).astype(np.int64)
    keys = lo * K + hi
    order_h = np.argsort(he, kind='mergesort')
    keys_s = keys[order_h]
    # Keep first occurrence (smallest height) for each unique pair
    _, first_u = np.unique(keys_s, return_index=True)
    # Sort selected unique edges by height ascending
    sel = order_h[np.sort(first_u)]
    eb1 = b1[sel].tolist()
    eb2 = b2[sel].tolist()
    ehe = he[sel].tolist()

    # Kruskal Union-Find Wolf pruning on K basins
    uf = list(range(K))
    b_zmin = z_min_basin.tolist()
    b_pit = roots.tolist()
    saddle_h = [float('inf')] * K

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for h_val, u, v in zip(ehe, eb1, eb2):
        ru = find(u)
        rv = find(v)
        if ru == rv:
            continue
        if b_zmin[ru] <= b_zmin[rv]:
            r_deep, r_shal = ru, rv
        else:
            r_deep, r_shal = rv, ru

        if h_val - b_zmin[r_shal] < threshold:
            uf[r_shal] = r_deep
        else:
            # Both survive permanently; record lowest boundary saddle
            if h_val < saddle_h[r_deep]:
                saddle_h[r_deep] = h_val
            if h_val < saddle_h[r_shal]:
                saddle_h[r_shal] = h_val

    # Compress all union-find pointers
    basin_root = np.array([find(i) for i in range(K)], dtype=np.int32)
    surv_roots, remap = np.unique(basin_root, return_inverse=True)
    n_surv = surv_roots.size
    final_labels = remap[raw_labels]

    # Areas
    px_area = dx_um * dx_um
    counts = np.bincount(final_labels, minlength=n_surv)
    areas = counts * px_area

    # Saddle heights for surviving dales
    z_s_arr = np.array([saddle_h[r] for r in surv_roots], dtype=np.float64)
    # Fallback if only 1 surviving dale
    if n_surv == 1 or np.any(~np.isfinite(z_s_arr)):
        z_max = float(z_flat.max())
        z_s_arr = np.where(np.isfinite(z_s_arr), z_s_arr, z_max)

    # Closed dale volumes: sum max(0, z_s - z) * dx^2
    depths = np.maximum(0.0, z_s_arr[final_labels] - z_flat)
    vols = np.bincount(final_labels, weights=depths, minlength=n_surv) * px_area

    pit_indices = np.array([b_pit[r] for r in surv_roots], dtype=np.int64)
    pit_heights = np.array([b_zmin[r] for r in surv_roots], dtype=np.float64)
    return n_surv, areas, vols, pit_indices, pit_heights


def compute_feature_params(z, dx_um, Sz=None):
    """Compute Spd, Spc, S10z, Sda, Sha, Sdv, Shv using 5% Sz Wolf pruning."""
    M, N = z.shape
    zm = z - np.mean(z)
    if Sz is None:
        Sz = float(zm.max() - zm.min())
    thresh = 0.05 * Sz

    # Dales (on zm)
    n_dales, dale_areas, dale_vols, pit_idx, pit_z = watershed_wolf_pruning(zm, thresh, dx_um)
    Sda = float(np.mean(dale_areas))
    Sdv = float(np.mean(dale_vols))

    # Hills (on -zm)
    n_hills, hill_areas, hill_vols, peak_idx, neg_peak_z = watershed_wolf_pruning(-zm, thresh, dx_um)
    peak_z = -neg_peak_z
    Sha = float(np.mean(hill_areas))
    Shv = float(np.mean(hill_vols))

    total_area_mm2 = (M * N * dx_um * dx_um) * 1e-6
    Spd = float(n_hills / total_area_mm2)

    # Spc: arithmetic mean curvature of significant peaks (in 1/mm)
    # H = -0.5 * (z_xx + z_yy) in 1/um -> * 1000 for 1/mm
    pr = peak_idx // N
    pc = peak_idx % N
    # Mirror-pad zm by 1 for boundary peaks
    zpad = np.pad(zm, 1, mode='reflect')
    rr = pr + 1
    cc = pc + 1
    z0 = zpad[rr, cc]
    zxx = (zpad[rr, cc + 1] - 2.0 * z0 + zpad[rr, cc - 1]) / (dx_um * dx_um)
    zyy = (zpad[rr + 1, cc] - 2.0 * z0 + zpad[rr - 1, cc]) / (dx_um * dx_um)
    curv_um = -0.5 * (zxx + zyy)
    Spc = float(np.mean(curv_um) * 1000.0)

    # S10z: mean of 5 highest significant peaks + mean of 5 deepest significant pits
    k_p = min(5, peak_z.size)
    k_v = min(5, pit_z.size)
    top5_p = np.sort(peak_z)[-k_p:]
    bot5_v = np.sort(-pit_z)[-k_v:]
    S10z = float(np.mean(top5_p) + np.mean(bot5_v))

    return {
        "Spd": Spd, "Spc": Spc, "S10z": S10z,
        "Sda": Sda, "Sha": Sha, "Sdv": Sdv, "Shv": Shv,
    }


def compute_all_params(z, dx_um, acf_mode="biased"):
    p1 = compute_stage1_params(z)
    p2a = compute_spatial_hybrid_params(z, dx_um, mode=acf_mode)
    p2b = compute_feature_params(z, dx_um, Sz=p1["Sz"])
    res = {}
    res.update(p1)
    res.update(p2a)
    res.update(p2b)
    return res


# =============================================================================
# Stage 1: Exact 1D Height Distribution Synthesis
# =============================================================================

def solve_height_distribution(target_s1, n_total):
    """
    Construct a smooth monotonic height distribution z_sorted (descending, length n_total)
    matching all 16 stage1_params as closely as possible.
    """
    Sp = target_s1["Sp"]
    Sv = target_s1["Sv"]
    Sz = target_s1.get("Sz", Sp + Sv)
    # Reconcile tiny rounding mismatch between Sz and Sp+Sv
    scale_z = Sz / (Sp + Sv) if (Sp + Sv) > 0 else 1.0
    Sp_use = Sp * scale_z
    Sv_use = Sv * scale_z
    Sz_use = Sp_use + Sv_use
    Sq_t = target_s1["Sq"]

    # Build knot grid concentrated in tails and around Smr1, Smr2, 0.10, 0.80
    base_knots = [
        0.0, 1e-5, 5e-5, 2e-4, 8e-4, 0.0025, 0.006, 0.012, 0.025, 0.045, 0.07, 0.10,
        0.14, 0.19, 0.25, 0.32, 0.40, 0.48, 0.56, 0.64, 0.72, 0.80,
        0.84, 0.88, 0.915, 0.945, 0.968, 0.982, 0.991, 0.996, 0.9985, 0.9995, 0.99985, 0.99998, 1.0
    ]
    for extra in (target_s1.get("Smr1", 10.0) / 100.0, target_s1.get("Smr2", 85.0) / 100.0):
        if 0.005 < extra < 0.995:
            base_knots.append(extra)
    knots = np.array(sorted(base_knots))
    # Remove knots too close to each other
    keep = [knots[0]]
    for x in knots[1:]:
        if x - keep[-1] > 1e-6:
            keep.append(x)
    knots = np.array(keep)
    knots[-1] = 1.0
    K = knots.size
    dk = np.diff(knots)

    # Evaluation grid (uniform 2001 points -> fast & exact for Sk/Vmp/etc.)
    M_eval = 2001
    p_eval = np.linspace(0.0, 1.0, M_eval)

    # Smart initial curve using Gaussian/piecewise shape
    # Known exact c(0.10) and c(0.80) from Vmp, Vmc, Vvc, Vvv if available
    c10_est = target_s1["Vvc"] + target_s1["Vvv"] - target_s1["Vmp"]
    c80_est = target_s1["Vvv"] - target_s1["Vmp"] - target_s1["Vmc"]
    # Build smooth initial c(knots)
    from scipy.stats import norm
    z_norm = norm.ppf(np.clip(1.0 - knots, 1e-6, 1.0 - 1e-6))
    # Map positive side to [0, Sp_use] and negative side to [-Sv_use, 0]
    c_init = np.where(
        z_norm >= 0,
        Sp_use * (z_norm / z_norm[0]) ** 1.0,
        -Sv_use * (z_norm / z_norm[-1]) ** 1.0,
    )
    # Blend toward linear core between 0.10 and 0.80
    c_lin = c10_est + (c80_est - c10_est) * (knots - 0.10) / 0.70
    w_core = np.exp(-((knots - 0.45) / 0.35) ** 4)
    c_init = (1.0 - 0.6 * w_core) * c_init + 0.6 * w_core * c_lin
    # Enforce strict monotonicity
    c_init[0] = Sp_use
    c_init[-1] = -Sv_use
    deltas_init = np.maximum(-np.diff(c_init), 1e-6 * Sz_use * dk)
    u0 = np.log(deltas_init / np.sum(deltas_init))

    def u_to_curve(u):
        u_shift = u - np.max(u)
        w = np.exp(u_shift)
        deltas = Sz_use * (w / np.sum(w))
        c_k = np.empty(K)
        c_k[0] = Sp_use
        c_k[1:] = Sp_use - np.cumsum(deltas)
        c_k[-1] = -Sv_use
        # Piecewise cubic monotone (PCHIP) or linear interpolation
        # Linear on dense 37 knots is super fast and guaranteed monotone
        c_e = np.interp(p_eval, knots, c_k)
        return c_k, c_e, deltas

    param_keys = [
        "Sa", "Sq", "Ssk", "Sku", "Sp", "Sv", "Sz",
        "Sk", "Spk", "Svk", "Smr1", "Smr2",
        "Vmp", "Vmc", "Vvc", "Vvv"
    ]
    active_keys = [k for k in param_keys if k in target_s1]

    def residuals(u):
        c_k, c_e, deltas = u_to_curve(u)
        meas = compute_stage1_from_curve(c_e, p_eval)
        res = []
        # Mean must be 0 so Sp and Sv are exact without shift!
        res.append(5.0 * meas["mean"] / max(Sq_t, 1e-9))
        for k in active_keys:
            tv = target_s1[k]
            mv = meas[k]
            if k == "Ssk":
                denom = max(abs(tv), 0.5)
                wt = 2.0
            elif k == "Sku":
                denom = max(abs(tv), 1.0)
                wt = 2.0
            elif k in ("Sp", "Sv", "Sz"):
                denom = max(abs(tv), 1e-6)
                wt = 3.0
            elif k in ("Sa", "Sq"):
                denom = max(abs(tv), 1e-6)
                wt = 3.0
            else:
                denom = max(abs(tv), 1e-6)
                wt = 2.0
            res.append(wt * (mv - tv) / denom)
        # Mild smoothness regularization on log-slope across interior knots
        log_slope = np.log(np.maximum(deltas / dk, 1e-12))
        d2 = np.diff(log_slope, n=2)
        res.extend((0.005 * d2).tolist())
        return np.array(res, dtype=np.float64)

    opt = optimize.least_squares(
        residuals, u0, method='trf',
        ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=800
    )
    c_k, _, deltas = u_to_curve(opt.x)

    # Interpolate smoothly to exact n_total points
    # Use PCHIP on knots for ultra-smooth density while strictly monotonic!
    pchip = interpolate.PchipInterpolator(knots, c_k)
    p_full = np.linspace(0.0, 1.0, n_total)
    z_sorted = pchip(p_full)
    # Fine-adjust mean to 0 without moving endpoints Sp and -Sv
    mean_err = float(np.mean(z_sorted))
    # Distribute mean correction across interior (weighted away from endpoints)
    w_int = np.sin(np.pi * p_full) ** 2
    z_sorted -= mean_err * (w_int / np.mean(w_int))
    z_sorted = np.sort(z_sorted)[::-1]
    z_sorted[0] = Sp_use
    z_sorted[-1] = -Sv_use
    # Final tiny mean removal on interior 1..-1
    rem = float(np.sum(z_sorted))
    z_sorted[1:-1] -= rem / (n_total - 2)
    z_sorted = np.sort(z_sorted)[::-1]

    return z_sorted


def rank_map_to_distribution(field, z_sorted_desc):
    """Map 2D field to exact 1D height distribution z_sorted_desc (highest->z_sorted[0])."""
    flat = field.ravel()
    order = np.argsort(flat)  # ascending
    out = np.empty_like(z_sorted_desc)
    out[order] = z_sorted_desc[::-1]
    return out.reshape(field.shape)


# =============================================================================
# Stage 1 & Stage 2 Spatial Field Synthesis
# =============================================================================

def make_freq_grid(P, Q, dx_um):
    """Return rfft2 frequency grids (KY, KX) in cycles/um."""
    ky = sp_fft.fftfreq(P, d=dx_um)
    kx = sp_fft.rfftfreq(Q, d=dx_um)
    return ky[:, None], kx[None, :]


def generate_stage1_field(W_fft, P, Q, M, N, dx_um, z_sorted_desc):
    """
    Generate Stage 1 height map using ONLY stage1_params (via z_sorted_desc)
    and grid geometry. Uses isotropic broadband 1/f-like filter on white noise W.
    """
    KY, KX = make_freq_grid(P, Q, dx_um)
    K2 = KX * KX + KY * KY
    # Natural isotropic correlation length ~ 4% of domain size
    L0 = 0.04 * min(M, N) * dx_um
    k0 = 1.0 / (2.0 * np.pi * L0)
    k_cut = 0.25 / dx_um
    # Broadband self-affine amplitude spectrum (strictly positive for k > 0)
    amp = ((k0 * k0 + K2) ** (-0.65)) * np.exp(-0.5 * (K2 / (k_cut * k_cut)))
    amp[0, 0] = 0.0
    g_full = sp_fft.irfft2(W_fft * amp, s=(P, Q))
    # Crop central M x N
    r0 = (P - M) // 2
    c0 = (Q - N) // 2
    g = g_full[r0:r0 + M, c0:c0 + N]
    # Remove any slight linear plane tilt
    g = remove_plane(g)
    z1 = rank_map_to_distribution(g, z_sorted_desc)
    return z1


def remove_plane(z):
    """Subtract least-squares plane from 2D array."""
    M, N = z.shape
    y = np.linspace(-1.0, 1.0, M)[:, None]
    x = np.linspace(-1.0, 1.0, N)[None, :]
    m = np.mean(z)
    zm = z - m
    ax = np.sum(zm * x) / np.sum(x * x) / M
    ay = np.sum(zm * y) / np.sum(y * y) / N
    return zm - ax * x - ay * y


def build_stage2_field(params_vec, W_fft, KY, KX, P, Q, M, N, dx_um, z_sorted_desc, std_rad):
    """
    Synthesize candidate Stage 2 surface from spectral & modulation parameters
    using the SAME underlying white noise W_fft as Stage 1!
    """
    (
        log_k1_par, log_k1_perp, p_par, p_perp,
        log_k2_par, log_k2_perp, log_w2, alpha2,
        log_k3, log_w3, alpha3,
        eta2, eta3, dtheta
    ) = params_vec

    theta = std_rad + dtheta
    ct = math.cos(theta)
    st = math.sin(theta)
    K_par = KX * ct + KY * st
    K_perp = -KX * st + KY * ct
    K2 = KX * KX + KY * KY

    # Component 1: primary anisotropic lay
    k1_par = math.exp(log_k1_par)
    k1_perp = math.exp(log_k1_perp)
    pp = np.clip(p_par, 1.0, 6.0)
    pr = np.clip(p_perp, 1.0, 6.0)
    arg1 = (np.abs(K_par) / k1_par) ** pp + (np.abs(K_perp) / k1_perp) ** pr
    # Amplitude = sqrt(PSD)
    A1 = np.exp(-0.5 * np.minimum(arg1, 80.0))
    A1[0, 0] = 0.0

    # Component 2: mid-scale feature component (bandpass anisotropic)
    k2_par = math.exp(log_k2_par)
    k2_perp = math.exp(log_k2_perp)
    arg2 = (K_par / k2_par) ** 2 + (K_perp / k2_perp) ** 2
    a2 = np.clip(alpha2, 0.0, 2.0)
    if a2 > 0.01:
        A2 = (K2 ** (0.5 * a2)) * np.exp(-0.5 * np.minimum(arg2, 80.0))
    else:
        A2 = np.exp(-0.5 * np.minimum(arg2, 80.0))
    A2[0, 0] = 0.0

    # Component 3: high-frequency gradient/curvature component
    k3 = math.exp(log_k3)
    a3 = np.clip(alpha3, 0.0, 2.0)
    arg3 = K2 / (k3 * k3)
    if a3 > 0.01:
        A3 = (K2 ** (0.5 * a3)) * np.exp(-0.5 * np.minimum(arg3, 80.0))
    else:
        A3 = np.exp(-0.5 * np.minimum(arg3, 80.0))
    A3[0, 0] = 0.0

    r0 = (P - M) // 2
    c0 = (Q - N) // 2

    def field_from_amp(A):
        f_full = sp_fft.irfft2(W_fft * A, s=(P, Q))
        f = f_full[r0:r0 + M, c0:c0 + N]
        f = f - np.mean(f)
        s = float(np.std(f))
        return f / s if s > 1e-12 else f

    g1 = field_from_amp(A1)
    w2 = math.exp(log_w2)
    w3 = math.exp(log_w3)

    if w2 > 1e-5:
        g2 = field_from_amp(A2)
    else:
        g2 = 0.0

    if w3 > 1e-5:
        g3 = field_from_amp(A3)
    else:
        g3 = 0.0

    # Height-modulated combination
    t1 = np.tanh(g1)
    g = g1
    if w2 > 1e-5:
        g = g + math.sqrt(w2) * (1.0 + np.clip(eta2, -0.85, 0.85) * t1) * g2
    if w3 > 1e-5:
        g = g + math.sqrt(w3) * (1.0 + np.clip(eta3, -0.85, 0.85) * t1) * g3

    g = remove_plane(g)
    z2 = rank_map_to_distribution(g, z_sorted_desc)
    return z2


def polish_s10z(z, dx_um, target_s10z, target_s1):
    """
    Gently adjust peaks 2..5 and pits 2..5 (leaving peak 1 = Sp and pit 1 = -Sv untouched)
    so S10z matches target_s10z closely with negligible impact on other parameters.
    """
    M, N = z.shape
    z_out = z.copy()
    Sz = float(z_out.max() - z_out.min())
    thresh = 0.05 * Sz

    for _ in range(3):
        _, _, _, pit_idx, pit_z = watershed_wolf_pruning(z_out, thresh, dx_um)
        _, _, _, peak_idx, neg_peak_z = watershed_wolf_pruning(-z_out, thresh, dx_um)
        peak_z = -neg_peak_z

        if peak_z.size < 5 or pit_z.size < 5:
            break

        p_ord = np.argsort(peak_z)[::-1][:5]
        v_ord = np.argsort(-pit_z)[::-1][:5]
        cur_s10z = float(np.mean(peak_z[p_ord]) + np.mean(-pit_z[v_ord]))
        err = target_s10z - cur_s10z
        if abs(err) < 0.002 * target_s10z:
            break

        # We can adjust peaks 2..5 (4 peaks) and pits 2..5 (4 pits)
        # Each delta_p on 4 peaks changes S10z by (4/5)*delta_p; same for 4 pits -> total (8/5)*delta
        # Limit each peak to stay strictly below peak[0] (Sp) and above peak[4]*0.5
        sp_max = float(peak_z[p_ord[0]])
        sv_max = float(-pit_z[v_ord[0]])
        delta_each = err * 5.0 / 8.0

        # Apply tiny local Gaussian bump (sigma=1.5 px, radius=4 px) around peaks 2..5 and pits 2..5
        rad = 4
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
        bump = np.exp(-0.5 * (xx * xx + yy * yy) / (1.5 * 1.5))

        for k in range(1, 5):
            idx = int(peak_idx[p_ord[k]])
            r, c = idx // N, idx % N
            cur_h = z_out[r, c]
            # Clamp target height to [cur_h - 0.5*Sz, sp_max - 1e-5]
            new_h = min(sp_max - 1e-5, max(0.0, cur_h + delta_each))
            dh = new_h - cur_h
            r0, r1 = max(0, r - rad), min(M, r + rad + 1)
            c0, c1 = max(0, c - rad), min(N, c + rad + 1)
            z_out[r0:r1, c0:c1] += dh * bump[r0 - (r - rad):r1 - (r - rad), c0 - (c - rad):c1 - (c - rad)]

        for k in range(1, 5):
            idx = int(pit_idx[v_ord[k]])
            r, c = idx // N, idx % N
            cur_d = -z_out[r, c]
            new_d = min(sv_max - 1e-5, max(0.0, cur_d + delta_each))
            dd = new_d - cur_d
            r0, r1 = max(0, r - rad), min(M, r + rad + 1)
            c0, c1 = max(0, c - rad), min(N, c + rad + 1)
            z_out[r0:r1, c0:c1] -= dd * bump[r0 - (r - rad):r1 - (r - rad), c0 - (c - rad):c1 - (c - rad)]

        # Restore exact mean = 0
        z_out -= np.mean(z_out)
    return z_out


def synthesize_stage2(W_fft, P, Q, M, N, dx_um, z_sorted_desc, target_s1, target_s2):
    """Optimize Stage 2 spectral & modulation parameters to match all stage2_params."""
    t_start = time.time()
    KY, KX = make_freq_grid(P, Q, dx_um)

    Sal_t = target_s2.get("Sal", 30.0)
    Str_t = max(target_s2.get("Str", 0.5), 1e-4)
    Std_t = target_s2.get("Std", 0.0)
    Sdq_t = target_s2.get("Sdq", 0.02)
    Sdr_t = target_s2.get("Sdr", 0.5 * Sdq_t * Sdq_t * 100.0)
    Spd_t = target_s2.get("Spd", 100.0)
    Spc_t = target_s2.get("Spc", 5.0)
    S10z_t = target_s2.get("S10z", 0.9 * target_s1.get("Sz", 1.0))
    Sda_t = target_s2.get("Sda", 1e6 / max(Spd_t, 1e-3))
    Sha_t = target_s2.get("Sha", 1e6 / max(Spd_t, 1e-3))
    Sdv_t = target_s2.get("Sdv", 10.0)
    Shv_t = target_s2.get("Shv", 10.0)

    std_rad = math.radians(Std_t)
    Rmax_t = Sal_t / Str_t

    # Initial guess based on analytical physics:
    # For Gaussian PSD exp(-0.5*(k/kc)^2), ACF is exp(-2*(pi*kc*r)^2)
    # ACF = 0.2 at r = L => kc = sqrt(ln(5)/2) / (pi * L) ~ 0.285 / L
    k1_perp_0 = np.clip(0.285 / max(Sal_t, dx_um), 1e-5, 0.45 / dx_um)
    k1_par_0 = np.clip(0.285 / max(Rmax_t, dx_um), 1e-5, 0.45 / dx_um)
    # Mid-scale feature frequency ~ 1 / (2 * sqrt(Sha))
    L_feat = math.sqrt(max(Sha_t, dx_um * dx_um))
    k2_perp_0 = np.clip(0.45 / max(Sal_t, dx_um), 1e-4, 0.40 / dx_um)
    k2_par_0 = np.clip(0.45 / max(L_feat, dx_um), 1e-4, 0.40 / dx_um)
    # High-freq component for Sdq/Spc
    k3_0 = np.clip(0.18 / dx_um, 1e-3, 0.40 / dx_um)

    x0 = np.array([
        math.log(k1_par_0), math.log(k1_perp_0), 2.5, 2.0,
        math.log(k2_par_0), math.log(k2_perp_0), math.log(0.15), 1.0,
        math.log(k3_0), math.log(0.05), 1.0,
        0.0, 0.0, 0.0
    ], dtype=np.float64)

    # Phase 1: Quick fit of Spatial + Hybrid (Sal, Str, Std, Sdq, Sdr) — fast!
    # Only vary [log_k1_par, log_k1_perp, p_par, p_perp, log_k3, log_w3]
    p1_idx = [0, 1, 2, 3, 8, 9]

    def loss_phase1(sub_x):
        vec = x0.copy()
        vec[p1_idx] = sub_x
        # Soft bounds
        vec[0] = np.clip(vec[0], math.log(1e-5), math.log(0.45 / dx_um))
        vec[1] = np.clip(vec[1], math.log(1e-5), math.log(0.45 / dx_um))
        vec[2] = np.clip(vec[2], 1.0, 6.0)
        vec[3] = np.clip(vec[3], 1.0, 6.0)
        vec[8] = np.clip(vec[8], math.log(0.02 / dx_um), math.log(0.42 / dx_um))
        vec[9] = np.clip(vec[9], math.log(1e-6), math.log(2.0))
        z_cand = build_stage2_field(vec, W_fft, KY, KX, P, Q, M, N, dx_um, z_sorted_desc, std_rad)
        m = compute_spatial_hybrid_params(z_cand, dx_um, mode="biased")
        err = 0.0
        if "Sal" in target_s2:
            err += 4.0 * ((m["Sal"] - Sal_t) / max(Sal_t, 1e-6)) ** 2
        if "Str" in target_s2:
            err += 4.0 * ((math.log(max(m["Str"], 1e-5)) - math.log(Str_t))) ** 2
        if "Sdq" in target_s2:
            err += 4.0 * ((m["Sdq"] - Sdq_t) / max(Sdq_t, 1e-6)) ** 2
        if "Sdr" in target_s2:
            err += 2.0 * ((m["Sdr"] - Sdr_t) / max(Sdr_t, 1e-6)) ** 2
        return err

    res1 = optimize.minimize(
        loss_phase1, x0[p1_idx], method='Nelder-Mead',
        options={'maxiter': 50, 'xatol': 0.02, 'fatol': 1e-4}
    )
    x_best = x0.copy()
    x_best[p1_idx] = res1.x
    print(f"[Phase 1 done in {time.time() - t_start:.1f}s] loss={res1.fun:.5f}")

    # Phase 2: Joint optimization of ALL stage2 params (Spatial + Hybrid + Features)
    best_loss = [float('inf')]
    best_vec = [x_best.copy()]
    eval_count = [0]

    def clip_vec(v):
        v = v.copy()
        kmin = math.log(1e-5)
        kmax = math.log(0.45 / dx_um)
        v[0] = np.clip(v[0], kmin, kmax)
        v[1] = np.clip(v[1], kmin, kmax)
        v[2] = np.clip(v[2], 1.0, 6.0)
        v[3] = np.clip(v[3], 1.0, 6.0)
        v[4] = np.clip(v[4], kmin, kmax)
        v[5] = np.clip(v[5], kmin, kmax)
        v[6] = np.clip(v[6], math.log(1e-6), math.log(4.0))
        v[7] = np.clip(v[7], 0.0, 2.0)
        v[8] = np.clip(v[8], math.log(0.01 / dx_um), math.log(0.43 / dx_um))
        v[9] = np.clip(v[9], math.log(1e-6), math.log(3.0))
        v[10] = np.clip(v[10], 0.0, 2.0)
        v[11] = np.clip(v[11], -0.85, 0.85)
        v[12] = np.clip(v[12], -0.85, 0.85)
        v[13] = np.clip(v[13], -0.25, 0.25)
        return v

    def loss_full(v_raw):
        v = clip_vec(v_raw)
        eval_count[0] += 1
        z_cand = build_stage2_field(v, W_fft, KY, KX, P, Q, M, N, dx_um, z_sorted_desc, std_rad)
        m_sh = compute_spatial_hybrid_params(z_cand, dx_um, mode="biased")
        m_ft = compute_feature_params(z_cand, dx_um, Sz=target_s1.get("Sz"))

        err = 0.0
        # Spatial
        if "Sal" in target_s2:
            err += 3.0 * ((m_sh["Sal"] - Sal_t) / max(Sal_t, 1e-6)) ** 2
        if "Str" in target_s2:
            err += 3.0 * (math.log(max(m_sh["Str"], 1e-5)) - math.log(Str_t)) ** 2
        if "Std" in target_s2 and Str_t < 0.85:
            da = abs(m_sh["Std"] - Std_t)
            da = min(da, 180.0 - da)
            err += 2.0 * (da / 10.0) ** 2
        # Hybrid
        if "Sdq" in target_s2:
            err += 3.0 * ((m_sh["Sdq"] - Sdq_t) / max(Sdq_t, 1e-6)) ** 2
        if "Sdr" in target_s2:
            err += 2.0 * ((m_sh["Sdr"] - Sdr_t) / max(Sdr_t, 1e-6)) ** 2
        # Feature
        for key, tgt, wt in [
            ("Spd", Spd_t, 3.0),
            ("Spc", Spc_t, 3.0),
            ("Sda", Sda_t, 2.5),
            ("Sha", Sha_t, 2.5),
            ("Sdv", Sdv_t, 2.5),
            ("Shv", Shv_t, 2.5),
        ]:
            if key in target_s2:
                mv = max(m_ft[key], 1e-9)
                err += wt * (math.log(mv) - math.log(max(tgt, 1e-9))) ** 2

        if err < best_loss[0]:
            best_loss[0] = err
            best_vec[0] = v.copy()
        return err

    # Run Nelder-Mead with controlled initial simplex
    init_simplex = np.tile(x_best, (x_best.size + 1, 1))
    steps = np.array([0.3, 0.3, 0.5, 0.5, 0.4, 0.4, 0.8, 0.4, 0.3, 0.8, 0.4, 0.3, 0.3, 0.03])
    for i in range(x_best.size):
        init_simplex[i + 1, i] += steps[i]

    optimize.minimize(
        loss_full, x_best, method='Nelder-Mead',
        options={'initial_simplex': init_simplex, 'maxfev': 140, 'fatol': 1e-4}
    )
    print(f"[Phase 2 done in {time.time() - t_start:.1f}s] evals={eval_count[0]}, best_loss={best_loss[0]:.5f}")

    z2 = build_stage2_field(best_vec[0], W_fft, KY, KX, P, Q, M, N, dx_um, z_sorted_desc, std_rad)

    if "S10z" in target_s2:
        z2 = polish_s10z(z2, dx_um, S10z_t, target_s1)

    return z2


def save_csv(path, z):
    np.savetxt(path, z, delimiter=",", fmt="%.6g")


def main():
    t0 = time.time()
    input_path = sys.argv[1]
    output_dir = sys.argv[2]
    os.makedirs(output_dir, exist_ok=True)

    with open(input_path, "r") as f:
        cfg = json.load(f)

    rows = int(cfg["rows"])
    cols = int(cfg["cols"])
    dx_um = float(cfg["dx_um"])
    s1_params = cfg["stage1_params"]
    s2_params = cfg["stage2_params"]

    # Fresh random seed every run
    rng = np.random.default_rng()

    # Step 1: Solve exact 1D height distribution for Stage 1
    z_sorted = solve_height_distribution(s1_params, rows * cols)
    t1 = time.time()
    print(f"Height distribution solved in {t1 - t0:.2f}s")

    # Step 2: Generate shared 2x-padded Gaussian white noise field
    P = sp_fft.next_fast_len(2 * rows)
    Q = sp_fft.next_fast_len(2 * cols)
    W = rng.standard_normal((P, Q))
    W_fft = sp_fft.rfft2(W)

    # Step 3: Generate Stage 1 surface (using ONLY stage1_params!)
    z1 = generate_stage1_field(W_fft, P, Q, rows, cols, dx_um, z_sorted)
    t2 = time.time()
    print(f"Stage 1 generated in {t2 - t1:.2f}s")

    # Step 4: Generate Stage 2 surface (modifying Stage 1 via same noise W_fft)
    z2 = synthesize_stage2(W_fft, P, Q, rows, cols, dx_um, z_sorted, s1_params, s2_params)
    t3 = time.time()
    print(f"Stage 2 generated in {t3 - t2:.2f}s")

    # Diagnostics
    m1 = compute_stage1_params(z1)
    m2 = compute_all_params(z2, dx_um, acf_mode="biased")
    m2_unb = compute_spatial_hybrid_params(z2, dx_um, mode="unbiased")
    m2_cir = compute_spatial_hybrid_params(z2, dx_um, mode="circular")

    corr = float(np.corrcoef(z1.ravel(), z2.ravel())[0, 1])
    print(f"\nStage 1 <-> Stage 2 Pearson correlation: {corr:.4f}")

    print("\n--- STAGE 1 PARAMETERS ---")
    for k, tv in s1_params.items():
        mv = m1[k]
        rel = 100.0 * (mv - tv) / max(abs(tv), 1e-9)
        print(f"  {k:6s}: target={tv:10.5g}  stage1={mv:10.5g} ({rel:+6.2f}%)  stage2={m2[k]:10.5g}")

    print("\n--- STAGE 2 PARAMETERS ---")
    for k, tv in s2_params.items():
        mv = m2[k]
        rel = 100.0 * (mv - tv) / max(abs(tv), 1e-9)
        print(f"  {k:6s}: target={tv:10.5g}  stage2={mv:10.5g} ({rel:+6.2f}%)")

    print(f"\nACF modes check: biased=(Sal={m2['Sal']:.2f}, Str={m2['Str']:.4f})  "
          f"unbiased=(Sal={m2_unb['Sal']:.2f}, Str={m2_unb['Str']:.4f})  "
          f"circular=(Sal={m2_cir['Sal']:.2f}, Str={m2_cir['Str']:.4f})")

    # Save CSVs
    save_csv(os.path.join(output_dir, "stage1.csv"), z1)
    save_csv(os.path.join(output_dir, "stage2.csv"), z2)
    print(f"\nTotal time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
```