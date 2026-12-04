```python
import json
import os
import sys
import time
import numpy as np
from scipy import fft as sp_fft
from scipy import ndimage, optimize


# =============================================================================
# ISO 25178-2 Parameter Measurement Functions
# =============================================================================

def compute_bearing_params_from_sorted(z_desc):
    """Compute Sk, Spk, Svk, Smr1, Smr2, Vmp, Vmc, Vvc, Vvv from heights sorted descending."""
    n = z_desc.size
    # Use a 1001-point uniform grid along material ratio p in [0, 1] for Sk/Smr/Spk/Svk
    # Exact indices for p = 0, 0.001, ..., 1.0
    m = 1001
    idx = np.linspace(0, n - 1, m)
    idx_lo = np.floor(idx).astype(np.int64)
    idx_hi = np.minimum(idx_lo + 1, n - 1)
    frac = idx - idx_lo
    c = z_desc[idx_lo] * (1.0 - frac) + z_desc[idx_hi] * frac
    p = np.linspace(0.0, 1.0, m)

    # Find 40% window (width = 400 steps) with minimum secant drop c[i] - c[i+400]
    w = 400
    drops = c[:m - w] - c[w:]
    i_best = int(np.argmin(drops))

    # Least-squares straight line fit to the 40% region [i_best, i_best + w]
    p_seg = p[i_best:i_best + w + 1]
    c_seg = c[i_best:i_best + w + 1]
    p_mean = p_seg.mean()
    c_mean = c_seg.mean()
    dp = p_seg - p_mean
    slope = np.dot(dp, c_seg - c_mean) / np.dot(dp, dp)
    c0 = c_mean + slope * (0.0 - p_mean)
    c1 = c_mean + slope * (1.0 - p_mean)
    Sk = float(c0 - c1)

    # Smr1: p where c(p) == c0 (c is descending)
    # Find crossing with linear interpolation
    if c[0] <= c0:
        mr1 = 0.0
    elif c[-1] >= c0:
        mr1 = 1.0
    else:
        k1 = int(np.searchsorted(-c, -c0))
        k1 = max(1, min(k1, m - 1))
        denom = c[k1 - 1] - c[k1]
        t = (c[k1 - 1] - c0) / denom if denom > 1e-15 else 0.0
        mr1 = float(p[k1 - 1] + t * (p[k1] - p[k1 - 1]))

    if c[0] <= c1:
        mr2 = 0.0
    elif c[-1] >= c1:
        mr2 = 1.0
    else:
        k2 = int(np.searchsorted(-c, -c1))
        k2 = max(1, min(k2, m - 1))
        denom = c[k2 - 1] - c[k2]
        t = (c[k2 - 1] - c1) / denom if denom > 1e-15 else 0.0
        mr2 = float(p[k2 - 1] + t * (p[k2] - p[k2 - 1]))

    # Peak area A1 = integral_0^mr1 (c(p) - c0) dp using exact sorted array
    # and Valley area A2 = integral_mr2^1 (c1 - c(p)) dp
    n1 = int(round(mr1 * n))
    if n1 > 0 and mr1 > 1e-9:
        A1 = float(np.sum(np.maximum(z_desc[:n1] - c0, 0.0)) / n)
        Spk = 2.0 * A1 / mr1
    else:
        Spk = 0.0

    n2 = int(round(mr2 * n))
    if n2 < n and (1.0 - mr2) > 1e-9:
        A2 = float(np.sum(np.maximum(c1 - z_desc[n2:], 0.0)) / n)
        Svk = 2.0 * A2 / (1.0 - mr2)
    else:
        Svk = 0.0

    # Volume parameters at p=0.10, q=0.80
    # c(0.10), c(0.80)
    c_10 = float(c[100])
    c_80 = float(c[800])
    i10 = int(round(0.10 * n))
    i80 = int(round(0.80 * n))

    Vm_10 = float(np.sum(z_desc[:i10] - c_10) / n)
    Vm_80 = float(np.sum(z_desc[:i80] - c_80) / n)
    Vv_10 = float(np.sum(c_10 - z_desc[i10:]) / n)
    Vv_80 = float(np.sum(c_80 - z_desc[i80:]) / n)

    Vmp = Vm_10
    Vmc = Vm_80 - Vm_10
    Vvc = Vv_10 - Vv_80
    Vvv = Vv_80

    return {
        "Sk": Sk,
        "Spk": Spk,
        "Svk": Svk,
        "Smr1": mr1 * 100.0,
        "Smr2": mr2 * 100.0,
        "Vmp": Vmp,
        "Vmc": Vmc,
        "Vvc": Vvc,
        "Vvv": Vvv,
    }


def compute_stage1_params(z):
    z0 = z - np.mean(z)
    n = z0.size
    Sa = float(np.mean(np.abs(z0)))
    var = float(np.mean(z0 * z0))
    Sq = float(np.sqrt(var))
    if Sq > 1e-15:
        zn = z0 / Sq
        Ssk = float(np.mean(zn ** 3))
        Sku = float(np.mean(zn ** 4))
    else:
        Ssk = 0.0
        Sku = 3.0
    z_desc = np.sort(z0.ravel())[::-1]
    Sp = float(z_desc[0])
    Sv = float(-z_desc[-1])
    Sz = Sp + Sv

    res = {
        "Sa": Sa, "Sq": Sq, "Ssk": Ssk, "Sku": Sku,
        "Sp": Sp, "Sv": Sv, "Sz": Sz,
    }
    res.update(compute_bearing_params_from_sorted(z_desc))
    return res


def compute_spatial_params(z, dx_um, acf_mode="biased"):
    """Compute Sal, Str, Std."""
    rows, cols = z.shape
    z0 = z - np.mean(z)
    energy = float(np.sum(z0 * z0))
    if energy < 1e-30:
        return {"Sal": 0.0, "Str": 1.0, "Std": 0.0}

    # --- Std from 2D FFT angular spectrum ---
    F = sp_fft.rfft2(z0, workers=-1)
    P = (F.real * F.real + F.imag * F.imag)
    P[0, 0] = 0.0
    fy = sp_fft.fftfreq(rows, d=dx_um)
    fx = sp_fft.rfftfreq(cols, d=dx_um)
    FX, FY = np.meshgrid(fx, fy)
    # Frequency angle in [0, 180)
    ang_freq = np.degrees(np.arctan2(FY, FX)) % 180.0
    # Exclude very near DC and corners outside Nyquist circle
    f_nyq = 0.5 / dx_um
    R2 = FX * FX + FY * FY
    mask = (R2 > 0) & (R2 <= f_nyq * f_nyq)
    # Weight by sqrt(P) (amplitude) or P (power) -- ISO 25178-2 uses angular spectrum (amplitude or power)
    # Use 360 half-degree bins with light smoothing
    n_bins = 360
    bin_idx = np.floor(ang_freq[mask] * (n_bins / 180.0)).astype(np.int32) % n_bins
    ang_spec = np.bincount(bin_idx, weights=P[mask], minlength=n_bins)
    # Circular smooth with sigma=1.5 bins (~0.75 deg)
    ang_spec_s = ndimage.gaussian_filter1d(ang_spec, sigma=1.5, mode="wrap")
    peak_bin = int(np.argmax(ang_spec_s))
    # Quadratic sub-bin refinement
    y_m = ang_spec_s[(peak_bin - 1) % n_bins]
    y_0 = ang_spec_s[peak_bin]
    y_p = ang_spec_s[(peak_bin + 1) % n_bins]
    denom = (y_m - 2 * y_0 + y_p)
    delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-30 else 0.0
    peak_ang_freq = ((peak_bin + delta + 0.5) * (180.0 / n_bins)) % 180.0
    # Lay direction is perpendicular to dominant frequency direction
    Std = float((peak_ang_freq - 90.0) % 180.0)

    # --- ACF for Sal, Str ---
    if acf_mode == "circular":
        acf_full = sp_fft.irfft2(P, s=(rows, cols), workers=-1) / energy
        acf = np.fft.fftshift(acf_full)
        cy, cx = rows // 2, cols // 2
    else:
        # Zero-padded FFT (2*rows x 2*cols)
        nr = sp_fft.next_fast_len(2 * rows)
        nc = sp_fft.next_fast_len(2 * cols)
        Fp = sp_fft.rfft2(z0, s=(nr, nc), workers=-1)
        acf_raw = sp_fft.irfft2(Fp.real * Fp.real + Fp.imag * Fp.imag, s=(nr, nc), workers=-1)
        # Extract lags [-rows//2 .. rows//2, -cols//2 .. cols//2]
        hy = rows // 2
        hx = cols // 2
        # Build centered patch of size (2*hy+1, 2*hx+1)
        ry = np.concatenate([np.arange(nr - hy, nr), np.arange(0, hy + 1)])
        rx = np.concatenate([np.arange(nc - hx, nc), np.arange(0, hx + 1)])
        acf = acf_raw[np.ix_(ry, rx)] / energy
        if acf_mode == "unbiased":
            ty = np.abs(np.arange(-hy, hy + 1))[:, None]
            tx = np.abs(np.arange(-hx, hx + 1))[None, :]
            overlap = ((rows - ty) * (cols - tx)) / float(rows * cols)
            acf = acf / overlap
        cy, cx = hy, hx

    # Find connected component of acf > 0.2 containing (cy, cx)
    above = acf > 0.2
    labeled, _ = ndimage.label(above)
    center_lbl = labeled[cy, cx]
    comp = (labeled == center_lbl)

    # Find boundary pixels: pixels NOT in comp that are 4-adjacent to comp
    # Or pixels in comp adjacent to ~comp, with linear interpolation to exact 0.2 crossing!
    eroded = ndimage.binary_erosion(comp)
    inner_b = comp & (~eroded)
    # Also check outer boundary pixels (first pixels <= 0.2 adjacent to comp)
    dilated = ndimage.binary_dilation(comp)
    outer_b = dilated & (~comp)

    oy, ox = np.nonzero(outer_b)
    if oy.size == 0:
        # Never falls below 0.2 inside half-domain
        Sal = float(min(cy, cx) * dx_um)
        Str = float(min(cy, cx) / max(cy, cx))
    else:
        # Sub-pixel radial interpolation along the ray from center for outer boundary pixels
        dy = (oy - cy).astype(np.float64)
        dx = (ox - cx).astype(np.float64)
        dist = np.hypot(dy, dx)
        # Interpolate back 1 pixel toward center to find exact 0.2 crossing
        ux = dx / np.maximum(dist, 1e-12)
        uy = dy / np.maximum(dist, 1e-12)
        py = np.clip(np.round(oy - uy).astype(np.int32), 0, acf.shape[0] - 1)
        px = np.clip(np.round(ox - ux).astype(np.int32), 0, acf.shape[1] - 1)
        v_out = acf[oy, ox]
        v_in = acf[py, px]
        # Fraction from inner to outer where acf == 0.2
        denom = v_in - v_out
        t = np.where(denom > 1e-9, np.clip((v_in - 0.2) / denom, 0.0, 1.0), 0.5)
        # Inner point distance
        dist_in = np.hypot(py - cy, px - cx)
        r_cross = dist_in + t * (dist - dist_in)
        r_min = float(np.min(r_cross))
        r_max = float(np.max(r_cross))
        # Also check if comp touches the border of our lag box -> border pixels in comp
        # could have larger radius if ACF didn't decay before N/2
        if np.any(comp[0, :]) or np.any(comp[-1, :]) or np.any(comp[:, 0]) or np.any(comp[:, -1]):
            iy, ix = np.nonzero(inner_b)
            r_max = max(r_max, float(np.max(np.hypot(iy - cy, ix - cx))))
        Sal = r_min * dx_um
        Str = r_min / max(r_max, 1e-12)

    return {"Sal": Sal, "Str": Str, "Std": Std}


def compute_hybrid_params(z, dx_um):
    """Compute Sdq and Sdr (in %)."""
    # ISO 25178-2 discrete Sdq (backward/forward differences on grid cells)
    dzx = (z[1:, 1:] - z[1:, :-1]) / dx_um
    dzy = (z[1:, 1:] - z[:-1, 1:]) / dx_um
    Sdq = float(np.sqrt(np.mean(dzx * dzx + dzy * dzy)))

    # ISO 25178-2 Sdr via average of two triangulations per grid cell
    z00 = z[:-1, :-1]
    z01 = z[:-1, 1:]
    z10 = z[1:, :-1]
    z11 = z[1:, 1:]
    dx2 = dx_um * dx_um
    # 4 corner triangle areas (each is 0.5 * dx^2 * sqrt(1 + gx^2 + gy^2))
    a1 = np.sqrt(1.0 + ((z01 - z00) / dx_um) ** 2 + ((z10 - z00) / dx_um) ** 2)
    a2 = np.sqrt(1.0 + ((z11 - z10) / dx_um) ** 2 + ((z11 - z01) / dx_um) ** 2)
    a3 = np.sqrt(1.0 + ((z01 - z00) / dx_um) ** 2 + ((z11 - z01) / dx_um) ** 2)
    a4 = np.sqrt(1.0 + ((z11 - z10) / dx_um) ** 2 + ((z10 - z00) / dx_um) ** 2)
    cell_ratio = 0.25 * (a1 + a2 + a3 + a4)
    Sdr = float((np.mean(cell_ratio) - 1.0) * 100.0)
    return {"Sdq": Sdq, "Sdr": Sdr}


def _watershed_wolf_peaks(z, dx_um, wolf_thresh):
    """
    Fast vectorized steepest-ascent watershed + exact Kruskal Wolf pruning
    for peaks (hills) on z.
    Returns dict with peak_coords, peak_heights, hill_areas, hill_vols, spill_heights.
    """
    rows, cols = z.shape
    n = rows * cols
    zf = z.ravel()

    # Tiny deterministic tie-breaker so strict local maxima are unique
    # Use float64 scaled noise ~1e-13 * Sz
    z_pad = np.pad(z, 1, mode="constant", constant_values=-np.inf)
    # 8-connected steepest ascent
    best_val = z.copy()
    best_dr = np.zeros((rows, cols), dtype=np.int8)
    best_dc = np.zeros((rows, cols), dtype=np.int8)

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nb = z_pad[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
            # Break exact ties deterministically by preferring (dr < 0) or (dr == 0 and dc < 0)
            if dr < 0 or (dr == 0 and dc < 0):
                better = nb >= best_val
            else:
                better = nb > best_val
            best_val = np.where(better, nb, best_val)
            best_dr = np.where(better, dr, best_dr)
            best_dc = np.where(better, dc, best_dc)

    r_idx = np.arange(rows, dtype=np.int32)[:, None] + best_dr
    c_idx = np.arange(cols, dtype=np.int32)[None, :] + best_dc
    parent = (r_idx * cols + c_idx).ravel()

    # Pointer jumping to find unpruned peak for every pixel
    for _ in range(20):
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt

    # Compress peak IDs to 0..M-1
    peaks_flat, inv = np.unique(parent, return_inverse=True)
    m = peaks_flat.size
    peak_h = zf[peaks_flat]
    lbl = inv.reshape(rows, cols).astype(np.int32)

    if m == 1:
        area_px = np.array([n], dtype=np.float64)
        return {
            "peaks_flat": peaks_flat,
            "peak_h": peak_h,
            "areas": area_px * (dx_um * dx_um),
            "vols": np.array([0.0]),
            "spill": np.array([float(np.min(zf))]),
            "sig_lbl": np.zeros((rows, cols), dtype=np.int32),
        }

    # Find all boundary edges between adjacent unpruned hills (8-connectivity)
    u_list, v_list, h_list = [], [], []
    shifts = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for dr, dc in shifts:
        if dc >= 0:
            l1 = lbl[:rows - dr, :cols - dc]
            l2 = lbl[dr:, dc:]
            z1 = z[:rows - dr, :cols - dc]
            z2 = z[dr:, dc:]
        else:
            l1 = lbl[:rows - dr, -dc:]
            l2 = lbl[dr:, :cols + dc]
            z1 = z[:rows - dr, -dc:]
            z2 = z[dr:, :cols + dc]
        diff = l1 != l2
        if np.any(diff):
            a = l1[diff]
            b = l2[diff]
            h = np.minimum(z1[diff], z2[diff])
            lo = np.minimum(a, b)
            hi = np.maximum(a, b)
            u_list.append(lo)
            v_list.append(hi)
            h_list.append(h)

    u_all = np.concatenate(u_list).astype(np.int64)
    v_all = np.concatenate(v_list).astype(np.int64)
    h_all = np.concatenate(h_list)

    # Reduce duplicate (u, v) edges keeping MAXIMUM h
    keys = u_all * np.int64(m) + v_all
    # Sort by key ascending, h descending -> first occurrence of each key has max h
    # Faster: lexsort or sort by h descending then unique?
    # Better: sort by keys, then within same key take max using np.maximum.reduceat!
    order_k = np.argsort(keys)
    keys_s = keys[order_k]
    h_s = h_all[order_k]
    first = np.empty(keys_s.size, dtype=bool)
    first[0] = True
    first[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.nonzero(first)[0]
    uniq_keys = keys_s[starts]
    max_h = np.maximum.reduceat(h_s, starts)

    eu = (uniq_keys // np.int64(m)).astype(np.int32)
    ev = (uniq_keys % np.int64(m)).astype(np.int32)

    # Sort unique edges by descending saddle height
    e_ord = np.argsort(max_h)[::-1]
    eu = eu[e_ord]
    ev = ev[e_ord]
    eh = max_h[e_ord]

    # Kruskal Wolf pruning on hill graph
    uf = list(range(m))
    ph = peak_h.tolist()
    spill = [-1e300] * m
    pruned = [False] * m

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    eu_l = eu.tolist()
    ev_l = ev.tolist()
    eh_l = eh.tolist()

    for u, v, h in zip(eu_l, ev_l, eh_l):
        ru = find(u)
        rv = find(v)
        if ru == rv:
            continue
        if ph[ru] < ph[rv]:
            ru, rv = rv, ru
        if ph[rv] - h < wolf_thresh:
            uf[rv] = ru
            pruned[rv] = True
        else:
            # Both ru and rv are significant hills meeting at saddle h
            if h > spill[ru]:
                spill[ru] = h
            if h > spill[rv]:
                spill[rv] = h

    # Finalize root mapping for all m hills
    root_map = np.empty(m, dtype=np.int32)
    for i in range(m):
        root_map[i] = find(i)

    sig_roots = np.array([i for i in range(m) if not pruned[i]], dtype=np.int32)
    k_sig = sig_roots.size
    remap = np.full(m, -1, dtype=np.int32)
    remap[sig_roots] = np.arange(k_sig, dtype=np.int32)

    hill_to_sig = remap[root_map]
    sig_lbl = hill_to_sig[lbl]

    sig_peaks_flat = peaks_flat[sig_roots]
    sig_peak_h = peak_h[sig_roots]
    sig_spill = np.array([spill[i] for i in sig_roots], dtype=np.float64)
    # If only 1 significant peak exists, spill is global min
    min_z = float(np.min(zf))
    sig_spill = np.where(sig_spill < -1e200, min_z, sig_spill)

    # Hill areas and closed hill volumes (above spill height)
    sig_lbl_flat = sig_lbl.ravel()
    counts = np.bincount(sig_lbl_flat, minlength=k_sig).astype(np.float64)
    px_area = dx_um * dx_um
    areas = counts * px_area

    excess = np.maximum(zf - sig_spill[sig_lbl_flat], 0.0)
    vols = np.bincount(sig_lbl_flat, weights=excess, minlength=k_sig) * px_area

    return {
        "peaks_flat": sig_peaks_flat,
        "peak_h": sig_peak_h,
        "areas": areas,
        "vols": vols,
        "spill": sig_spill,
        "sig_lbl": sig_lbl,
    }


def compute_feature_params(z, dx_um, Sz=None):
    """Compute Spd, Spc, S10z, Sda, Sha, Sdv, Shv."""
    rows, cols = z.shape
    if Sz is None:
        Sz = float(np.max(z) - np.min(z))
    wolf_thresh = 0.05 * Sz

    hills = _watershed_wolf_peaks(z, dx_um, wolf_thresh)
    dales = _watershed_wolf_peaks(-z, dx_um, wolf_thresh)

    total_area_mm2 = (rows * dx_um) * (cols * dx_um) * 1e-6
    n_peaks = hills["peaks_flat"].size
    Spd = float(n_peaks / total_area_mm2)

    # Spc: arithmetic mean curvature of significant peaks in 1/mm
    pr = hills["peaks_flat"] // cols
    pc = hills["peaks_flat"] % cols
    interior = (pr > 0) & (pr < rows - 1) & (pc > 0) & (pc < cols - 1)
    if np.any(interior):
        ri = pr[interior]
        ci = pc[interior]
        lap = (z[ri - 1, ci] + z[ri + 1, ci] + z[ri, ci - 1] + z[ri, ci + 1] - 4.0 * z[ri, ci]) / (dx_um * dx_um)
        curv_um = -0.5 * lap
        Spc = float(np.mean(curv_um) * 1000.0)  # 1/um -> 1/mm
    else:
        Spc = 0.0

    # S10z: mean of 5 highest significant peaks + mean of 5 deepest significant pits
    ph_sorted = np.sort(hills["peak_h"])[::-1]
    vh_sorted = np.sort(dales["peak_h"])[::-1]  # already positive depths (-z)
    k_p = min(5, ph_sorted.size)
    k_v = min(5, vh_sorted.size)
    S10z = float(np.mean(ph_sorted[:k_p]) + np.mean(vh_sorted[:k_v]))

    Sha = float(np.mean(hills["areas"]))
    Sda = float(np.mean(dales["areas"]))
    Shv = float(np.mean(hills["vols"]))
    Sdv = float(np.mean(dales["vols"]))

    return {
        "Spd": Spd,
        "Spc": Spc,
        "S10z": S10z,
        "Sda": Sda,
        "Sha": Sha,
        "Sdv": Sdv,
        "Shv": Shv,
    }, hills, dales


# =============================================================================
# PART B: Exact 1D Height Distribution Solver (Stage 1 Parameters)
# =============================================================================

def solve_stage1_distribution(n_points, stage1_params):
    """
    Solve for a monotonically decreasing array z_desc of length n_points
    matching all parameters in stage1_params.
    """
    Sp = stage1_params.get("Sp", None)
    Sv = stage1_params.get("Sv", None)
    Sz = stage1_params.get("Sz", None)
    Sq = stage1_params.get("Sq", 1.0)
    if Sp is None and Sz is not None and Sv is not None:
        Sp = Sz - Sv
    if Sv is None and Sz is not None and Sp is not None:
        Sv = Sz - Sp
    if Sp is None:
        Sp = 3.5 * Sq
    if Sv is None:
        Sv = 3.5 * Sq
    if Sz is None:
        Sz = Sp + Sv

    # Build probability knots dense near 0 and 1, uniform in core
    knots = np.array([
        0.0, 2e-5, 1e-4, 4e-4, 1e-3, 3e-3, 7e-3, 0.015, 0.03, 0.05, 0.075, 0.10,
        0.14, 0.18, 0.22, 0.27, 0.32, 0.38, 0.44, 0.50, 0.56, 0.62, 0.68, 0.74, 0.80,
        0.84, 0.88, 0.915, 0.945, 0.97, 0.985, 0.993, 0.997, 0.999, 0.9996, 0.9999, 0.99998, 1.0
    ], dtype=np.float64)
    # Include Smr1/100 and Smr2/100 if provided and not too close to existing knots
    extras = []
    for kname in ("Smr1", "Smr2"):
        if kname in stage1_params:
            v = np.clip(stage1_params[kname] / 100.0, 0.002, 0.998)
            if np.min(np.abs(knots - v)) > 0.003:
                extras.append(v)
    if extras:
        knots = np.sort(np.concatenate([knots, extras]))

    dp_k = np.diff(knots)
    n_seg = dp_k.size

    # Precompute a 1001-point uniform evaluation grid in p for fast residual evaluation
    m_eval = 1001
    p_eval = np.linspace(0.0, 1.0, m_eval)
    # Trapezoidal weights for integrals on p_eval
    w_trap = np.full(m_eval, 1.0 / (m_eval - 1))
    w_trap[0] *= 0.5
    w_trap[-1] *= 0.5

    # Interpolation matrix from knot values c_k (length n_seg+1) to p_eval
    # Since c_k is piecewise linear on knots, we can compute it in ~0.05 ms with np.interp
    # Better: precompute sparse indices + weights for linear interp!
    seg_idx = np.clip(np.searchsorted(knots, p_eval, side="right") - 1, 0, n_seg - 1)
    seg_frac = (p_eval - knots[seg_idx]) / dp_k[seg_idx]

    # Target dictionary with weights
    targets = dict(stage1_params)

    def eval_curve_from_deltas(deltas):
        # c_k goes from c_0 down to c_0 - sum(deltas)
        c_raw = np.empty(n_seg + 1, dtype=np.float64)
        c_raw[0] = 0.0
        c_raw[1:] = -np.cumsum(deltas)
        # Interpolate to p_eval
        c_eval = c_raw[seg_idx] * (1.0 - seg_frac) + c_raw[seg_idx + 1] * seg_frac
        # Shift so exact mean is 0 (trapezoidal on knots for exactness)
        mean_c = 0.5 * np.sum((c_raw[:-1] + c_raw[1:]) * dp_k)
        c_raw -= mean_c
        c_eval -= mean_c
        return c_raw, c_eval

    # Initial guess: smooth Gaussian-like quantile curve scaled to Sp, Sv
    from scipy.stats import norm
    p_clip = np.clip(knots, 1.0 / (2 * n_points), 1.0 - 1.0 / (2 * n_points))
    z_init = norm.isf(p_clip)
    # Scale positive and negative parts separately to match Sp and Sv
    z_init = np.where(z_init >= 0, z_init / z_init[0] * Sp, z_init / (-z_init[-1]) * Sv)
    deltas_init = np.maximum(-np.diff(z_init), 1e-6 * Sz)

    def eval_params_fast(c_raw, c_eval):
        # Exact piecewise-linear moments on segments [knots[i], knots[i+1]]
        a = c_raw[:-1]
        b = c_raw[1:]
        # Mean is already 0
        # Integral of x^2 on linear segment [a, b]: (a^2 + ab + b^2)/3 * dp
        m2 = np.sum((a * a + a * b + b * b) * dp_k) / 3.0
        Sq_v = np.sqrt(max(m2, 1e-30))
        m3 = np.sum((a**3 + a**2 * b + a * b**2 + b**3) * dp_k) / 4.0
        m4 = np.sum((a**4 + a**3 * b + a**2 * b**2 + a * b**3 + b**4) * dp_k) / 5.0
        Ssk_v = m3 / (Sq_v ** 3)
        Sku_v = m4 / (Sq_v ** 4)
        # Exact integral of |x| on linear segment
        same = (a * b) >= 0
        abs_int = np.where(
            same,
            0.5 * (np.abs(a) + np.abs(b)) * dp_k,
            0.5 * (a * a + b * b) / np.maximum(np.abs(a - b), 1e-30) * dp_k,
        )
        Sa_v = float(np.sum(abs_int))
        Sp_v = float(c_raw[0])
        Sv_v = float(-c_raw[-1])
        Sz_v = Sp_v + Sv_v

        # Bearing curve params on c_eval (m_eval = 1001)
        w = 400
        drops = c_eval[:m_eval - w] - c_eval[w:]
        i_best = int(np.argmin(drops))
        p_seg = p_eval[i_best:i_best + w + 1]
        c_seg = c_eval[i_best:i_best + w + 1]
        pm = p_seg.mean()
        cm = c_seg.mean()
        dp_s = p_seg - pm
        slope = np.dot(dp_s, c_seg - cm) / np.dot(dp_s, dp_s)
        c0 = cm + slope * (0.0 - pm)
        c1 = cm + slope * (1.0 - pm)
        Sk_v = float(c0 - c1)

        if c_eval[0] <= c0:
            mr1 = 0.0
        elif c_eval[-1] >= c0:
            mr1 = 1.0
        else:
            k1 = max(1, min(int(np.searchsorted(-c_eval, -c0)), m_eval - 1))
            den = c_eval[k1 - 1] - c_eval[k1]
            t = (c_eval[k1 - 1] - c0) / den if den > 1e-15 else 0.0
            mr1 = float(p_eval[k1 - 1] + t * (p_eval[k1] - p_eval[k1 - 1]))

        if c_eval[0] <= c1:
            mr2 = 0.0
        elif c_eval[-1] >= c1:
            mr2 = 1.0
        else:
            k2 = max(1, min(int(np.searchsorted(-c_eval, -c1)), m_eval - 1))
            den = c_eval[k2 - 1] - c_eval[k2]
            t = (c_eval[k2 - 1] - c1) / den if den > 1e-15 else 0.0
            mr2 = float(p_eval[k2 - 1] + t * (p_eval[k2] - p_eval[k2 - 1]))

        # Exact segment integration for A1, A2, Vmp, Vmc, Vvc, Vvv
        def int_above(thresh, p_end):
            # integral_0^p_end max(c(p) - thresh, 0) dp
            # Use trapezoidal on knots clipped to [0, p_end]
            # Fast approximation on p_eval (step 0.001) with exact tail segments
            val = np.sum(np.maximum(c_eval - thresh, 0.0) * w_trap)
            return float(val)

        def int_below(thresh):
            return float(np.sum(np.maximum(thresh - c_eval, 0.0) * w_trap))

        A1 = int_above(c0, mr1)
        Spk_v = 2.0 * A1 / mr1 if mr1 > 1e-6 else 0.0
        A2 = int_below(c1)
        Svk_v = 2.0 * A2 / (1.0 - mr2) if (1.0 - mr2) > 1e-6 else 0.0

        c_10 = c_eval[100]
        c_80 = c_eval[800]
        # Exact integrals on p_eval (1001 points, indices 100 and 800 are exact!)
        w10 = w_trap[:101].copy()
        w10[-1] *= 0.5
        Vm_10 = float(np.sum((c_eval[:101] - c_10) * w10))
        w80 = w_trap[:801].copy()
        w80[-1] *= 0.5
        Vm_80 = float(np.sum((c_eval[:801] - c_80) * w80))
        wv10 = w_trap[100:].copy()
        wv10[0] *= 0.5
        Vv_10 = float(np.sum((c_10 - c_eval[100:]) * wv10))
        wv80 = w_trap[800:].copy()
        wv80[0] *= 0.5
        Vv_80 = float(np.sum((c_80 - c_eval[800:]) * wv80))

        return {
            "Sa": Sa_v, "Sq": Sq_v, "Ssk": Ssk_v, "Sku": Sku_v,
            "Sp": Sp_v, "Sv": Sv_v, "Sz": Sz_v,
            "Sk": Sk_v, "Spk": Spk_v, "Svk": Svk_v,
            "Smr1": mr1 * 100.0, "Smr2": mr2 * 100.0,
            "Vmp": Vm_10, "Vmc": Vm_80 - Vm_10,
            "Vvc": Vv_10 - Vv_80, "Vvv": Vv_80,
        }

    param_keys = list(targets.keys())
    scales = {}
    for k, v in targets.items():
        if k == "Ssk":
            scales[k] = max(abs(v), 0.5)
        elif k in ("Smr1", "Smr2"):
            scales[k] = max(abs(v), 5.0)
        else:
            scales[k] = max(abs(v), 1e-6)

    def make_residuals(reg_weight):
        def res_fn(log_deltas):
            deltas = np.exp(log_deltas)
            c_raw, c_eval = eval_curve_from_deltas(deltas)
            vals = eval_params_fast(c_raw, c_eval)
            r_params = [(vals[k] - targets[k]) / scales[k] for k in param_keys]
            # Smoothness regularization on log-slopes (encourages smooth bearing curve)
            slopes = deltas / dp_k
            log_slopes = np.log(np.maximum(slopes, 1e-12))
            r_smooth = reg_weight * np.diff(log_slopes)
            # Mild curvature regularization on second diff of log-slopes
            r_curv = (0.5 * reg_weight) * np.diff(log_slopes, n=2)
            return np.concatenate([r_params, r_smooth, r_curv])
        return res_fn

    x0 = np.log(deltas_init)
    lb = np.full(n_seg, np.log(1e-9 * Sz))
    ub = np.full(n_seg, np.log(2.0 * Sz))

    # Two-pass solve: first moderate smoothness, then tight parameter fit
    sol1 = optimize.least_squares(
        make_residuals(0.03), x0, bounds=(lb, ub), max_nfev=800, xtol=1e-10, ftol=1e-10
    )
    sol2 = optimize.least_squares(
        make_residuals(0.002), sol1.x, bounds=(lb, ub), max_nfev=1200, xtol=1e-12, ftol=1e-12
    )

    c_raw, _ = eval_curve_from_deltas(np.exp(sol2.x))

    # Sample n_points from c_raw (piecewise linear / PCHIP monotonic interpolation)
    from scipy.interpolate import PchipInterpolator
    pchip = PchipInterpolator(knots, c_raw)
    p_grid = (np.arange(n_points, dtype=np.float64) + 0.5) / n_points
    p_grid[0] = 0.0
    p_grid[-1] = 1.0
    z_desc = pchip(p_grid)
    # Enforce exact monotonicity, zero mean, and exact Sp/Sv if specified
    z_desc = np.sort(z_desc)[::-1]
    z_desc -= np.mean(z_desc)
    if "Sp" in stage1_params:
        z_desc[0] = stage1_params["Sp"]
    if "Sv" in stage1_params:
        z_desc[-1] = -stage1_params["Sv"]
    z_desc -= np.mean(z_desc)
    return z_desc


# =============================================================================
# PART C: Stage 1 Surface Generation (Uses ONLY Stage 1 params + grid)
# =============================================================================

def generate_stage1(rows, cols, dx_um, stage1_params, rng):
    """Generate Stage 1 height map using ONLY stage1_params and grid."""
    n = rows * cols
    z_desc = solve_stage1_distribution(n, stage1_params)

    # Create a smooth, realistic isotropic Gaussian random field
    fy = sp_fft.fftfreq(rows, d=dx_um)
    fx = sp_fft.rfftfreq(cols, d=dx_um)
    FX, FY = np.meshgrid(fx, fy)
    F2 = FX * FX + FY * FY

    # Correlation length ~ 2.5% of domain width (smooth multi-scale topography)
    L_iso = 0.025 * min(rows, cols) * dx_um
    P_iso = (1.0 + (2.0 * np.pi * L_iso) ** 2 * F2) ** (-1.8)
    P_iso[0, 0] = 0.0

    # Random unit-amplitude Hermitian phases via FFT of white noise
    noise = rng.standard_normal((rows, cols))
    Fn = sp_fft.rfft2(noise, workers=-1)
    phase = Fn / np.maximum(np.abs(Fn), 1e-30)
    phase[0, 0] = 0.0

    g = sp_fft.irfft2(np.sqrt(P_iso) * phase, s=(rows, cols), workers=-1)

    # Rank-map g to z_desc (descending!)
    order = np.argsort(g.ravel())[::-1]
    z1 = np.empty(n, dtype=np.float64)
    z1[order] = z_desc
    z1 = z1.reshape(rows, cols)

    return z1, z_desc


# =============================================================================
# PART D: Stage 2 Surface Modification (Phase-Locked to Stage 1)
# =============================================================================

def generate_stage2(z1, z_desc, dx_um, stage1_params, stage2_params):
    """
    Modify Stage 1 surface z1 to match all stage1_params and stage2_params,
    keeping Stage 1's Fourier phase structure so Stage 2 is recognisably
    the same surface.
    """
    rows, cols = z1.shape
    n = rows * cols

    # Extract Stage 1 unit phases
    F1 = sp_fft.rfft2(z1 - np.mean(z1), workers=-1)
    phase1 = F1 / np.maximum(np.abs(F1), 1e-30)
    phase1[0, 0] = 0.0

    fy = sp_fft.fftfreq(rows, d=dx_um)
    fx = sp_fft.rfftfreq(cols, d=dx_um)
    FX, FY = np.meshgrid(fx, fy)
    F2_iso = FX * FX + FY * FY
    f_nyq = 0.5 / dx_um

    # Target values
    t_Sal = stage2_params.get("Sal", 30.0)
    t_Str = stage2_params.get("Str", 0.5)
    t_Std = stage2_params.get("Std", 0.0)
    t_Sdq = stage2_params.get("Sdq", 0.02)
    t_Sdr = stage2_params.get("Sdr", 0.5 * t_Sdq * t_Sdq * 100.0)
    t_Spd = stage2_params.get("Spd", 100.0)
    t_Spc = stage2_params.get("Spc", 10.0)
    t_S10z = stage2_params.get("S10z", stage1_params.get("Sz", 1.0) * 0.9)
    t_Sda = stage2_params.get("Sda", 5000.0)
    t_Sha = stage2_params.get("Sha", 5000.0)
    t_Sdv = stage2_params.get("Sdv", 50.0)
    t_Shv = stage2_params.get("Shv", 50.0)
    Sz = stage1_params.get("Sz", float(z_desc[0] - z_desc[-1]))

    def build_surface(params):
        (
            log_L_perp, log_L_par, beta1, theta_off,
            log_wb, log_fb, log_rb,
            log_wf, log_ff,
            gamma_b, alpha_h, alpha_d
        ) = params

        L_perp = np.exp(log_L_perp)
        L_par = np.exp(log_L_par)
        wb = np.exp(log_wb)
        fb = np.exp(log_fb)
        rb = np.exp(log_rb)
        wf = np.exp(log_wf)
        ff = np.exp(log_ff)

        theta = np.radians(t_Std + theta_off)
        ct, st = np.cos(theta), np.sin(theta)
        f_par = FX * ct + FY * st
        f_perp = -FX * st + FY * ct

        # 1) Lay component
        P1 = (1.0 + (2.0 * np.pi * L_par * f_par) ** 2 + (2.0 * np.pi * L_perp * f_perp) ** 2) ** (-beta1)
        P1[0, 0] = 0.0
        P1 /= max(np.sum(P1), 1e-30)

        # 2) Bump component (bandpass)
        ub2 = (f_perp / fb) ** 2 + (f_par / (rb * fb)) ** 2
        P2 = ub2 * np.exp(-ub2)
        P2[0, 0] = 0.0
        s2 = np.sum(P2)
        if s2 > 1e-30:
            P2 /= s2

        # 3) Fine component (higher-frequency isotropic bandpass)
        uf2 = F2_iso / (ff * ff)
        P3 = uf2 * np.exp(-uf2)
        P3[0, 0] = 0.0
        s3 = np.sum(P3)
        if s3 > 1e-30:
            P3 /= s3

        z_lay = sp_fft.irfft2(np.sqrt(P1) * phase1, s=(rows, cols), workers=-1)
        z_lay /= max(np.std(z_lay), 1e-30)

        z_bump = sp_fft.irfft2(np.sqrt(P2) * phase1, s=(rows, cols), workers=-1)
        z_bump /= max(np.std(z_bump), 1e-30)

        z_fine = sp_fft.irfft2(np.sqrt(P3) * phase1, s=(rows, cols), workers=-1)
        z_fine /= max(np.std(z_fine), 1e-30)

        if abs(gamma_b) > 1e-6:
            z_bump = z_bump + gamma_b * (z_bump * z_bump - 1.0)
            z_bump /= max(np.std(z_bump), 1e-30)

        if abs(alpha_h) > 1e-6 or abs(alpha_d) > 1e-6:
            mod = np.clip(
                1.0 + alpha_h * np.maximum(z_lay, 0.0) + alpha_d * np.maximum(-z_lay, 0.0),
                0.15, 3.0
            )
            z_raw = z_lay + wb * (mod * z_bump) + wf * z_fine
        else:
            z_raw = z_lay + wb * z_bump + wf * z_fine

        # Rank-map to exact Stage 1 distribution
        order = np.argsort(z_raw.ravel())[::-1]
        z_out = np.empty(n, dtype=np.float64)
        z_out[order] = z_desc
        return z_out.reshape(rows, cols)

    # Smart initial guess from target parameters
    L_perp_0 = max(t_Sal * 0.7, dx_um * 1.5)
    L_par_0 = max((t_Sal / max(t_Str, 0.005)) * 0.8, L_perp_0)
    # Bump frequency from mean hill area
    area_char = np.sqrt(max(t_Sha, 10.0 * dx_um * dx_um))
    fb_0 = np.clip(1.0 / (2.0 * area_char), 1.0 / (rows * dx_um), 0.25 * f_nyq)
    ff_0 = np.clip(max(fb_0 * 2.5, 0.12 * f_nyq), 0.04 * f_nyq, 0.35 * f_nyq)

    x_init = np.array([
        np.log(L_perp_0),
        np.log(L_par_0),
        2.0,       # beta1
        0.0,       # theta_off
        np.log(0.35),  # wb
        np.log(fb_0),  # fb
        np.log(1.0),   # rb
        np.log(0.15),  # wf
        np.log(ff_0),  # ff
        0.0,       # gamma_b
        0.0,       # alpha_h
        0.0,       # alpha_d
    ], dtype=np.float64)

    lb = np.array([
        np.log(dx_um * 0.5),
        np.log(dx_um * 0.5),
        1.1,
        -8.0,
        np.log(0.01),
        np.log(1.0 / (max(rows, cols) * dx_um)),
        np.log(0.15),
        np.log(0.005),
        np.log(0.02 * f_nyq),
        -0.45,
        -0.7,
        -0.7,
    ], dtype=np.float64)

    ub = np.array([
        np.log(max(rows, cols) * dx_um * 2.0),
        np.log(max(rows, cols) * dx_um * 5.0),
        4.5,
        8.0,
        np.log(3.0),
        np.log(0.45 * f_nyq),
        np.log(6.0),
        np.log(1.5),
        np.log(0.55 * f_nyq),
        0.45,
        1.2,
        1.2,
    ], dtype=np.float64)

    x_init = np.clip(x_init, lb + 1e-4, ub - 1e-4)

    def angle_diff_deg(a, b):
        d = (a - b + 90.0) % 180.0 - 90.0
        return d

    # --- Sub-stage 2A: Fast spectral pre-fit (Sal, Str, Std, Sdq, Sdr) ---
    idx_2a = [0, 1, 2, 3, 4, 7, 8]
    x_full = x_init.copy()

    def res_2a(x_sub):
        x_cur = x_full.copy()
        x_cur[idx_2a] = x_sub
        z = build_surface(x_cur)
        sp = compute_spatial_params(z, dx_um, acf_mode="biased")
        hy = compute_hybrid_params(z, dx_um)
        r = [
            (sp["Sal"] - t_Sal) / max(t_Sal, 1e-6),
            (sp["Str"] - t_Str) / max(t_Str, 0.01),
            angle_diff_deg(sp["Std"], t_Std) / 10.0,
            (hy["Sdq"] - t_Sdq) / max(t_Sdq, 1e-6),
            (hy["Sdr"] - t_Sdr) / max(t_Sdr, 1e-6),
        ]
        return np.array(r, dtype=np.float64)

    t0 = time.time()
    sol_2a = optimize.least_squares(
        res_2a, x_full[idx_2a], bounds=(lb[idx_2a], ub[idx_2a]),
        diff_step=0.05, max_nfev=35, xtol=1e-3, ftol=1e-3
    )
    x_full[idx_2a] = sol_2a.x
    print(f"[2A spectral pre-fit] time={time.time()-t0:.2f}s, nfev={sol_2a.nfev}, cost={sol_2a.cost:.5f}")

    # --- Sub-stage 2B: Full 12-parameter joint fit including feature parameters ---
    def res_2b(x):
        z = build_surface(x)
        sp = compute_spatial_params(z, dx_um, acf_mode="biased")
        hy = compute_hybrid_params(z, dx_um)
        ft, _, _ = compute_feature_params(z, dx_um, Sz=Sz)
        r = [
            1.5 * (sp["Sal"] - t_Sal) / max(t_Sal, 1e-6),
            1.5 * (sp["Str"] - t_Str) / max(t_Str, 0.01),
            1.5 * angle_diff_deg(sp["Std"], t_Std) / 5.0,
            1.5 * (hy["Sdq"] - t_Sdq) / max(t_Sdq, 1e-6),
            1.2 * (hy["Sdr"] - t_Sdr) / max(t_Sdr, 1e-6),
            1.2 * (ft["Spd"] - t_Spd) / max(t_Spd, 1e-6),
            0.8 * (ft["Spc"] - t_Spc) / max(t_Spc, 1e-6),
            0.3 * (ft["S10z"] - t_S10z) / max(t_S10z, 1e-6),
            1.2 * (ft["Sda"] - t_Sda) / max(t_Sda, 1e-6),
            1.2 * (ft["Sha"] - t_Sha) / max(t_Sha, 1e-6),
            1.2 * (ft["Sdv"] - t_Sdv) / max(t_Sdv, 1e-6),
            1.2 * (ft["Shv"] - t_Shv) / max(t_Shv, 1e-6),
        ]
        return np.array(r, dtype=np.float64)

    t1 = time.time()
    sol_2b = optimize.least_squares(
        res_2b, x_full, bounds=(lb, ub),
        diff_step=0.05, max_nfev=80, xtol=1e-3, ftol=1e-3
    )
    z2 = build_surface(sol_2b.x)
    print(f"[2B joint fit] time={time.time()-t1:.2f}s, nfev={sol_2b.nfev}, cost={sol_2b.cost:.5f}")
    print("  Best params:", np.round(sol_2b.x, 4))

    # --- Sub-stage 2C: Local polish for S10z and Spc ---
    t2 = time.time()
    z2 = polish_s10z_and_spc(z2, dx_um, stage1_params, stage2_params)
    print(f"[2C local polish] time={time.time()-t2:.2f}s")

    return z2


def polish_s10z_and_spc(z, dx_um, stage1_params, stage2_params):
    """
    Gently polish S10z (top 5 peaks / bottom 5 pits) and Spc (mean peak curvature)
    with minimal perturbation to all other parameters.
    """
    z = z.copy()
    rows, cols = z.shape
    Sz = stage1_params.get("Sz", float(np.max(z) - np.min(z)))
    Sp = stage1_params.get("Sp", float(np.max(z)))
    Sv = stage1_params.get("Sv", float(-np.min(z)))
    t_S10z = stage2_params.get("S10z", None)
    t_Spc = stage2_params.get("Spc", None)

    ft, hills, dales = compute_feature_params(z, dx_um, Sz=Sz)

    # 1) Polish S10z by smoothly adjusting peak caps #2..#5 and pit pockets #2..#5
    if t_S10z is not None:
        # Sort peaks descending, pits descending (by depth)
        p_ord = np.argsort(hills["peak_h"])[::-1]
        v_ord = np.argsort(dales["peak_h"])[::-1]
        kp = min(5, p_ord.size)
        kv = min(5, v_ord.size)
        cur_p5 = float(np.mean(hills["peak_h"][p_ord[:kp]]))
        cur_v5 = float(np.mean(dales["peak_h"][v_ord[:kv]]))
        cur_s10z = cur_p5 + cur_v5
        diff = t_S10z - cur_s10z

        if abs(diff) > 1e-4 * Sz and kp >= 2 and kv >= 2:
            # Distribute adjustment proportionally to headroom below Sp / Sv (for ranks 1..4)
            # Peak #0 is Sp, Pit #0 is Sv; keep them fixed!
            rad = 4
            yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
            kern = np.exp(-(xx * xx + yy * yy) / (2.0 * 1.8 * 1.8))

            # Target peak heights for ranks 1..kp-1 and pit depths for ranks 1..kv-1
            # Move each toward Sp / Sv if diff > 0, or downward if diff < 0
            p_cur = hills["peak_h"][p_ord[1:kp]].copy()
            v_cur = dales["peak_h"][v_ord[1:kv]].copy()
            # Required sum of delta_p / kp + sum of delta_v / kv = diff
            # Split half to peaks (bounded by Sp) and half to pits (bounded by Sv)
            if diff > 0:
                p_room = np.maximum(Sp * 0.999 - p_cur, 0.0)
                v_room = np.maximum(Sv * 0.999 - v_cur, 0.0)
                total_room = np.sum(p_room) / kp + np.sum(v_room) / kv
                if total_room > 1e-9:
                    frac = min(1.0, diff / total_room)
                    dp = frac * p_room
                    dv = frac * v_room
                else:
                    dp = np.zeros_like(p_cur)
                    dv = np.zeros_like(v_cur)
            else:
                # Lower peaks #2..5 and pits #2..5 slightly (staying well above wolf threshold)
                p_room = np.maximum(p_cur - (hills["spill"][p_ord[1:kp]] + 0.06 * Sz), 0.0)
                v_room = np.maximum(v_cur - (dales["spill"][v_ord[1:kv]] + 0.06 * Sz), 0.0)
                total_room = np.sum(p_room) / kp + np.sum(v_room) / kv
                if total_room > 1e-9:
                    frac = min(1.0, (-diff) / total_room)
                    dp = -frac * p_room
                    dv = -frac * v_room
                else:
                    dp = np.zeros_like(p_cur)
                    dv = np.zeros_like(v_cur)

            for idx_k, delta in enumerate(dp):
                flat = int(hills["peaks_flat"][p_ord[1 + idx_k]])
                r0, c0 = flat // cols, flat % cols
                r1, r2 = max(0, r0 - rad), min(rows, r0 + rad + 1)
                c1, c2 = max(0, c0 - rad), min(cols, c0 + rad + 1)
                z[r1:r2, c1:c2] += delta * kern[r1 - (r0 - rad):r2 - (r0 - rad), c1 - (c0 - rad):c2 - (c0 - rad)]

            for idx_k, delta in enumerate(dv):
                flat = int(dales["peaks_flat"][v_ord[1 + idx_k]])
                r0, c0 = flat // cols, flat % cols
                r1, r2 = max(0, r0 - rad), min(rows, r0 + rad + 1)
                c1, c2 = max(0, c0 - rad), min(cols, c0 + rad + 1)
                z[r1:r2, c1:c2] -= delta * kern[r1 - (r0 - rad):r2 - (r0 - rad), c1 - (c0 - rad):c2 - (c0 - rad)]

    # 2) Polish Spc gently by adding small smooth bumps/dents at significant peaks
    if t_Spc is not None:
        for _ in range(3):
            ft, hills, _ = compute_feature_params(z, dx_um, Sz=Sz)
            cur_spc = ft["Spc"]
            err = t_Spc - cur_spc
            if abs(err) / max(t_Spc, 1e-6) < 0.01:
                break
            # Adding delta * exp(-r^2/(2*sigma^2)) at peak adds curvature:
            # dSpc_mm = 1000 * delta * 2*(1 - exp(-1/(2*sigma^2))) / dx^2
            sigma = 1.35
            rad = 3
            yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
            kern = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
            lap_at_0 = (4.0 * kern[rad - 1, rad] - 4.0 * kern[rad, rad]) / (dx_um * dx_um)
            curv_per_unit = -0.5 * lap_at_0 * 1000.0  # 1/mm per unit height
            delta = np.clip(0.8 * err / max(curv_per_unit, 1e-9), -0.04 * Sz, 0.04 * Sz)

            pr = hills["peaks_flat"] // cols
            pc = hills["peaks_flat"] % cols
            # Skip top 5 peaks to preserve Sp and S10z
            p_ord = np.argsort(hills["peak_h"])[::-1]
            skip = set(p_ord[:5].tolist())
            for k in range(pr.size):
                if k in skip:
                    continue
                r0, c0 = int(pr[k]), int(pc[k])
                if r0 < 1 or r0 >= rows - 1 or c0 < 1 or c0 >= cols - 1:
                    continue
                r1, r2 = max(0, r0 - rad), min(rows, r0 + rad + 1)
                c1, c2 = max(0, c0 - rad), min(cols, c0 + rad + 1)
                z[r1:r2, c1:c2] += delta * kern[r1 - (r0 - rad):r2 - (r0 - rad), c1 - (c0 - rad):c2 - (c0 - rad)]
            # Re-center mean slightly (preserving Sp/Sv closely)
            z -= np.mean(z)

    return z


# =============================================================================
# Main Entry Point
# =============================================================================

def save_csv(path, arr):
    # Fast formatted CSV write
    with open(path, "w") as f:
        for row in arr:
            f.write(",".join(f"{v:.6g}" for v in row) + "\n")


def main():
    if len(sys.argv) != 3:
        print("Usage: python program.py input.json output_dir", file=sys.stderr)
        sys.exit(1)

    input_path = sys.argv[1]
    output_dir = sys.argv[2]
    os.makedirs(output_dir, exist_ok=True)

    with open(input_path, "r") as f:
        cfg = json.load(f)

    rows = int(cfg["rows"])
    cols = int(cfg["cols"])
    dx_um = float(cfg["dx_um"])
    stage1_params = cfg["stage1_params"]
    stage2_params = cfg["stage2_params"]

    t_start = time.time()
    rng = np.random.default_rng()

    # Stage 1
    t0 = time.time()
    z1, z_desc = generate_stage1(rows, cols, dx_um, stage1_params, rng)
    print(f"Stage 1 generated in {time.time() - t0:.2f}s")

    # Stage 2
    t1 = time.time()
    z2 = generate_stage2(z1, z_desc, dx_um, stage1_params, stage2_params)
    print(f"Stage 2 generated in {time.time() - t1:.2f}s")

    # Save outputs
    t2 = time.time()
    save_csv(os.path.join(output_dir, "stage1.csv"), z1)
    save_csv(os.path.join(output_dir, "stage2.csv"), z2)
    print(f"CSVs saved in {time.time() - t2:.2f}s (total {time.time() - t_start:.2f}s)")

    # --- Diagnostics ---
    m1_s1 = compute_stage1_params(z1)
    m2_s1 = compute_stage1_params(z2)
    m2_sp_b = compute_spatial_params(z2, dx_um, acf_mode="biased")
    m2_sp_u = compute_spatial_params(z2, dx_um, acf_mode="unbiased")
    m2_sp_c = compute_spatial_params(z2, dx_um, acf_mode="circular")
    m2_hy = compute_hybrid_params(z2, dx_um)
    m2_ft, _, _ = compute_feature_params(z2, dx_um, Sz=m2_s1["Sz"])

    corr = float(np.corrcoef(z1.ravel(), z2.ravel())[0, 1])
    print(f"\nCorrelation(Stage1, Stage2) = {corr:.4f}")
    print("\n--- Stage 1 Parameters ---")
    print(f"{'Param':8s} {'Target':>12s} {'Stage1':>12s} {'Err1%':>8s} {'Stage2':>12s} {'Err2%':>8s}")
    for k, tv in stage1_params.items():
        v1 = m1_s1[k]
        v2 = m2_s1[k]
        e1 = 100.0 * (v1 - tv) / max(abs(tv), 1e-9)
        e2 = 100.0 * (v2 - tv) / max(abs(tv), 1e-9)
        print(f"{k:8s} {tv:12.5g} {v1:12.5g} {e1:8.2f} {v2:12.5g} {e2:8.2f}")

    print("\n--- Stage 2 Parameters ---")
    m2_all = {}
    m2_all.update(m2_sp_b)
    m2_all.update(m2_hy)
    m2_all.update(m2_ft)
    print(f"{'Param':8s} {'Target':>12s} {'Stage2':>12s} {'Err%':>8s}")
    for k, tv in stage2_params.items():
        v2 = m2_all[k]
        e2 = 100.0 * (v2 - tv) / max(abs(tv), 1e-9)
        print(f"{k:8s} {tv:12.5g} {v2:12.5g} {e2:8.2f}")

    print(f"\nACF comparison: biased={m2_sp_b}, unbiased={m2_sp_u}, circular={m2_sp_c}")


if __name__ == "__main__":
    main()
```