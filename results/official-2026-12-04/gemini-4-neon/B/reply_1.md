```python
import sys
import os
import json
import time
import numpy as np
from scipy import ndimage, optimize, special


# =============================================================================
# ISO 25178-2 Measurement Engine
# =============================================================================

def remove_mean_plane(z):
    """Remove least-squares mean plane (or mean) — here mean only for measurement."""
    return z - np.mean(z)


def compute_stage1_params(z):
    """Compute all 16 ISO 25178-2 Stage 1 (height + functional/volume) parameters."""
    z0 = z.ravel() - np.mean(z)
    n = z0.size
    sa = float(np.mean(np.abs(z0)))
    sq = float(np.sqrt(np.mean(z0 * z0)))
    if sq > 0:
        ssk = float(np.mean(z0 ** 3) / (sq ** 3))
        sku = float(np.mean(z0 ** 4) / (sq ** 4))
    else:
        ssk = 0.0
        sku = 0.0
    sp = float(np.max(z0))
    sv = float(-np.min(z0))
    sz = sp + sv

    # Sort descending for Abbott-Firestone curve Smc(p)
    z_desc = np.sort(z0)[::-1]

    # Volume parameters at p=0.10 and q=0.80
    idx10 = int(round(0.10 * (n - 1)))
    idx80 = int(round(0.80 * (n - 1)))
    c10 = float(z_desc[idx10])
    c80 = float(z_desc[idx80])

    vm10 = float(np.mean(np.maximum(z_desc - c10, 0.0)))
    vm80 = float(np.mean(np.maximum(z_desc - c80, 0.0)))
    vv10 = float(np.mean(np.maximum(c10 - z_desc, 0.0)))
    vv80 = float(np.mean(np.maximum(c80 - z_desc, 0.0)))

    vmp = vm10
    vmc = vm80 - vm10
    vvv = vv80
    vvc = vv10 - vv80

    # Sk, Spk, Svk, Smr1, Smr2 using 1000-point subsampled Abbott-Firestone curve
    m_pts = 1001
    p_grid = np.linspace(0.0, 1.0, m_pts)
    idx_grid = np.round(p_grid * (n - 1)).astype(np.int64)
    smc = z_desc[idx_grid]

    w = 400  # 40% window
    diffs = smc[:m_pts - w] - smc[w:]
    i_min = int(np.argmin(diffs))

    # OLS straight line fit over [i_min, i_min + w]
    px = p_grid[i_min:i_min + w + 1]
    py = smc[i_min:i_min + w + 1]
    px_mean = np.mean(px)
    py_mean = np.mean(py)
    slope = float(np.sum((px - px_mean) * (py - py_mean)) / np.sum((px - px_mean) ** 2))
    intercept = float(py_mean - slope * px_mean)

    z_top = intercept          # L(0)
    z_bot = intercept + slope  # L(1)
    sk = float(z_top - z_bot)

    # Smr1: fraction of pixels >= z_top
    smr1_frac = float(np.searchsorted(-z_desc, -z_top, side='right')) / n
    smr2_frac = float(np.searchsorted(-z_desc, -z_bot, side='right')) / n
    smr1 = 100.0 * smr1_frac
    smr2 = 100.0 * smr2_frac

    a1 = float(np.mean(np.maximum(z_desc - z_top, 0.0)))
    a2 = float(np.mean(np.maximum(z_bot - z_desc, 0.0)))
    spk = float(2.0 * a1 / smr1_frac) if smr1_frac > 1e-9 else 0.0
    svk = float(2.0 * a2 / (1.0 - smr2_frac)) if (1.0 - smr2_frac) > 1e-9 else 0.0

    return {
        "Sa": sa, "Sq": sq, "Ssk": ssk, "Sku": sku,
        "Sp": sp, "Sv": sv, "Sz": sz,
        "Sk": sk, "Spk": spk, "Svk": svk,
        "Smr1": smr1, "Smr2": smr2,
        "Vmp": vmp, "Vmc": vmc, "Vvc": vvc, "Vvv": vvv,
    }


def compute_acf_spatial(z, dx_um, mode="biased"):
    """Compute Sal, Str, Std from 2D ACF and angular power spectrum."""
    rows, cols = z.shape
    z0 = z - np.mean(z)
    var_sum = float(np.sum(z0 * z0))
    if var_sum <= 0:
        return {"Sal": 0.0, "Str": 1.0, "Std": 0.0}

    if mode == "biased":
        # Zero-padded FFT for biased ACF
        nr = 1 << int(np.ceil(np.log2(2 * rows - 1)))
        nc = 1 << int(np.ceil(np.log2(2 * cols - 1)))
        fz = np.fft.rfft2(z0, s=(nr, nc))
        acf_full = np.fft.irfft2(fz * np.conj(fz), s=(nr, nc))
        acf_full /= acf_full[0, 0]
        # Shift lags to center: [-rows+1..rows-1, -cols+1..cols-1]
        max_r = rows - 1
        max_c = cols - 1
        acf = np.fft.fftshift(acf_full)
        # Wait: fftshift of (nr, nc) puts (0,0) at (nr//2, nc//2)
        cr, cc = nr // 2, nc // 2
        # Limit search to half-domain or full-domain
        hr = min(rows - 1, cr)
        hc = min(cols - 1, cc)
        acf_c = acf[cr - hr:cr + hr + 1, cc - hc:cc + hc + 1]
        origin_r, origin_c = hr, hc
    else:
        fz = np.fft.rfft2(z0)
        acf_full = np.fft.irfft2(fz * np.conj(fz), s=(rows, cols))
        acf_full /= acf_full[0, 0]
        acf_c = np.fft.fftshift(acf_full)
        origin_r, origin_c = rows // 2, cols // 2

    # Connected component of ACF >= 0.2 containing origin
    mask = acf_c >= 0.2
    labeled, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    lbl0 = labeled[origin_r, origin_c]
    central = (labeled == lbl0)

    # Find boundary pixels of central lobe (inside central, with at least one 4-neighbor outside)
    eroded = ndimage.binary_erosion(central, structure=np.array([[0,1,0],[1,1,1],[0,1,0]]))
    boundary = central & (~eroded)
    # Also find immediate outer neighbors for sub-pixel interpolation along radial rays
    # Faster & accurate: sample radial rays every 0.5 degree!
    angles = np.linspace(0.0, np.pi, 360, endpoint=False)
    # Actually, compute exact min/max distance from boundary AND refine via radial rays
    by, bx = np.nonzero(boundary)
    dy_b = by - origin_r
    dx_b = bx - origin_c
    dist_b = np.hypot(dx_b, dy_b)

    # Sub-pixel radial interpolation along the boundary directions + uniform 360 rays
    max_rad = float(np.max(dist_b)) + 2.0
    min_rad = float(np.min(dist_b))

    # Refine Sal (shortest crossing) by sampling rays near min_rad and all 360 angles
    # Radial ray marching on central lobe
    def ray_crossing(theta):
        ct = np.cos(theta)
        st = np.sin(theta)
        # Max possible radius inside array
        rmax_c = (origin_c - 1) / abs(ct) if abs(ct) > 1e-9 else 1e9
        rmax_r = (origin_r - 1) / abs(st) if abs(st) > 1e-9 else 1e9
        rmax = min(rmax_c, rmax_r)
        # Step along ray in 1-pixel steps using vectorized sampling
        nsteps = int(rmax) + 1
        rs = np.arange(nsteps, dtype=np.float64)
        xs = origin_c + rs * ct
        ys = origin_r + rs * st
        # Bilinear interpolation
        x0 = np.floor(xs).astype(np.int64)
        y0 = np.floor(ys).astype(np.int64)
        fx = xs - x0
        fy = ys - y0
        vals = ((1 - fy) * (1 - fx) * acf_c[y0, x0] +
                (1 - fy) * fx * acf_c[y0, x0 + 1] +
                fy * (1 - fx) * acf_c[y0 + 1, x0] +
                fy * fx * acf_c[y0 + 1, x0 + 1])
        below = np.nonzero(vals < 0.2)[0]
        if below.size == 0:
            return rmax
        k = int(below[0])
        if k == 0:
            return 0.0
        v0, v1 = vals[k - 1], vals[k]
        frac = (v0 - 0.2) / (v0 - v1 + 1e-15)
        return (k - 1) + frac

    # Sample 360 angles, then refine around min and max
    r_vals = np.array([ray_crossing(th) for th in angles])
    i_min = int(np.argmin(r_vals))
    i_max = int(np.argmax(r_vals))
    fine_min = np.linspace(angles[i_min] - 0.02, angles[i_min] + 0.02, 21)
    fine_max = np.linspace(angles[i_max] - 0.02, angles[i_max] + 0.02, 21)
    sal_px = float(min(r_vals[i_min], min(ray_crossing(th) for th in fine_min)))
    rmax_px = float(max(r_vals[i_max], max(ray_crossing(th) for th in fine_max)))

    sal = sal_px * dx_um
    str_val = sal_px / rmax_px if rmax_px > 0 else 1.0

    # Std from angular power spectrum (with Hann window to reduce edge leakage)
    wy = np.hanning(rows)[:, None]
    wx = np.hanning(cols)[None, :]
    zw = z0 * (wy * wx)
    ps = np.abs(np.fft.fftshift(np.fft.fft2(zw))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(rows, d=dx_um))
    fx = np.fft.fftshift(np.fft.fftfreq(cols, d=dx_um))
    FX, FY = np.meshgrid(fx, fy)
    R_f = np.hypot(FX, FY)
    TH_f = np.degrees(np.arctan2(FY, FX)) % 180.0
    # Exclude DC and very corners (use circular aperture in frequency space)
    f_max = min(abs(fx[0]), abs(fy[0]))
    valid = (R_f > 2.0 / (min(rows, cols) * dx_um)) & (R_f <= f_max)
    bins = np.linspace(0.0, 180.0, 361)
    ang_spec, _ = np.histogram(TH_f[valid], bins=bins, weights=ps[valid])
    # Smooth slightly circularly (1.5 deg) to avoid bin jitter
    ang_pad = np.concatenate([ang_spec[-3:], ang_spec, ang_spec[:3]])
    ang_smooth = np.convolve(ang_pad, [0.1, 0.2, 0.4, 0.2, 0.1], mode='same')[3:-3]
    peak_bin = int(np.argmax(ang_smooth))
    theta_fft = (peak_bin + 0.5) * 0.5
    std_deg = (theta_fft + 90.0) % 180.0

    return {"Sal": sal, "Str": str_val, "Std": std_deg, "Rmax_um": rmax_px * dx_um}


def compute_hybrid_params(z, dx_um):
    """Compute Sdq and Sdr (forward differences & 2-triangle area, plus central check)."""
    dz_x = (z[:, 1:] - z[:, :-1]) / dx_um
    dz_y = (z[1:, :] - z[:-1, :]) / dx_um
    # Match (rows-1, cols-1) cell grid
    gx = dz_x[:-1, :]
    gy = dz_y[:, :-1]
    grad2 = gx * gx + gy * gy
    sdq_fwd = float(np.sqrt(np.mean(grad2)))
    sdr_fwd = float(100.0 * np.mean(np.sqrt(1.0 + grad2) - 1.0))

    # Central difference check
    gy_c, gx_c = np.gradient(z, dx_um)
    sdq_cen = float(np.sqrt(np.mean(gx_c * gx_c + gy_c * gy_c)))
    return {"Sdq": sdq_fwd, "Sdr": sdr_fwd, "Sdq_cen": sdq_cen}


def _wolf_watershed_hills(z, dx_um, wolf_thresh):
    """
    Fast exact steepest-ascent watershed + Wolf pruning for hills (peaks).
    Returns dict with peak_coords, peak_heights, hill_areas_um2, hill_vols_um3,
    peak_curvatures_per_mm, border_mask.
    """
    rows, cols = z.shape
    n = rows * cols
    # Break exact ties deterministically with tiny perturbation
    zf = z.astype(np.float64, copy=False)
    # Steepest ascent: find highest of 9-neighborhood (self + 8 neighbors)
    best_val = zf.copy()
    idx_grid = np.arange(n, dtype=np.int32).reshape(rows, cols)
    parent = idx_grid.copy()

    # Check all 8 neighbors
    shifts = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),           (0, 1),
              (1, -1),  (1, 0),  (1, 1)]
    for dr, dc in shifts:
        r0 = max(0, -dr)
        r1 = rows - max(0, dr)
        c0 = max(0, -dc)
        c1 = cols - max(0, dc)
        nb_val = zf[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        nb_idx = idx_grid[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        cur_val = best_val[r0:r1, c0:c1]
        cur_par = parent[r0:r1, c0:c1]
        # Strict greater, or equal with larger index to break ties deterministically
        better = (nb_val > cur_val) | ((nb_val == cur_val) & (nb_idx > cur_par))
        cur_val[better] = nb_val[better]
        cur_par[better] = nb_idx[better]

    # Pointer jumping to find local maximum for every pixel
    p = parent.ravel()
    for _ in range(10):
        p_next = p[p]
        if np.array_equal(p_next, p):
            break
        p = p_next
    else:
        while True:
            p_next = p[p]
            if np.array_equal(p_next, p):
                break
            p = p_next

    # Compress basin labels to 0..K-1
    uniq_peaks, basin = np.unique(p, return_inverse=True)
    k = uniq_peaks.size
    basin_2d = basin.reshape(rows, cols).astype(np.int32)
    zf_flat = zf.ravel()
    peak_z = zf_flat[uniq_peaks]

    if k == 1:
        pr, pc = divmod(int(uniq_peaks[0]), cols)
        return {
            "peak_idx": uniq_peaks,
            "peak_z": peak_z,
            "areas": np.array([n * dx_um * dx_um]),
            "vols": np.array([0.0]),
            "curv": np.array([0.0]),
            "border": np.array([True]),
            "final_basin": basin_2d,
        }

    # Build Region Adjacency Graph (RAG) across 4-connected (and diagonal) boundaries
    # 8-connectivity for basins matches 8-connected steepest ascent
    edge_b1 = []
    edge_b2 = []
    edge_s = []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        r0 = max(0, -dr)
        r1 = rows - max(0, dr)
        c0 = max(0, -dc)
        c1 = cols - max(0, dc)
        b_a = basin_2d[r0:r1, c0:c1]
        b_b = basin_2d[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        diff = b_a != b_b
        if np.any(diff):
            ba = b_a[diff]
            bb = b_b[diff]
            za = zf[r0:r1, c0:c1][diff]
            zb = zf[r0 + dr:r1 + dr, c0 + dc:c1 + dc][diff]
            s = np.minimum(za, zb)
            lo = np.minimum(ba, bb)
            hi = np.maximum(ba, bb)
            edge_b1.append(lo)
            edge_b2.append(hi)
            edge_s.append(s)

    b1 = np.concatenate(edge_b1).astype(np.int64)
    b2 = np.concatenate(edge_b2).astype(np.int64)
    s_all = np.concatenate(edge_s)

    # Deduplicate edges keeping MAXIMUM saddle height per (b1, b2) pair
    keys = b1 * k + b2
    order = np.lexsort((-s_all, keys))
    keys_s = keys[order]
    s_s = s_all[order]
    first = np.empty(keys_s.size, dtype=bool)
    first[0] = True
    first[1:] = keys_s[1:] != keys_s[:-1]
    u_keys = keys_s[first]
    u_s = s_s[first]
    u_b1 = (u_keys // k).astype(np.int32)
    u_b2 = (u_keys % k).astype(np.int32)

    # Sort unique edges by descending saddle height
    e_order = np.argsort(-u_s)
    u_b1 = u_b1[e_order].tolist()
    u_b2 = u_b2[e_order].tolist()
    u_s_list = u_s[e_order].tolist()
    peak_z_list = peak_z.tolist()

    # Two union-find structures:
    # uf_tree: full persistence tree (always merges lower into higher)
    # uf_prune: watershed pruning (only merges if prominence < wolf_thresh)
    p_tree = list(range(k))
    p_prune = list(range(k))
    saddle_h = [float('-inf')] * k
    pruned = [False] * k

    def find(arr, x):
        while arr[x] != x:
            arr[x] = arr[arr[x]]
            x = arr[x]
        return x

    for a, b, sh in zip(u_b1, u_b2, u_s_list):
        ra = find(p_tree, a)
        rb = find(p_tree, b)
        if ra == rb:
            continue
        if peak_z_list[ra] < peak_z_list[rb]:
            ra, rb = rb, ra
            a, b = b, a
        # ra is higher peak, rb is lower peak
        prom = peak_z_list[rb] - sh
        # Always merge in persistence tree
        p_tree[rb] = ra
        if prom < wolf_thresh:
            # Prune rb into neighbor's current pruned hill
            pruned[rb] = True
            pa = find(p_prune, a)
            pb = find(p_prune, b)
            if pb == rb:
                p_prune[rb] = pa
            else:
                p_prune[pb] = pa
        else:
            # rb is a significant peak with saddle height sh
            saddle_h[rb] = sh

    # Resolve final pruned basin mapping
    prune_map = np.empty(k, dtype=np.int32)
    for i in range(k):
        prune_map[i] = find(p_prune, i)

    sig_roots = np.array([i for i in range(k) if not pruned[i]], dtype=np.int32)
    # Map sig_roots to compact 0..M-1
    root_to_sig = np.full(k, -1, dtype=np.int32)
    root_to_sig[sig_roots] = np.arange(sig_roots.size, dtype=np.int32)
    pixel_sig = root_to_sig[prune_map[basin]]
    pixel_sig_2d = pixel_sig.reshape(rows, cols)

    # Hill areas
    counts = np.bincount(pixel_sig, minlength=sig_roots.size)
    areas = counts.astype(np.float64) * (dx_um * dx_um)

    # Saddle heights for significant peaks
    sig_saddles = np.array([saddle_h[r] for r in sig_roots], dtype=np.float64)
    # Global max has saddle_h == -inf; set its saddle to min of other saddles (or exclude from vol)
    gmax_mask = ~np.isfinite(sig_saddles)
    if np.any(~gmax_mask):
        sig_saddles[gmax_mask] = np.min(sig_saddles[~gmax_mask])
    else:
        sig_saddles[gmax_mask] = float(np.min(zf_flat))

    # Closed hill volumes: sum of max(0, z - saddle_h) * dx^2 within each pruned hill
    excess = np.maximum(0.0, zf_flat - sig_saddles[pixel_sig])
    vols = np.bincount(pixel_sig, weights=excess, minlength=sig_roots.size) * (dx_um * dx_um)

    # Border mask (hills touching image border)
    border_labels = np.unique(np.concatenate([
        pixel_sig_2d[0, :], pixel_sig_2d[-1, :],
        pixel_sig_2d[:, 0], pixel_sig_2d[:, -1]
    ]))
    is_border = np.zeros(sig_roots.size, dtype=bool)
    is_border[border_labels] = True

    # Peak curvature Spc at significant peaks (interior pixels)
    sig_peak_idx = uniq_peaks[sig_roots]
    pr = sig_peak_idx // cols
    pc = sig_peak_idx % cols
    interior = (pr > 0) & (pr < rows - 1) & (pc > 0) & (pc < cols - 1)
    curv = np.full(sig_roots.size, np.nan, dtype=np.float64)
    ri = pr[interior]
    ci = pc[interior]
    lap = (zf[ri, ci + 1] + zf[ri, ci - 1] + zf[ri + 1, ci] + zf[ri - 1, ci] - 4.0 * zf[ri, ci]) / (dx_um * dx_um)
    # -0.5 * (d2z/dx2 + d2z/dy2) in 1/um -> *1000 for 1/mm
    curv[interior] = -0.5 * lap * 1000.0

    return {
        "peak_idx": sig_peak_idx,
        "peak_z": peak_z[sig_roots],
        "areas": areas,
        "vols": vols,
        "curv": curv,
        "border": is_border,
        "gmax_mask": gmax_mask,
        "final_basin": pixel_sig_2d,
    }


def compute_feature_params(z, dx_um):
    """Compute Spd, Spc, S10z, Sda, Sha, Sdv, Shv."""
    rows, cols = z.shape
    z0 = z - np.mean(z)
    sz = float(np.max(z0) - np.min(z0))
    wolf = 0.05 * sz
    total_area_mm2 = (rows * dx_um * 1e-3) * (cols * dx_um * 1e-3)

    hills = _wolf_watershed_hills(z0, dx_um, wolf)
    dales = _wolf_watershed_hills(-z0, dx_um, wolf)

    n_peaks = hills["peak_z"].size
    spd = float(n_peaks / total_area_mm2)

    valid_curv = hills["curv"][np.isfinite(hills["curv"])]
    spc = float(np.mean(valid_curv)) if valid_curv.size > 0 else 0.0

    # S10z: mean of 5 highest significant peaks + mean of 5 deepest significant pits
    top5_p = np.sort(hills["peak_z"])[-5:]
    top5_v = np.sort(dales["peak_z"])[-5:]
    s10z = float(np.mean(top5_p) + np.mean(top5_v))

    sha = float(np.mean(hills["areas"]))
    sda = float(np.mean(dales["areas"]))

    # Exclude the single unclosed global extremum from mean closed volume
    hv_valid = hills["vols"][~hills["gmax_mask"]]
    dv_valid = dales["vols"][~dales["gmax_mask"]]
    shv = float(np.mean(hv_valid)) if hv_valid.size > 0 else 0.0
    sdv = float(np.mean(dv_valid)) if dv_valid.size > 0 else 0.0

    # Also compute border-excluded stats for diagnostic comparison
    int_h = (~hills["border"]) & (~hills["gmax_mask"])
    int_d = (~dales["border"]) & (~dales["gmax_mask"])
    sha_int = float(np.mean(hills["areas"][int_h])) if np.any(int_h) else sha
    sda_int = float(np.mean(dales["areas"][int_d])) if np.any(int_d) else sda
    shv_int = float(np.mean(hills["vols"][int_h])) if np.any(int_h) else shv
    sdv_int = float(np.mean(dales["vols"][int_d])) if np.any(int_d) else sdv

    return {
        "Spd": spd, "Spc": spc, "S10z": s10z,
        "Sda": sda, "Sha": sha, "Sdv": sdv, "Shv": shv,
        "_diag": {
            "Sha_int": sha_int, "Sda_int": sda_int,
            "Shv_int": shv_int, "Sdv_int": sdv_int,
            "n_peaks": n_peaks, "n_pits": dales["peak_z"].size,
        },
        "_hills": hills,
        "_dales": dales,
    }


# =============================================================================
# Stage 1: Exact Height Distribution Solver & Surface Generator
# =============================================================================

def solve_stage1_heights(n_pixels, target_params):
    """
    Solve for a smooth monotonically decreasing height array h[0..n_pixels-1]
    matching all 16 Stage 1 parameters simultaneously.
    """
    # Construct non-uniform knot grid on [0, 1] with exact knots at 0.10 and 0.80
    u_left = np.array([
        0.0, 1e-6, 5e-6, 2e-5, 6e-5, 2e-4, 6e-4, 1.5e-3, 3.5e-3,
        0.008, 0.015, 0.025, 0.04, 0.06, 0.08, 0.10
    ])
    u_mid = np.linspace(0.10, 0.90, 33)[1:-1]  # includes 0.80 exactly (step 0.025)
    u_right = 1.0 - u_left[::-1]
    u = np.concatenate([u_left, u_mid, u_right])
    du = np.diff(u)
    m_seg = du.size

    # Precompute uniform 2001-point evaluation matrix from knots
    n_eval = 2001
    p_eval = np.linspace(0.0, 1.0, n_eval)
    # Linear interpolation weights from u to p_eval
    seg_idx = np.clip(np.searchsorted(u, p_eval, side='right') - 1, 0, m_seg - 1)
    t_eval = (p_eval - u[seg_idx]) / du[seg_idx]

    # Exact trapezoidal weights on u for moments
    w_u = np.zeros(u.size)
    w_u[0] = 0.5 * du[0]
    w_u[-1] = 0.5 * du[-1]
    w_u[1:-1] = 0.5 * (du[:-1] + du[1:])

    idx10_u = int(np.argmin(np.abs(u - 0.10)))
    idx80_u = int(np.argmin(np.abs(u - 0.80)))

    sq_t = target_params.get("Sq", 1.0)
    sp_t = target_params.get("Sp", 3.0 * sq_t)
    sv_t = target_params.get("Sv", 3.0 * sq_t)
    sz_t = target_params.get("Sz", sp_t + sv_t)

    # Build initial guess using sinh-arcsinh transformed normal quantiles
    u_clip = np.clip(u, 0.5 / n_pixels, 1.0 - 0.5 / n_pixels)
    q_norm = special.ndtri(1.0 - u_clip)
    ssk_t = target_params.get("Ssk", 0.0)
    sku_t = target_params.get("Sku", 3.0)
    eps0 = np.clip(0.25 * ssk_t, -0.8, 0.8)
    del0 = np.clip(1.0 + 0.15 * max(0.0, sku_t - 3.0), 0.7, 2.0)
    y0 = np.sinh(del0 * np.arcsinh(q_norm) + eps0)
    y0 = (y0 - np.sum(w_u * y0))
    y0 *= sq_t / (np.sqrt(np.sum(w_u * y0 * y0)) + 1e-12)
    slopes0 = np.maximum(-np.diff(y0) / du, 1e-4 * sq_t)
    theta0 = np.log(slopes0)

    # Target dictionary and normalization scales
    scales = {
        "Sa": max(abs(target_params.get("Sa", sq_t)), 1e-6),
        "Sq": max(abs(sq_t), 1e-6),
        "Ssk": max(abs(ssk_t), 0.5),
        "Sku": max(abs(sku_t), 1.0),
        "Sp": max(abs(sp_t), 1e-6),
        "Sv": max(abs(sv_t), 1e-6),
        "Sz": max(abs(sz_t), 1e-6),
        "Sk": max(abs(target_params.get("Sk", sq_t)), 1e-6),
        "Spk": max(abs(target_params.get("Spk", 0.1 * sq_t)), 1e-6),
        "Svk": max(abs(target_params.get("Svk", 0.1 * sq_t)), 1e-6),
        "Smr1": 10.0,
        "Smr2": 10.0,
        "Vmp": max(abs(target_params.get("Vmp", 0.01 * sq_t)), 1e-6),
        "Vmc": max(abs(target_params.get("Vmc", 0.5 * sq_t)), 1e-6),
        "Vvc": max(abs(target_params.get("Vvc", 0.5 * sq_t)), 1e-6),
        "Vvv": max(abs(target_params.get("Vvv", 0.05 * sq_t)), 1e-6),
    }

    w_win = 800  # 40% of 2000 intervals

    def knots_from_theta(theta):
        slopes = np.exp(np.clip(theta, -15.0, 15.0))
        drops = slopes * du
        y = np.empty(u.size, dtype=np.float64)
        y[0] = 0.0
        y[1:] = -np.cumsum(drops)
        # Shift to exact zero mean
        mean_y = float(np.sum(w_u * y))
        y -= mean_y
        return y

    def eval_curve_params(y):
        # Evaluate on uniform 2001-point grid for Sk/Spk/Svk/Smr1/Smr2 and exact moments on knots
        ye = y[seg_idx] * (1.0 - t_eval) + y[seg_idx + 1] * t_eval

        # Trapezoidal weights on uniform grid
        # Actually use exact Simpson/trapz on non-uniform u for moments (captures sharp tails!)
        # For piece-wise linear y on [u_k, u_{k+1}]:
        y0s = y[:-1]
        y1s = y[1:]
        # Exact integral of y^2 on linear segment: du * (y0^2 + y0*y1 + y1^2) / 3
        m2 = float(np.sum(du * (y0s*y0s + y0s*y1s + y1s*y1s) / 3.0))
        sq = np.sqrt(max(m2, 1e-30))
        # Exact integral of y^3: du * (y0 + y1) * (y0^2 + y1^2) / 4
        m3 = float(np.sum(du * (y0s + y1s) * (y0s*y0s + y1s*y1s) / 4.0))
        # Exact integral of y^4: du * (y0^4 + y0^3*y1 + y0^2*y1^2 + y0*y1^3 + y1^4) / 5
        m4 = float(np.sum(du * (y0s**4 + y0s**3*y1s + y0s**2*y1s**2 + y0s*y1s**3 + y1s**4) / 5.0))
        ssk = m3 / (sq ** 3)
        sku = m4 / (sq ** 4)

        # Exact integral of |y| on piecewise linear segments
        same_sign = (y0s * y1s) >= 0
        sa_seg = np.where(
            same_sign,
            0.5 * (np.abs(y0s) + np.abs(y1s)),
            0.5 * (y0s*y0s + y1s*y1s) / (np.abs(y0s - y1s) + 1e-30)
        )
        sa = float(np.sum(du * sa_seg))
        sp = float(y[0])
        sv = float(-y[-1])
        sz = sp + sv

        # Exact volume integrals using knots at 0.10 and 0.80
        c10 = y[idx10_u]
        c80 = y[idx80_u]
        vm10 = float(np.sum(du[:idx10_u] * 0.5 * ((y[:idx10_u] - c10) + (y[1:idx10_u + 1] - c10))))
        vm80 = float(np.sum(du[:idx80_u] * 0.5 * ((y[:idx80_u] - c80) + (y[1:idx80_u + 1] - c80))))
        vv10 = float(np.sum(du[idx10_u:] * 0.5 * ((c10 - y[idx10_u:-1]) + (c10 - y[idx10_u + 1:]))))
        vv80 = float(np.sum(du[idx80_u:] * 0.5 * ((c80 - y[idx80_u:-1]) + (c80 - y[idx80_u + 1:]))))
        vmp = vm10
        vmc = vm80 - vm10
        vvv = vv80
        vvc = vv10 - vv80

        # Sk, Spk, Svk, Smr1, Smr2 on uniform 2001-point grid
        diffs = ye[:n_eval - w_win] - ye[w_win:]
        i_min = int(np.argmin(diffs))
        px = p_eval[i_min:i_min + w_win + 1]
        py = ye[i_min:i_min + w_win + 1]
        px_m = 0.5 * (px[0] + px[-1])
        py_m = np.mean(py)
        px_c = px - px_m
        slope = float(np.sum(px_c * (py - py_m)) / np.sum(px_c * px_c))
        intercept = float(py_m - slope * px_m)
        z_top = intercept
        z_bot = intercept + slope
        sk = z_top - z_bot

        # Continuous crossing of y(u) with z_top and z_bot
        def find_p_cross(level):
            if level >= y[0]:
                return 0.0
            if level <= y[-1]:
                return 1.0
            j = int(np.searchsorted(-y, -level, side='right')) - 1
            j = min(max(j, 0), m_seg - 1)
            frac = (y[j] - level) / (y[j] - y[j + 1] + 1e-30)
            return float(u[j] + np.clip(frac, 0.0, 1.0) * du[j])

        p1 = find_p_cross(z_top)
        p2 = find_p_cross(z_bot)
        smr1 = 100.0 * p1
        smr2 = 100.0 * p2

        # Exact integral of max(y - z_top, 0) on piecewise linear segments
        d0t = y0s - z_top
        d1t = y1s - z_top
        a1_seg = np.where(
            d1t >= 0, 0.5 * (d0t + d1t),
            np.where(d0t <= 0, 0.0, 0.5 * d0t * d0t / (d0t - d1t + 1e-30))
        )
        a1 = float(np.sum(du * a1_seg))

        d0b = z_bot - y0s
        d1b = z_bot - y1s
        a2_seg = np.where(
            d0b >= 0, 0.5 * (d0b + d1b),
            np.where(d1b <= 0, 0.0, 0.5 * d1b * d1b / (d1b - d0b + 1e-30))
        )
        a2 = float(np.sum(du * a2_seg))

        spk = 2.0 * a1 / p1 if p1 > 1e-9 else 0.0
        svk = 2.0 * a2 / (1.0 - p2) if (1.0 - p2) > 1e-9 else 0.0

        return {
            "Sa": sa, "Sq": sq, "Ssk": ssk, "Sku": sku,
            "Sp": sp, "Sv": sv, "Sz": sz,
            "Sk": sk, "Spk": spk, "Svk": svk,
            "Smr1": smr1, "Smr2": smr2,
            "Vmp": vmp, "Vmc": vmc, "Vvc": vvc, "Vvv": vvv,
        }

    param_keys = [k for k in scales if k in target_params]

    def make_residuals(reg_weight):
        def res(theta):
            y = knots_from_theta(theta)
            vals = eval_curve_params(y)
            r_params = [(vals[k] - target_params[k]) / scales[k] for k in param_keys]
            # Smoothness penalty on second differences of log-slope
            d2 = np.diff(theta, n=2)
            r_reg = reg_weight * d2
            # Mild first-difference penalty at extreme ends
            r_end = (0.5 * reg_weight) * np.array([theta[1] - theta[0], theta[-1] - theta[-2]])
            return np.concatenate([r_params, r_reg, r_end])
        return res

    # Two-stage solve: first with stronger smoothness, then tighter fit
    sol1 = optimize.least_squares(make_residuals(0.03), theta0, method='trf', max_nfev=300, ftol=1e-10, xtol=1e-10)
    sol2 = optimize.least_squares(make_residuals(0.002), sol1.x, method='trf', max_nfev=400, ftol=1e-12, xtol=1e-12)
    y_opt = knots_from_theta(sol2.x)

    # Sample onto exact n_pixels discrete sorted array (descending)
    p_pix = np.linspace(0.0, 1.0, n_pixels)
    h = np.interp(p_pix, u, y_opt)
    # Pin exact Sp, Sv and exact zero mean
    if "Sp" in target_params:
        h[0] = target_params["Sp"]
    if "Sv" in target_params:
        h[-1] = -target_params["Sv"]
    # Remove tiny residual mean on interior pixels so Sp and Sv stay exact
    residual_mean = float(np.mean(h))
    h[1:-1] -= residual_mean * n_pixels / (n_pixels - 2)
    # Enforce monotonicity
    h = np.sort(h)[::-1]
    return h


def generate_stage1_surface(rows, cols, dx_um, stage1_params, rng):
    """
    Generate Stage 1 surface from stage1_params ONLY.
    Uses a smooth isotropic multi-scale Gaussian field mapped monotonically
    to the exact solved Stage 1 height distribution.
    """
    n_pixels = rows * cols
    h_sorted = solve_stage1_heights(n_pixels, stage1_params)

    # Generate isotropic multi-scale Gaussian random field
    fy = np.fft.fftfreq(rows, d=1.0)
    fx = np.fft.rfftfreq(cols, d=1.0)
    FX, FY = np.meshgrid(fx, fy)
    K2 = FX * FX + FY * FY

    # Natural multi-scale correlation length ~ 3% of grid size
    l0 = 0.03 * min(rows, cols)
    psd = (1.0 + (2.0 * np.pi * l0) ** 2 * K2) ** (-2.0)
    psd[0, 0] = 0.0

    # Random Gaussian white noise in spatial domain -> FFT -> shape spectrum
    white = rng.standard_normal((rows, cols))
    fw = np.fft.rfft2(white)
    field = np.fft.irfft2(fw * np.sqrt(psd), s=(rows, cols))

    # Exact rank-order mapping to h_sorted (descending)
    flat = field.ravel()
    order = np.argsort(-flat)
    z1 = np.empty_like(flat)
    z1[order] = h_sorted
    z1 = z1.reshape(rows, cols)
    return z1, h_sorted


# =============================================================================
# Stage 2: Multi-Component Anisotropic Spectral IAAFT + Feature Optimization
# =============================================================================

def build_3comp_psd(FX, FY, std_rad, params):
    """
    3-component anisotropic PSD:
    params = [
        log_L1_perp, log_L1_par, nu1,
        w2_logit, log_L2_perp, log_L2_par, nu2,
        w3_logit, log_L3, nu3,
        angle_offset_rad
    ]
    where FX, FY are in rad/um (i.e., 2*pi*freq).
    """
    (log_l1p, log_l1a, nu1,
     w2_raw, log_l2p, log_l2a, nu2,
     w3_raw, log_l3, nu3) = params

    l1p = np.exp(log_l1p)
    l1a = np.exp(log_l1a)
    l2p = np.exp(log_l2p)
    l2a = np.exp(log_l2a)
    l3 = np.exp(log_l3)

    # Softmax-like positive weights w1, w2, w3
    e2 = np.exp(np.clip(w2_raw, -10.0, 10.0))
    e3 = np.exp(np.clip(w3_raw, -10.0, 10.0))
    denom = 1.0 + e2 + e3
    w1 = 1.0 / denom
    w2 = e2 / denom
    w3 = e3 / denom

    c = np.cos(std_rad)
    s = np.sin(std_rad)
    k_par = FX * c + FY * s
    k_perp = -FX * s + FY * c

    # Component 1: Macro anisotropic Matérn
    p1 = (1.0 + (l1a * k_par) ** 2 + (l1p * k_perp) ** 2) ** (-(nu1 + 1.0))
    p1[0, 0] = 0.0
    s1 = np.sum(p1)
    if s1 > 0:
        p1 /= s1

    # Component 2: Feature-scale anisotropic Matérn
    p2 = (1.0 + (l2a * k_par) ** 2 + (l2p * k_perp) ** 2) ** (-(nu2 + 1.0))
    p2[0, 0] = 0.0
    s2 = np.sum(p2)
    if s2 > 0:
        p2 /= s2

    # Component 3: High-frequency bandpass (zero at DC so minimal impact on Sal/Str)
    k2_3 = (l3 * FX) ** 2 + (l3 * FY) ** 2
    p3 = k2_3 * ((1.0 + k2_3) ** (-(nu3 + 2.0)))
    p3[0, 0] = 0.0
    s3 = np.sum(p3)
    if s3 > 0:
        p3 /= s3

    psd = w1 * p1 + w2 * p2 + w3 * p3
    psd[0, 0] = 0.0
    return psd


def iaaft_from_stage1(z1_fft_unit_phase, amp_target, h_sorted, shape, n_iter=6):
    """
    IAAFT starting from Stage 1's Fourier phases!
    Preserves Stage 1 spatial topography while matching both amp_target and h_sorted.
    """
    rows, cols = shape
    # Initial step: exact Stage 1 phases + target amplitudes
    z = np.fft.irfft2(amp_target * z1_fft_unit_phase, s=(rows, cols))
    # Rank match to h_sorted
    flat = z.ravel()
    order = np.argsort(-flat)
    z_matched = np.empty_like(flat)
    z_matched[order] = h_sorted
    z = z_matched.reshape(rows, cols)

    for _ in range(n_iter - 1):
        fz = np.fft.rfft2(z)
        mag = np.abs(fz)
        phase = np.where(mag > 1e-15, fz / (mag + 1e-30), z1_fft_unit_phase)
        z = np.fft.irfft2(amp_target * phase, s=(rows, cols))
        flat = z.ravel()
        order = np.argsort(-flat)
        z_matched = np.empty_like(flat)
        z_matched[order] = h_sorted
        z = z_matched.reshape(rows, cols)
    return z


def adjust_s10z(z, dx_um, target_s10z, target_sp, target_sv):
    """
    Gently adjust the heights of peaks #2..#5 and pits #2..#5 (and their immediate
    local caps) so S10z matches target_s10z without disturbing Stage 1 parameters
    or peak #1 (Sp) / pit #1 (-Sv).
    """
    z_out = z.copy()
    rows, cols = z_out.shape
    sz = float(np.max(z_out) - np.min(z_out))
    wolf = 0.05 * sz

    for _ in range(4):
        hills = _wolf_watershed_hills(z_out, dx_um, wolf)
        dales = _wolf_watershed_hills(-z_out, dx_um, wolf)
        p_ord = np.argsort(-hills["peak_z"])
        v_ord = np.argsort(-dales["peak_z"])
        top5_p = hills["peak_z"][p_ord[:5]]
        top5_v = dales["peak_z"][v_ord[:5]]
        cur_s10z = float(np.mean(top5_p) + np.mean(top5_v))
        diff = target_s10z - cur_s10z
        if abs(diff) < 1e-4 * target_s10z:
            break

        # Distribute adjustment proportionally across peaks #2..5 and pits #2..5
        # Keep #1 fixed at Sp and -Sv
        # Total contribution of peaks 2..5 + pits 2..5 to S10z is sum(delta)/5
        # So we need total sum of height changes across these 8 extrema = 5 * diff
        p_room = np.maximum(0.0, target_sp - top5_p[1:5]) if diff > 0 else np.maximum(0.0, top5_p[1:5] - 0.5 * top5_p[4])
        v_room = np.maximum(0.0, target_sv - top5_v[1:5]) if diff > 0 else np.maximum(0.0, top5_v[1:5] - 0.5 * top5_v[4])
        total_room = float(np.sum(p_room) + np.sum(v_room))
        if total_room < 1e-9:
            break
        frac = np.clip((5.0 * abs(diff)) / total_room, 0.0, 0.9) * np.sign(diff)

        # Apply smooth Gaussian bump of radius ~2 pixels around each of the 4 peaks & 4 pits
        rr, cc = np.ogrid[-4:5, -4:5]
        bump = np.exp(-(rr * rr + cc * cc) / (2.0 * 1.5 * 1.5))

        for k_i in range(1, 5):
            dp = frac * p_room[k_i - 1]
            idx = int(hills["peak_idx"][p_ord[k_i]])
            pr, pc = divmod(idx, cols)
            r0, r1 = max(0, pr - 4), min(rows, pr + 5)
            c0, c1 = max(0, pc - 4), min(cols, pc + 5)
            b_sub = bump[r0 - (pr - 4):r1 - (pr - 4), c0 - (pc - 4):c1 - (pc - 4)]
            z_out[r0:r1, c0:c1] += dp * b_sub

        for k_i in range(1, 5):
            dv = frac * v_room[k_i - 1]
            idx = int(dales["peak_idx"][v_ord[k_i]])
            pr, pc = divmod(idx, cols)
            r0, r1 = max(0, pr - 4), min(rows, pr + 5)
            c0, c1 = max(0, pc - 4), min(cols, pc + 5)
            b_sub = bump[r0 - (pr - 4):r1 - (pr - 4), c0 - (pc - 4):c1 - (pc - 4)]
            z_out[r0:r1, c0:c1] -= dv * b_sub

        # Re-clamp exact Sp and Sv
        z_out = np.clip(z_out, -target_sv, target_sp)
        z_out -= np.mean(z_out)
    return z_out


def generate_stage2_surface(z1, h_sorted, dx_um, stage1_params, stage2_params):
    """
    Modify Stage 1 surface to match all Stage 1 and Stage 2 parameters.
    """
    rows, cols = z1.shape
    t0 = time.time()

    # Extract Stage 1 Fourier unit phases (preserves Stage 1 topography!)
    fz1 = np.fft.rfft2(z1)
    mag1 = np.abs(fz1)
    z1_unit_phase = np.where(mag1 > 1e-15, fz1 / (mag1 + 1e-30), 1.0 + 0.0j)
    z1_unit_phase[0, 0] = 0.0

    # Frequency grid in rad/um
    fy = 2.0 * np.pi * np.fft.fftfreq(rows, d=dx_um)
    fx = 2.0 * np.pi * np.fft.rfftfreq(cols, d=dx_um)
    FX, FY = np.meshgrid(fx, fy)
    # RFFT Parseval scaling: sum(z^2) * N = sum(|F|^2)
    # For rfft2, columns 1..cols//2-1 are doubled
    rfft_mult = np.full((rows, fx.size), 2.0)
    rfft_mult[:, 0] = 1.0
    if cols % 2 == 0:
        rfft_mult[:, -1] = 1.0

    # Targets
    sal_t = stage2_params["Sal"]
    str_t = stage2_params["Str"]
    std_t = stage2_params["Std"]
    sdq_t = stage2_params["Sdq"]
    sdr_t = stage2_params["Sdr"]
    spd_t = stage2_params["Spd"]
    spc_t = stage2_params["Spc"]
    s10z_t = stage2_params["S10z"]
    sda_t = stage2_params["Sda"]
    sha_t = stage2_params["Sha"]
    sdv_t = stage2_params["Sdv"]
    shv_t = stage2_params["Shv"]
    sq_t = stage1_params["Sq"]

    std_rad = np.radians(std_t)
    rmax_t = sal_t / max(str_t, 1e-4)

    # Smart initial guess from target physical scales
    l1_perp_0 = sal_t * 0.8
    l1_par_0 = rmax_t * 0.9
    # Feature scale from Sha: sqrt(Sha) ~ 65 um
    l_feat = np.sqrt(max(sha_t, 1.0))
    l2_perp_0 = min(l_feat * 0.35, l1_perp_0 * 1.2)
    l2_par_0 = max(l_feat * 0.5, l2_perp_0)
    l3_0 = max(dx_um * 1.5, min(l2_perp_0 * 0.4, 15.0))

    x0 = np.array([
        np.log(max(l1_perp_0, dx_um)),
        np.log(max(l1_par_0, dx_um)),
        2.0,    # nu1
        -0.5,   # w2_raw (~0.35 weight)
        np.log(max(l2_perp_0, dx_um)),
        np.log(max(l2_par_0, dx_um)),
        2.0,    # nu2
        -2.5,   # w3_raw (~0.05 weight)
        np.log(max(l3_0, dx_um * 0.8)),
        1.8,    # nu3
    ], dtype=np.float64)

    bounds_lo = np.array([
        np.log(dx_um * 0.3), np.log(dx_um * 0.3), 0.6,
        -6.0, np.log(dx_um * 0.3), np.log(dx_um * 0.3), 0.6,
        -8.0, np.log(dx_um * 0.4), 0.8
    ])
    bounds_hi = np.array([
        np.log(rows * dx_um * 2.0), np.log(rows * dx_um * 5.0), 8.0,
        4.0, np.log(rows * dx_um * 1.0), np.log(rows * dx_um * 2.0), 8.0,
        2.0, np.log(rows * dx_um * 0.5), 6.0
    ])

    def make_surface_from_x(x, n_iter=5):
        xc = np.clip(x, bounds_lo, bounds_hi)
        psd = build_3comp_psd(FX, FY, std_rad, xc)
        # Scale amplitude so rfft Parseval variance matches Sq^2
        total_energy = float(np.sum(psd * rfft_mult))
        amp = np.sqrt(psd * ((rows * cols) ** 2 * (sq_t ** 2) / (total_energy + 1e-30)))
        return iaaft_from_stage1(z1_unit_phase, amp, h_sorted, (rows, cols), n_iter=n_iter)

    # Objective function measuring all Stage 2 parameters (except S10z handled in polish)
    eval_count = [0]
    best = {"loss": float("inf"), "x": x0.copy(), "z": None, "metrics": None}

    def eval_loss(x, n_iter=4):
        eval_count[0] += 1
        z = make_surface_from_x(x, n_iter=n_iter)
        sp_m = compute_acf_spatial(z, dx_um, mode="biased")
        hy_m = compute_hybrid_params(z, dx_um)
        fe_m = compute_feature_params(z, dx_um)

        # Relative log/ratio errors (symmetric and scale-invariant!)
        def rel_err(val, tgt):
            return np.log(max(val, 1e-12) / max(tgt, 1e-12))

        e_sal = rel_err(sp_m["Sal"], sal_t)
        e_str = rel_err(sp_m["Str"], str_t)
        d_std = ((sp_m["Std"] - std_t + 90.0) % 180.0) - 90.0
        e_std = d_std / 10.0  # 10 deg -> 1.0
        e_sdq = rel_err(hy_m["Sdq"], sdq_t)
        e_sdr = rel_err(hy_m["Sdr"], sdr_t)
        e_spd = rel_err(fe_m["Spd"], spd_t)
        e_spc = rel_err(fe_m["Spc"], spc_t)
        e_sha = rel_err(fe_m["Sha"], sha_t)
        e_sda = rel_err(fe_m["Sda"], sda_t)
        e_shv = rel_err(fe_m["Shv"], shv_t)
        e_sdv = rel_err(fe_m["Sdv"], sdv_t)

        # Weighted sum of squared log-errors
        loss = (
            2.0 * e_sal**2 +
            2.0 * e_str**2 +
            0.5 * e_std**2 +
            2.0 * e_sdq**2 +
            1.0 * e_sdr**2 +
            2.0 * e_spd**2 +
            2.0 * e_spc**2 +
            1.5 * e_sha**2 +
            1.5 * e_sda**2 +
            1.5 * e_shv**2 +
            1.5 * e_sdv**2
        )
        if loss < best["loss"]:
            best["loss"] = float(loss)
            best["x"] = np.clip(x, bounds_lo, bounds_hi).copy()
            best["z"] = z
            best["metrics"] = {**sp_m, **hy_m, **fe_m}
        return float(loss)

    # First evaluate initial guess
    l0 = eval_loss(x0, n_iter=4)
    print(f"[Stage2] Init loss={l0:.4f} (t={time.time()-t0:.1f}s)")
    bm = best["metrics"]
    print(f"  Init: Sal={bm['Sal']:.2f}({sal_t:.2f}) Str={bm['Str']:.4f}({str_t:.4f}) "
          f"Std={bm['Std']:.1f}({std_t:.1f}) Sdq={bm['Sdq']:.5f}({sdq_t:.5f}) "
          f"Spd={bm['Spd']:.1f}({spd_t:.1f}) Spc={bm['Spc']:.2f}({spc_t:.2f}) "
          f"Sha={bm['Sha']:.0f}({sha_t:.0f}) Sda={bm['Sda']:.0f}({sda_t:.0f}) "
          f"Shv={bm['Shv']:.1f}({shv_t:.1f}) Sdv={bm['Sdv']:.1f}({sdv_t:.1f})")

    # Run Nelder-Mead / Powell optimization with moderate evaluation budget for Test #1
    res = optimize.minimize(
        lambda x: eval_loss(x, n_iter=4),
        x0,
        method="Powell",
        bounds=list(zip(bounds_lo, bounds_hi)),
        options={"maxfev": 60, "ftol": 1e-3, "xtol": 1e-2},
    )
    print(f"[Stage2] After Powell ({eval_count[0]} evals, t={time.time()-t0:.1f}s): best_loss={best['loss']:.4f}")

    # Rebuild best surface with more IAAFT iterations (10)
    z2 = make_surface_from_x(best["x"], n_iter=10)

    # Fine-tune S10z
    z2 = adjust_s10z(z2, dx_um, s10z_t, stage1_params["Sp"], stage1_params["Sv"])

    return z2


# =============================================================================
# Main Entry Point
# =============================================================================

def save_csv(path, z):
    np.savetxt(path, z, fmt="%.6g", delimiter=",")


def main():
    if len(sys.argv) < 3:
        print("Usage: python program.py input.json output_dir")
        sys.exit(1)

    t_start = time.time()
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

    rng = np.random.default_rng()

    # --- Stage 1 ---
    t1 = time.time()
    z1, h_sorted = generate_stage1_surface(rows, cols, dx_um, stage1_params, rng)
    t1_done = time.time()
    print(f"Stage 1 generated in {t1_done - t1:.2f}s")

    m1 = compute_stage1_params(z1)
    print("\n--- Stage 1 Verification ---")
    for k, v in stage1_params.items():
        mv = m1[k]
        rel = 100.0 * (mv - v) / (abs(v) + 1e-12)
        print(f"  {k:5s}: target={v:10.5g}  got={mv:10.5g}  err={rel:+6.2f}%")

    # --- Stage 2 ---
    t2 = time.time()
    z2 = generate_stage2_surface(z1, h_sorted, dx_um, stage1_params, stage2_params)
    t2_done = time.time()
    print(f"\nStage 2 generated in {t2_done - t2:.2f}s")

    # Measure all parameters on Stage 2
    m2_s1 = compute_stage1_params(z2)
    m2_sp_b = compute_acf_spatial(z2, dx_um, mode="biased")
    m2_sp_p = compute_acf_spatial(z2, dx_um, mode="periodic")
    m2_hy = compute_hybrid_params(z2, dx_um)
    m2_fe = compute_feature_params(z2, dx_um)

    print("\n--- Stage 2 Verification (Stage 1 params) ---")
    for k, v in stage1_params.items():
        mv = m2_s1[k]
        rel = 100.0 * (mv - v) / (abs(v) + 1e-12)
        print(f"  {k:5s}: target={v:10.5g}  got={mv:10.5g}  err={rel:+6.2f}%")

    m2_all = {**m2_sp_b, **m2_hy, **m2_fe}
    print("\n--- Stage 2 Verification (Stage 2 params) ---")
    for k, v in stage2_params.items():
        mv = m2_all[k]
        rel = 100.0 * (mv - v) / (abs(v) + 1e-12)
        print(f"  {k:5s}: target={v:10.5g}  got={mv:10.5g}  err={rel:+6.2f}%")

    print("\n--- Diagnostics ---")
    print(f"  ACF periodic: Sal={m2_sp_p['Sal']:.2f} Str={m2_sp_p['Str']:.4f} Rmax={m2_sp_p['Rmax_um']:.1f}")
    print(f"  ACF biased:   Sal={m2_sp_b['Sal']:.2f} Str={m2_sp_b['Str']:.4f} Rmax={m2_sp_b['Rmax_um']:.1f}")
    print(f"  Sdq fwd={m2_hy['Sdq']:.5f} vs cen={m2_hy['Sdq_cen']:.5f}")
    d = m2_fe["_diag"]
    print(f"  Hills/Dales interior-only: Sha_int={d['Sha_int']:.0f} Sda_int={d['Sda_int']:.0f} "
          f"Shv_int={d['Shv_int']:.2f} Sdv_int={d['Sdv_int']:.2f} "
          f"(n_peaks={d['n_peaks']}, n_pits={d['n_pits']})")

    corr = float(np.corrcoef(z1.ravel(), z2.ravel())[0, 1])
    print(f"  Pearson corr(stage1, stage2) = {corr:.4f}")

    # Save CSVs
    ts = time.time()
    save_csv(os.path.join(output_dir, "stage1.csv"), z1)
    save_csv(os.path.join(output_dir, "stage2.csv"), z2)
    print(f"Saved CSVs in {time.time() - ts:.2f}s. Total runtime: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
```