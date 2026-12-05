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

    z_desc = np.sort(z0)[::-1]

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

    m_pts = 1001
    p_grid = np.linspace(0.0, 1.0, m_pts)
    idx_grid = np.round(p_grid * (n - 1)).astype(np.int64)
    smc = z_desc[idx_grid]

    w = 400
    diffs = smc[:m_pts - w] - smc[w:]
    i_min = int(np.argmin(diffs))

    px = p_grid[i_min:i_min + w + 1]
    py = smc[i_min:i_min + w + 1]
    px_mean = np.mean(px)
    py_mean = np.mean(py)
    slope = float(np.sum((px - px_mean) * (py - py_mean)) / np.sum((px - px_mean) ** 2))
    intercept = float(py_mean - slope * px_mean)

    z_top = intercept
    z_bot = intercept + slope
    sk = float(z_top - z_bot)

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


def make_plane_basis(rows, cols):
    """Orthonormal linear plane basis (px, py) with zero mean."""
    yy, xx = np.mgrid[0:rows, 0:cols]
    px = xx.astype(np.float64) - 0.5 * (cols - 1)
    py = yy.astype(np.float64) - 0.5 * (rows - 1)
    nx = float(np.sqrt(np.sum(px * px)))
    ny = float(np.sqrt(np.sum(py * py)))
    if nx > 0:
        px /= nx
    if ny > 0:
        py /= ny
    return px, py


def rank_map_zero_plane(field, h_sorted, px, py, n_tilt_steps=2):
    """
    Monotonically rank-map `field` to `h_sorted` while cancelling least-squares
    linear plane tilt in the mapped surface so BOTH mean-leveled and plane-leveled
    evaluations give identical parameters.
    """
    rows, cols = field.shape
    f = field - float(np.sum(field * px)) * px - float(np.sum(field * py)) * py

    flat = f.ravel()
    order = np.argsort(-flat)
    z_m = np.empty_like(flat)
    z_m[order] = h_sorted
    z_m = z_m.reshape(rows, cols)

    if n_tilt_steps > 0:
        std_z = float(np.std(z_m)) + 1e-12
        for _ in range(n_tilt_steps):
            cx = float(np.sum(z_m * px))
            cy = float(np.sum(z_m * py))
            if (cx * cx + cy * cy) < (1e-6 * std_z * std_z * rows * cols):
                break
            gain = (float(np.std(f)) + 1e-12) / std_z
            f = f - (0.9 * gain) * (cx * px + cy * py)
            flat = f.ravel()
            order = np.argsort(-flat)
            z_m = np.empty_like(flat)
            z_m[order] = h_sorted
            z_m = z_m.reshape(rows, cols)

    return z_m


class SpatialEvaluator:
    """Precomputes FFT grids and Hann windows for fast repeated Sal/Str/Std evaluation."""

    def __init__(self, rows, cols, dx_um):
        self.rows = rows
        self.cols = cols
        self.dx_um = dx_um
        self.nr = 1 << int(np.ceil(np.log2(2 * rows - 1)))
        self.nc = 1 << int(np.ceil(np.log2(2 * cols - 1)))

        wy = np.hanning(rows)[:, None]
        wx = np.hanning(cols)[None, :]
        self.win = wy * wx

        fy = np.fft.fftfreq(rows, d=dx_um)
        fx = np.fft.rfftfreq(cols, d=dx_um)
        FX, FY = np.meshgrid(fx, fy)
        R_f = np.hypot(FX, FY)
        TH_f = np.degrees(np.arctan2(FY, FX)) % 180.0
        f_max = min(float(np.max(np.abs(fx))), float(np.max(np.abs(fy))))
        f_min = 2.0 / (min(rows, cols) * dx_um)
        valid = (R_f > f_min) & (R_f <= f_max)
        mult = np.full(FX.shape, 2.0, dtype=np.float64)
        mult[:, 0] = 1.0
        if cols % 2 == 0:
            mult[:, -1] = 1.0
        self.valid_mask = valid
        self.valid_mult = mult[valid]
        self.bin_idx = np.clip((TH_f[valid] * 2.0).astype(np.int32), 0, 359)
        self.angles = np.linspace(0.0, np.pi, 360, endpoint=False)

    def evaluate(self, z, mode="biased"):
        rows, cols, dx_um = self.rows, self.cols, self.dx_um
        z0 = z - np.mean(z)
        if np.all(z0 == 0):
            return {"Sal": 0.0, "Str": 1.0, "Std": 0.0, "Rmax_um": 0.0}

        if mode == "biased":
            fz = np.fft.rfft2(z0, s=(self.nr, self.nc))
            acf_full = np.fft.irfft2(fz * np.conj(fz), s=(self.nr, self.nc))
            acf_full /= acf_full[0, 0]
            acf = np.fft.fftshift(acf_full)
            cr, cc = self.nr // 2, self.nc // 2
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

        ar, ac = acf_c.shape

        def ray_crossing(theta):
            ct = np.cos(theta)
            st = np.sin(theta)
            if ct > 1e-9:
                rmax_c = (ac - 2.001 - origin_c) / ct
            elif ct < -1e-9:
                rmax_c = (origin_c - 0.001) / (-ct)
            else:
                rmax_c = 1e9
            if st > 1e-9:
                rmax_r = (ar - 2.001 - origin_r) / st
            elif st < -1e-9:
                rmax_r = (origin_r - 0.001) / (-st)
            else:
                rmax_r = 1e9
            rmax = max(1.0, min(rmax_c, rmax_r))
            nsteps = int(rmax) + 1
            rs = np.arange(nsteps, dtype=np.float64)
            xs = origin_c + rs * ct
            ys = origin_r + rs * st
            x0 = np.clip(np.floor(xs).astype(np.int64), 0, ac - 2)
            y0 = np.clip(np.floor(ys).astype(np.int64), 0, ar - 2)
            fx = xs - x0
            fy = ys - y0
            vals = ((1.0 - fy) * (1.0 - fx) * acf_c[y0, x0] +
                    (1.0 - fy) * fx * acf_c[y0, x0 + 1] +
                    fy * (1.0 - fx) * acf_c[y0 + 1, x0] +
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

        r_vals = np.array([ray_crossing(th) for th in self.angles])
        i_min = int(np.argmin(r_vals))
        i_max = int(np.argmax(r_vals))
        fine_min = np.linspace(self.angles[i_min] - 0.015, self.angles[i_min] + 0.015, 15)
        fine_max = np.linspace(self.angles[i_max] - 0.015, self.angles[i_max] + 0.015, 15)
        sal_px = float(min(r_vals[i_min], min(ray_crossing(th) for th in fine_min)))
        rmax_px = float(max(r_vals[i_max], max(ray_crossing(th) for th in fine_max)))

        sal = sal_px * dx_um
        str_val = sal_px / rmax_px if rmax_px > 0 else 1.0

        zw = z0 * self.win
        fzw = np.fft.rfft2(zw)
        ps = (fzw.real * fzw.real + fzw.imag * fzw.imag)[self.valid_mask] * self.valid_mult
        ang_spec = np.bincount(self.bin_idx, weights=ps, minlength=360)
        kern = np.array([0.05, 0.12, 0.20, 0.26, 0.20, 0.12, 0.05])
        ang_pad = np.concatenate([ang_spec[-3:], ang_spec, ang_spec[:3]])
        ang_smooth = np.convolve(ang_pad, kern, mode='same')[3:-3]
        pk = int(np.argmax(ang_smooth))
        ym = ang_smooth[(pk - 1) % 360]
        y0 = ang_smooth[pk]
        yp = ang_smooth[(pk + 1) % 360]
        denom = (ym - 2.0 * y0 + yp)
        delta = 0.5 * (ym - yp) / denom if abs(denom) > 1e-15 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        theta_fft = ((pk + delta + 0.5) * 0.5) % 180.0
        std_deg = (theta_fft + 90.0) % 180.0

        return {"Sal": sal, "Str": str_val, "Std": std_deg, "Rmax_um": rmax_px * dx_um}


def compute_hybrid_params(z, dx_um, with_diag=False):
    """Compute Sdq and Sdr."""
    dz_x = (z[:, 1:] - z[:, :-1]) / dx_um
    dz_y = (z[1:, :] - z[:-1, :]) / dx_um
    gx = dz_x[:-1, :]
    gy = dz_y[:, :-1]
    grad2 = gx * gx + gy * gy
    sdq_fwd = float(np.sqrt(np.mean(grad2)))
    sdr_fwd = float(100.0 * np.mean(np.sqrt(1.0 + grad2) - 1.0))

    if not with_diag:
        return {"Sdq": sdq_fwd, "Sdr": sdr_fwd}

    gy_c, gx_c = np.gradient(z, dx_um)
    sdq_cen = float(np.sqrt(np.mean(gx_c * gx_c + gy_c * gy_c)))

    # ISO 25178-3 7-point Lagrange derivative
    if z.shape[0] > 7 and z.shape[1] > 7:
        gx7 = (z[3:-3, 6:] - 9*z[3:-3, 5:-1] + 45*z[3:-3, 4:-2]
               - 45*z[3:-3, 2:-4] + 9*z[3:-3, 1:-5] - z[3:-3, :-6]) / (60.0 * dx_um)
        gy7 = (z[6:, 3:-3] - 9*z[5:-1, 3:-3] + 45*z[4:-2, 3:-3]
               - 45*z[2:-4, 3:-3] + 9*z[1:-5, 3:-3] - z[:-6, 3:-3]) / (60.0 * dx_um)
        sdq_7pt = float(np.sqrt(np.mean(gx7 * gx7 + gy7 * gy7)))
    else:
        sdq_7pt = sdq_fwd

    # 2-triangle cell Sdr
    gx_r = dz_x[1:, :]
    gy_b = dz_y[:, 1:]
    a1 = 0.5 * np.sqrt(1.0 + gx * gx + gy * gy)
    a2 = 0.5 * np.sqrt(1.0 + gx_r * gx_r + gy_b * gy_b)
    sdr_tri = float(100.0 * np.mean(a1 + a2 - 1.0))

    return {
        "Sdq": sdq_fwd, "Sdr": sdr_fwd,
        "Sdq_cen": sdq_cen, "Sdq_7pt": sdq_7pt, "Sdr_tri": sdr_tri,
    }


def _wolf_watershed_hills(z, dx_um, wolf_thresh):
    """Fast exact steepest-ascent watershed + Wolf pruning for hills (peaks)."""
    rows, cols = z.shape
    n = rows * cols
    zf = z.astype(np.float64, copy=False)
    best_val = zf.copy()
    idx_grid = np.arange(n, dtype=np.int32).reshape(rows, cols)
    parent = idx_grid.copy()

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
        better = (nb_val > cur_val) | ((nb_val == cur_val) & (nb_idx > cur_par))
        cur_val[better] = nb_val[better]
        cur_par[better] = nb_idx[better]

    p = parent.ravel()
    for _ in range(12):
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

    uniq_peaks, basin = np.unique(p, return_inverse=True)
    k = uniq_peaks.size
    basin_2d = basin.reshape(rows, cols).astype(np.int32)
    zf_flat = zf.ravel()
    peak_z = zf_flat[uniq_peaks]

    if k == 1:
        return {
            "peak_idx": uniq_peaks,
            "peak_z": peak_z,
            "areas": np.array([n * dx_um * dx_um]),
            "vols": np.array([0.0]),
            "curv": np.array([0.0]),
            "border": np.array([True]),
            "gmax_mask": np.array([True]),
        }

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

    e_order = np.argsort(-u_s)
    u_b1 = u_b1[e_order].tolist()
    u_b2 = u_b2[e_order].tolist()
    u_s_list = u_s[e_order].tolist()
    peak_z_list = peak_z.tolist()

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
        prom = peak_z_list[rb] - sh
        p_tree[rb] = ra
        if prom < wolf_thresh:
            pruned[rb] = True
            pa = find(p_prune, a)
            pb = find(p_prune, b)
            if pb == rb:
                p_prune[rb] = pa
            else:
                p_prune[pb] = pa
        else:
            saddle_h[rb] = sh

    prune_map = np.empty(k, dtype=np.int32)
    for i in range(k):
        prune_map[i] = find(p_prune, i)

    sig_roots = np.array([i for i in range(k) if not pruned[i]], dtype=np.int32)
    root_to_sig = np.full(k, -1, dtype=np.int32)
    root_to_sig[sig_roots] = np.arange(sig_roots.size, dtype=np.int32)
    pixel_sig = root_to_sig[prune_map[basin]]
    pixel_sig_2d = pixel_sig.reshape(rows, cols)

    counts = np.bincount(pixel_sig, minlength=sig_roots.size)
    areas = counts.astype(np.float64) * (dx_um * dx_um)

    sig_saddles = np.array([saddle_h[r] for r in sig_roots], dtype=np.float64)
    gmax_mask = ~np.isfinite(sig_saddles)
    if np.any(~gmax_mask):
        sig_saddles[gmax_mask] = np.min(sig_saddles[~gmax_mask])
    else:
        sig_saddles[gmax_mask] = float(np.min(zf_flat))

    excess = np.maximum(0.0, zf_flat - sig_saddles[pixel_sig])
    vols = np.bincount(pixel_sig, weights=excess, minlength=sig_roots.size) * (dx_um * dx_um)

    border_labels = np.unique(np.concatenate([
        pixel_sig_2d[0, :], pixel_sig_2d[-1, :],
        pixel_sig_2d[:, 0], pixel_sig_2d[:, -1]
    ]))
    is_border = np.zeros(sig_roots.size, dtype=bool)
    is_border[border_labels] = True

    sig_peak_idx = uniq_peaks[sig_roots]
    pr = sig_peak_idx // cols
    pc = sig_peak_idx % cols
    interior = (pr > 0) & (pr < rows - 1) & (pc > 0) & (pc < cols - 1)
    curv = np.full(sig_roots.size, np.nan, dtype=np.float64)
    ri = pr[interior]
    ci = pc[interior]
    lap = (zf[ri, ci + 1] + zf[ri, ci - 1] + zf[ri + 1, ci] + zf[ri - 1, ci] - 4.0 * zf[ri, ci]) / (dx_um * dx_um)
    curv[interior] = -0.5 * lap * 1000.0

    return {
        "peak_idx": sig_peak_idx,
        "peak_z": peak_z[sig_roots],
        "areas": areas,
        "vols": vols,
        "curv": curv,
        "border": is_border,
        "gmax_mask": gmax_mask,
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

    k5p = min(5, hills["peak_z"].size)
    k5v = min(5, dales["peak_z"].size)
    top5_p = np.sort(hills["peak_z"])[-k5p:]
    top5_v = np.sort(dales["peak_z"])[-k5v:]
    s10z = float(np.mean(top5_p) + np.mean(top5_v))

    sha = float(np.mean(hills["areas"]))
    sda = float(np.mean(dales["areas"]))

    hv_valid = hills["vols"][~hills["gmax_mask"]]
    dv_valid = dales["vols"][~dales["gmax_mask"]]
    shv = float(np.mean(hv_valid)) if hv_valid.size > 0 else float(np.mean(hills["vols"]))
    sdv = float(np.mean(dv_valid)) if dv_valid.size > 0 else float(np.mean(dales["vols"]))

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
    }


# =============================================================================
# Stage 1: Exact Height Distribution Solver & Surface Generator
# =============================================================================

def solve_stage1_heights(n_pixels, target_params):
    """Solve for smooth monotonically decreasing height array matching all 16 Stage 1 params."""
    u_left = np.array([
        0.0, 1e-6, 5e-6, 2e-5, 6e-5, 2e-4, 6e-4, 1.5e-3, 3.5e-3,
        0.008, 0.015, 0.025, 0.04, 0.06, 0.08, 0.10
    ])
    u_mid = np.linspace(0.10, 0.90, 33)[1:-1]
    u_right = 1.0 - u_left[::-1]
    u = np.concatenate([u_left, u_mid, u_right])
    du = np.diff(u)
    m_seg = du.size

    n_eval = 2001
    p_eval = np.linspace(0.0, 1.0, n_eval)
    seg_idx = np.clip(np.searchsorted(u, p_eval, side='right') - 1, 0, m_seg - 1)
    t_eval = (p_eval - u[seg_idx]) / du[seg_idx]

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

    u_clip = np.clip(u, 0.5 / n_pixels, 1.0 - 0.5 / n_pixels)
    q_norm = special.ndtri(1.0 - u_clip)
    ssk_t = target_params.get("Ssk", 0.0)
    sku_t = target_params.get("Sku", 3.0)
    eps0 = np.clip(0.25 * ssk_t, -0.8, 0.8)
    del0 = np.clip(1.0 + 0.15 * (sku_t - 3.0), 0.5, 2.0)
    y0 = np.sinh(del0 * np.arcsinh(q_norm) + eps0)
    y0 = y0 - np.sum(w_u * y0)
    y0 *= sq_t / (np.sqrt(np.sum(w_u * y0 * y0)) + 1e-12)
    slopes0 = np.maximum(-np.diff(y0) / du, 1e-4 * sq_t)
    theta0 = np.log(slopes0)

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

    w_win = 800

    def knots_from_theta(theta):
        slopes = np.exp(np.clip(theta, -15.0, 15.0))
        drops = slopes * du
        y = np.empty(u.size, dtype=np.float64)
        y[0] = 0.0
        y[1:] = -np.cumsum(drops)
        y -= float(np.sum(w_u * y))
        return y

    def eval_curve_params(y):
        ye = y[seg_idx] * (1.0 - t_eval) + y[seg_idx + 1] * t_eval
        y0s = y[:-1]
        y1s = y[1:]
        m2 = float(np.sum(du * (y0s*y0s + y0s*y1s + y1s*y1s) / 3.0))
        sq = np.sqrt(max(m2, 1e-30))
        m3 = float(np.sum(du * (y0s + y1s) * (y0s*y0s + y1s*y1s) / 4.0))
        m4 = float(np.sum(du * (y0s**4 + y0s**3*y1s + y0s**2*y1s**2 + y0s*y1s**3 + y1s**4) / 5.0))
        ssk = m3 / (sq ** 3)
        sku = m4 / (sq ** 4)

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

        diffs = ye[:n_eval - w_win] - ye[w_win:]
        i_min = int(np.argmin(diffs))
        px_g = p_eval[i_min:i_min + w_win + 1]
        py_g = ye[i_min:i_min + w_win + 1]
        px_m = 0.5 * (px_g[0] + px_g[-1])
        py_m = np.mean(py_g)
        px_c = px_g - px_m
        slope = float(np.sum(px_c * (py_g - py_m)) / np.sum(px_c * px_c))
        intercept = float(py_m - slope * px_m)
        z_top = intercept
        z_bot = intercept + slope
        sk = z_top - z_bot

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
            d2 = np.diff(theta, n=2)
            r_reg = reg_weight * d2
            r_end = (0.5 * reg_weight) * np.array([theta[1] - theta[0], theta[-1] - theta[-2]])
            return np.concatenate([r_params, r_reg, r_end])
        return res

    sol1 = optimize.least_squares(make_residuals(0.03), theta0, method='trf', max_nfev=300, ftol=1e-10, xtol=1e-10)
    sol2 = optimize.least_squares(make_residuals(0.002), sol1.x, method='trf', max_nfev=400, ftol=1e-12, xtol=1e-12)
    y_opt = knots_from_theta(sol2.x)

    p_pix = np.linspace(0.0, 1.0, n_pixels)
    h = np.interp(p_pix, u, y_opt)
    if "Sp" in target_params:
        h[0] = target_params["Sp"]
    if "Sv" in target_params:
        h[-1] = -target_params["Sv"]
    residual_mean = float(np.mean(h))
    h[1:-1] -= residual_mean * n_pixels / (n_pixels - 2)
    h = np.sort(h)[::-1]
    return h


def generate_stage1_surface(rows, cols, dx_um, stage1_params, rng, px, py):
    """Generate Stage 1 surface from stage1_params ONLY, with zero least-squares plane."""
    n_pixels = rows * cols
    h_sorted = solve_stage1_heights(n_pixels, stage1_params)

    fy = np.fft.fftfreq(rows, d=1.0)
    fx = np.fft.rfftfreq(cols, d=1.0)
    FX, FY = np.meshgrid(fx, fy)
    K2 = FX * FX + FY * FY

    l0 = 0.03 * min(rows, cols)
    psd = (1.0 + (2.0 * np.pi * l0) ** 2 * K2) ** (-2.0)
    psd[0, 0] = 0.0

    white = rng.standard_normal((rows, cols))
    fw = np.fft.rfft2(white)
    field = np.fft.irfft2(fw * np.sqrt(psd), s=(rows, cols))

    z1 = rank_map_zero_plane(field, h_sorted, px, py, n_tilt_steps=3)
    return z1, h_sorted


# =============================================================================
# Stage 2: Multi-Component Anisotropic Spectral IAAFT + Height Modulation
# =============================================================================

def matern_02_factor(nu):
    """Approximate ratio (r_0.2 / L) for 2D Matérn PSD (1 + (L*k)^2)^-(nu+1)."""
    return 1.61 * ((2.0 * max(nu, 0.25)) ** 0.59)


def build_3comp_psd_parts(FX, FY, std_rad, params):
    """Build 3-component anisotropic PSD and per-component spectral fractions."""
    (log_l1p, log_l1a, nu1,
     w2_raw, log_l2p, log_l2a, nu2,
     w3_raw, log_l3, nu3,
     ang_u, a2_u, a3_u) = params

    ang_off = ang_u - 2.0
    alpha2 = a2_u - 2.0
    alpha3 = a3_u - 2.0

    c1 = matern_02_factor(nu1)
    c2 = matern_02_factor(nu2)
    l1p = np.exp(log_l1p) / c1
    l1a = np.exp(log_l1a) / c1
    l2p = np.exp(log_l2p) / c2
    l2a = np.exp(log_l2a) / c2
    l3 = np.exp(log_l3) / matern_02_factor(nu3)

    e2 = np.exp(np.clip(w2_raw, -10.0, 10.0))
    e3 = np.exp(np.clip(w3_raw, -10.0, 10.0))
    denom = 1.0 + e2 + e3
    w1 = 1.0 / denom
    w2 = e2 / denom
    w3 = e3 / denom

    ang = std_rad + ang_off
    c = np.cos(ang)
    s = np.sin(ang)
    k_par = FX * c + FY * s
    k_perp = -FX * s + FY * c

    p1 = (1.0 + (l1a * k_par) ** 2 + (l1p * k_perp) ** 2) ** (-(nu1 + 1.0))
    p1[0, 0] = 0.0
    s1 = float(np.sum(p1))
    if s1 > 0:
        p1 /= s1

    p2 = (1.0 + (l2a * k_par) ** 2 + (l2p * k_perp) ** 2) ** (-(nu2 + 1.0))
    p2[0, 0] = 0.0
    s2 = float(np.sum(p2))
    if s2 > 0:
        p2 /= s2

    k2_3 = (l3 * FX) ** 2 + (l3 * FY) ** 2
    p3 = k2_3 * ((1.0 + k2_3) ** (-(nu3 + 2.0)))
    p3[0, 0] = 0.0
    s3 = float(np.sum(p3))
    if s3 > 0:
        p3 /= s3

    wp1 = w1 * p1
    wp2 = w2 * p2
    wp3 = w3 * p3
    psd = wp1 + wp2 + wp3
    psd[0, 0] = 0.0

    inv = 1.0 / (psd + 1e-30)
    f1 = wp1 * inv
    f2 = wp2 * inv
    f3 = wp3 * inv
    f1[0, 0] = 0.0
    f2[0, 0] = 0.0
    f3[0, 0] = 0.0
    return psd, f1, f2, f3, alpha2, alpha3


def synthesize_iaaft_modulated(z1_unit_phase, amp_target, f1, f2, f3, alpha2, alpha3,
                               h_sorted, shape, px, py, n_iter=6):
    """
    IAAFT starting from Stage 1's Fourier phases, with height-dependent
    amplitude modulation and zero least-squares plane enforcement.
    """
    rows, cols = shape
    phase = z1_unit_phase

    for it in range(n_iter):
        spec = amp_target * phase
        if it == n_iter - 1:
            x1 = np.fft.irfft2(spec * f1, s=(rows, cols))
            x2 = np.fft.irfft2(spec * f2, s=(rows, cols))
            x3 = np.fft.irfft2(spec * f3, s=(rows, cols))
            s1 = float(np.std(x1)) + 1e-12
            mod_base = np.tanh(x1 / s1)
            z = x1 + (1.0 + alpha2 * mod_base) * x2 + (1.0 + alpha3 * mod_base) * x3
            z = rank_map_zero_plane(z, h_sorted, px, py, n_tilt_steps=2)
        else:
            z = np.fft.irfft2(spec, s=(rows, cols))
            # Remove plane tilt before rank-map on intermediate iterations
            z = z - float(np.sum(z * px)) * px - float(np.sum(z * py)) * py
            flat = z.ravel()
            order = np.argsort(-flat)
            z_matched = np.empty_like(flat)
            z_matched[order] = h_sorted
            z = z_matched.reshape(rows, cols)

            fz = np.fft.rfft2(z)
            mag = np.abs(fz)
            phase = np.where(mag > 1e-15, fz / (mag + 1e-30), z1_unit_phase)
            phase[0, 0] = 0.0

    return z


def adjust_s10z(z, dx_um, target_s10z, target_sp, target_sv):
    """
    Adjust significant peaks #2..#5 and pits #2..#5 (and any runner-ups when lowering)
    with ultra-tight 3x3 caps so S10z hits target accurately with minimal impact on Sku/Spc.
    """
    z_out = z.copy()
    rows, cols = z_out.shape
    sz = float(np.max(z_out) - np.min(z_out))
    wolf = 0.05 * sz

    # Tight 3x3 cap (sigma=0.7) -> minimal pixel footprint
    rr, cc = np.ogrid[-1:2, -1:2]
    bump = np.exp(-(rr * rr + cc * cc) / (2.0 * 0.70 * 0.70))

    max_pos = int(np.argmax(z_out))
    min_pos = int(np.argmin(z_out))

    for _ in range(12):
        hills = _wolf_watershed_hills(z_out, dx_um, wolf)
        dales = _wolf_watershed_hills(-z_out, dx_um, wolf)
        k5p = min(5, hills["peak_z"].size)
        k5v = min(5, dales["peak_z"].size)
        if k5p < 2 or k5v < 2:
            break
        p_ord = np.argsort(-hills["peak_z"])
        v_ord = np.argsort(-dales["peak_z"])
        top5_p = hills["peak_z"][p_ord[:k5p]]
        top5_v = dales["peak_z"][v_ord[:k5v]]
        cur_s10z = float(np.mean(top5_p) + np.mean(top5_v))
        diff = target_s10z - cur_s10z
        if abs(diff) < 2e-4 * target_s10z:
            break

        if diff > 0:
            p_room = np.maximum(0.0, target_sp - top5_p[1:k5p])
            v_room = np.maximum(0.0, target_sv - top5_v[1:k5v])
            total_room = float(np.sum(p_room) + np.sum(v_room))
            if total_room < 1e-9:
                break
            frac = min((5.0 * diff) / total_room, 0.90)
            p_deltas = frac * p_room
            v_deltas = frac * v_room
        else:
            # Lower peaks #2..#5 and pits #2..#5 proportionally to their height
            p_h = np.maximum(0.0, top5_p[1:k5p])
            v_h = np.maximum(0.0, top5_v[1:k5v])
            total_h = float(np.sum(p_h) + np.sum(v_h))
            if total_h < 1e-9:
                break
            frac = min((5.0 * abs(diff)) / total_h, 0.35)
            p_deltas = -frac * p_h
            v_deltas = -frac * v_h

        for k_i in range(1, k5p):
            dp = float(p_deltas[k_i - 1])
            idx = int(hills["peak_idx"][p_ord[k_i]])
            if idx == max_pos:
                continue
            pr, pc = divmod(idx, cols)
            r0, r1 = max(0, pr - 1), min(rows, pr + 2)
            c0, c1 = max(0, pc - 1), min(cols, pc + 2)
            b_sub = bump[r0 - (pr - 1):r1 - (pr - 1), c0 - (pc - 1):c1 - (pc - 1)]
            z_out[r0:r1, c0:c1] += dp * b_sub

        for k_i in range(1, k5v):
            dv = float(v_deltas[k_i - 1])
            idx = int(dales["peak_idx"][v_ord[k_i]])
            if idx == min_pos:
                continue
            pr, pc = divmod(idx, cols)
            r0, r1 = max(0, pr - 1), min(rows, pr + 2)
            c0, c1 = max(0, pc - 1), min(cols, pc + 2)
            b_sub = bump[r0 - (pr - 1):r1 - (pr - 1), c0 - (pc - 1):c1 - (pc - 1)]
            z_out[r0:r1, c0:c1] -= dv * b_sub

        z_out = np.clip(z_out, -target_sv, target_sp)
        z_out.ravel()[max_pos] = target_sp
        z_out.ravel()[min_pos] = -target_sv
        z_out -= np.mean(z_out)
    return z_out


class EarlyStopOptimization(Exception):
    pass


def generate_stage2_surface(z1, h_sorted, dx_um, stage1_params, stage2_params, sp_eval, px, py, time_budget_s=220.0):
    """Modify Stage 1 surface to match all Stage 1 and Stage 2 parameters."""
    rows, cols = z1.shape
    t0 = time.time()
    max_dim_um = max(rows, cols) * dx_um

    fz1 = np.fft.rfft2(z1)
    mag1 = np.abs(fz1)
    z1_unit_phase = np.where(mag1 > 1e-15, fz1 / (mag1 + 1e-30), 1.0 + 0.0j)
    z1_unit_phase[0, 0] = 0.0

    fy = 2.0 * np.pi * np.fft.fftfreq(rows, d=dx_um)
    fx = 2.0 * np.pi * np.fft.rfftfreq(cols, d=dx_um)
    FX, FY = np.meshgrid(fx, fy)
    rfft_mult = np.full((rows, fx.size), 2.0)
    rfft_mult[:, 0] = 1.0
    if cols % 2 == 0:
        rfft_mult[:, -1] = 1.0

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
    ssk_t = stage1_params.get("Ssk", 0.0)

    std_rad = np.radians(std_t)
    rmax_t = sal_t / max(str_t, 1e-4)

    l1_perp_0 = sal_t * 1.15
    l1_par_0 = rmax_t * 1.35
    l_feat = np.sqrt(max(sha_t, 1.0))
    l2_perp_0 = min(l_feat * 0.45, l1_perp_0 * 1.2)
    l2_par_0 = max(l_feat * 0.65, l2_perp_0)
    l3_0 = max(dx_um * 2.5, min(l2_perp_0 * 0.5, 25.0))

    a2_init = float(np.clip(-0.10 * ssk_t, -0.30, 0.30))

    x0 = np.array([
        np.log(max(l1_perp_0, dx_um * 0.3)),
        np.log(max(l1_par_0, dx_um * 0.3)),
        2.0,
        -1.2,
        np.log(max(l2_perp_0, dx_um * 0.3)),
        np.log(max(l2_par_0, dx_um * 0.3)),
        2.0,
        -2.2,
        np.log(max(l3_0, dx_um * 0.5)),
        2.5,
        2.0,
        2.0 + a2_init,
        2.0,
    ], dtype=np.float64)

    bounds_lo = np.array([
        np.log(dx_um * 0.15), np.log(dx_um * 0.15), 0.5,
        -6.5, np.log(dx_um * 0.15), np.log(dx_um * 0.15), 0.5,
        -8.0, np.log(dx_um * 0.20), 0.8,
        2.0 - 0.25, 2.0 - 0.90, 2.0 - 0.90
    ])
    bounds_hi = np.array([
        np.log(max_dim_um * 5.0), np.log(max_dim_um * 25.0), 8.0,
        4.0, np.log(max_dim_um * 2.0), np.log(max_dim_um * 5.0), 8.0,
        2.5, np.log(max_dim_um * 0.5), 7.5,
        2.0 + 0.25, 2.0 + 0.90, 2.0 + 0.90
    ])
    x0 = np.clip(x0, bounds_lo + 1e-4, bounds_hi - 1e-4)

    # Consistent IAAFT iteration count across optimization AND final surface!
    N_IAAFT = 6

    def make_surface_from_x(x):
        xc = np.clip(x, bounds_lo, bounds_hi)
        psd, f1, f2, f3, alpha2, alpha3 = build_3comp_psd_parts(FX, FY, std_rad, xc)
        total_energy = float(np.sum(psd * rfft_mult))
        amp = np.sqrt(psd * ((rows * cols) ** 2 * (sq_t ** 2) / (total_energy + 1e-30)))
        return synthesize_iaaft_modulated(
            z1_unit_phase, amp, f1, f2, f3, alpha2, alpha3, h_sorted, (rows, cols), px, py, n_iter=N_IAAFT
        )

    eval_count = [0]
    best = {"cost": float("inf"), "x": x0.copy(), "metrics": None}
    std_weight = 0.8 if str_t < 0.70 else (0.25 if str_t < 0.90 else 0.05)

    def make_eval_fn(phase_deadline, cost_stop, max_evals_phase):
        start_evals = eval_count[0]

        def eval_residuals(x):
            if (time.time() - t0) > phase_deadline or (eval_count[0] - start_evals) >= max_evals_phase:
                raise EarlyStopOptimization()
            eval_count[0] += 1
            z = make_surface_from_x(x)
            sp_m = sp_eval.evaluate(z, mode="biased")
            hy_m = compute_hybrid_params(z, dx_um)
            fe_m = compute_feature_params(z, dx_um)

            def log_err(val, tgt):
                return np.log(max(val, 1e-12) / max(tgt, 1e-12))

            d_std = ((sp_m["Std"] - std_t + 90.0) % 180.0) - 90.0
            res = np.array([
                1.6 * log_err(sp_m["Sal"], sal_t),
                1.6 * log_err(sp_m["Str"], str_t),
                std_weight * (d_std / 5.0),
                1.6 * log_err(hy_m["Sdq"], sdq_t),
                1.0 * log_err(hy_m["Sdr"], sdr_t),
                1.5 * log_err(fe_m["Spd"], spd_t),
                1.5 * log_err(fe_m["Spc"], spc_t),
                1.3 * log_err(fe_m["Sha"], sha_t),
                1.3 * log_err(fe_m["Sda"], sda_t),
                1.4 * log_err(fe_m["Shv"], shv_t),
                1.4 * log_err(fe_m["Sdv"], sdv_t),
            ], dtype=np.float64)

            cost = float(0.5 * np.sum(res * res))
            if cost < best["cost"]:
                best["cost"] = cost
                best["x"] = np.clip(x, bounds_lo, bounds_hi).copy()
                best["metrics"] = {**sp_m, **hy_m, **fe_m}
                if cost < cost_stop:
                    raise EarlyStopOptimization()
            return res

        return eval_residuals

    # Stage 2A: Coarse-to-medium TRF (diff_step=0.06)
    try:
        optimize.least_squares(
            make_eval_fn(phase_deadline=0.65 * time_budget_s, cost_stop=0.0004, max_evals_phase=160),
            x0,
            bounds=(bounds_lo, bounds_hi),
            method='trf',
            diff_step=0.06,
            max_nfev=120,
            ftol=1e-4,
            xtol=1e-3,
        )
    except EarlyStopOptimization:
        pass

    bm = best["metrics"]
    print(f"[Stage2] After TRF-1 ({eval_count[0]} evals, t={time.time()-t0:.1f}s): cost={best['cost']:.5f}")
    print(f"  TRF1: Sal={bm['Sal']:.2f}({sal_t:.2f}) Str={bm['Str']:.4f}({str_t:.4f}) "
          f"Std={bm['Std']:.1f}({std_t:.1f}) Sdq={bm['Sdq']:.5f}({sdq_t:.5f}) "
          f"Spd={bm['Spd']:.1f}({spd_t:.1f}) Spc={bm['Spc']:.2f}({spc_t:.2f}) "
          f"Sha={bm['Sha']:.0f}({sha_t:.0f}) Sda={bm['Sda']:.0f}({sda_t:.0f}) "
          f"Shv={bm['Shv']:.1f}({shv_t:.1f}) Sdv={bm['Sdv']:.1f}({sdv_t:.1f})")

    # Stage 2B: Fine TRF polish (diff_step=0.025) if cost > 0.00015 and time remains
    if best["cost"] > 0.00015 and (time.time() - t0) < time_budget_s - 15.0:
        try:
            optimize.least_squares(
                make_eval_fn(phase_deadline=time_budget_s, cost_stop=0.00012, max_evals_phase=90),
                best["x"].copy(),
                bounds=(bounds_lo, bounds_hi),
                method='trf',
                diff_step=0.025,
                max_nfev=80,
                ftol=1e-5,
                xtol=1e-3,
            )
        except EarlyStopOptimization:
            pass

    bx = best["x"]
    print(f"[Stage2] After TRF-2 ({eval_count[0]} evals, t={time.time()-t0:.1f}s): cost={best['cost']:.5f}")
    print(f"  Best ang_off={np.degrees(bx[10]-2.0):+.2f} deg, alpha2={bx[11]-2.0:+.3f}, alpha3={bx[12]-2.0:+.3f}")

    # Rebuild exact best surface (same N_IAAFT!)
    z2 = make_surface_from_x(bx)

    # Fine-tune S10z with ultra-tight caps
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
    sp_eval = SpatialEvaluator(rows, cols, dx_um)
    px, py = make_plane_basis(rows, cols)

    # --- Stage 1 ---
    t1 = time.time()
    z1, h_sorted = generate_stage1_surface(rows, cols, dx_um, stage1_params, rng, px, py)
    print(f"Stage 1 generated in {time.time() - t1:.2f}s")

    # --- Stage 2 ---
    t2 = time.time()
    z2 = generate_stage2_surface(z1, h_sorted, dx_um, stage1_params, stage2_params, sp_eval, px, py, time_budget_s=220.0)
    print(f"Stage 2 generated in {time.time() - t2:.2f}s")

    # Measure all parameters on Stage 2
    m2_s1 = compute_stage1_params(z2)
    m2_sp_b = sp_eval.evaluate(z2, mode="biased")
    m2_sp_p = sp_eval.evaluate(z2, mode="periodic")
    m2_hy = compute_hybrid_params(z2, dx_um, with_diag=True)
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

    # Plane-leveled check
    z2_pl = z2 - float(np.sum(z2 * px)) * px - float(np.sum(z2 * py)) * py
    tilt1_rms = float(np.sqrt((np.sum(z1 * px)**2 + np.sum(z1 * py)**2) / z1.size))
    tilt2_rms = float(np.sqrt((np.sum(z2 * px)**2 + np.sum(z2 * py)**2) / z2.size))
    m2_s1_pl = compute_stage1_params(z2_pl)

    print("\n--- Diagnostics ---")
    print(f"  ACF periodic: Sal={m2_sp_p['Sal']:.2f} Str={m2_sp_p['Str']:.4f} Rmax={m2_sp_p['Rmax_um']:.1f}")
    print(f"  ACF biased:   Sal={m2_sp_b['Sal']:.2f} Str={m2_sp_b['Str']:.4f} Rmax={m2_sp_b['Rmax_um']:.1f}")
    print(f"  Sdq fwd={m2_hy['Sdq']:.5f} cen={m2_hy['Sdq_cen']:.5f} 7pt={m2_hy['Sdq_7pt']:.5f} "
          f"| Sdr fwd={m2_hy['Sdr']:.5f}% tri={m2_hy['Sdr_tri']:.5f}%")
    d = m2_fe["_diag"]
    print(f"  Hills/Dales interior-only: Sha_int={d['Sha_int']:.0f} Sda_int={d['Sda_int']:.0f} "
          f"Shv_int={d['Shv_int']:.2f} Sdv_int={d['Sdv_int']:.2f} "
          f"(n_peaks={d['n_peaks']}, n_pits={d['n_pits']})")
    print(f"  Plane tilt RMS: stage1={100*tilt1_rms/stage1_params['Sq']:.3f}% Sq, "
          f"stage2={100*tilt2_rms/stage1_params['Sq']:.3f}% Sq")
    print(f"  Plane-leveled Sq={m2_s1_pl['Sq']:.5g} (vs {m2_s1['Sq']:.5g}), "
          f"Sp={m2_s1_pl['Sp']:.5g}, Sv={m2_s1_pl['Sv']:.5g}")

    corr = float(np.corrcoef(z1.ravel(), z2.ravel())[0, 1])
    print(f"  Pearson corr(stage1, stage2) = {corr:.4f}")

    ts = time.time()
    save_csv(os.path.join(output_dir, "stage1.csv"), z1)
    save_csv(os.path.join(output_dir, "stage2.csv"), z2)
    print(f"Saved CSVs in {time.time() - ts:.2f}s. Total runtime: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
```

