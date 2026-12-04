```python
import sys
import os
import json
import time
import math
import numpy as np
from scipy import fft as sp_fft
from scipy import optimize, interpolate, ndimage
from scipy.stats import norm

N_WORKERS = min(4, os.cpu_count() or 1)


# =============================================================================
# ISO 25178-2 Parameter Measurement
# =============================================================================

def compute_stage1_params(z):
    """Compute all 16 ISO 25178-2 height & functional/volume parameters."""
    flat = np.asarray(z, dtype=np.float64).ravel()
    n = flat.size
    mean = float(flat.mean())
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

    z_desc = np.sort(zf)[::-1]
    Sp = float(z_desc[0])
    Sv = float(-z_desc[-1])
    Sz = Sp + Sv

    idx10 = int(round(0.10 * (n - 1)))
    idx80 = int(round(0.80 * (n - 1)))
    c10 = float(z_desc[idx10])
    c80 = float(z_desc[idx80])

    dp = 1.0 / (n - 1)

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
    M = 2001
    p_m = np.linspace(0.0, 1.0, M)
    idx_m = np.round(p_m * (n - 1)).astype(np.int64)
    c_m = z_desc[idx_m]

    win = int(round(0.40 * (M - 1)))
    diffs = c_m[:M - win] - c_m[win:]
    i_best = int(np.argmin(diffs))

    pw = p_m[i_best:i_best + win + 1]
    cw = c_m[i_best:i_best + win + 1]
    pw_mean = pw.mean()
    cw_mean = cw.mean()
    slope = float(np.sum((pw - pw_mean) * (cw - cw_mean)) / np.sum((pw - pw_mean) ** 2))
    y0 = float(cw_mean - slope * pw_mean)
    y1 = float(y0 + slope)
    Sk = y0 - y1

    k1 = int(np.searchsorted(-z_desc, -y0, side='right'))
    k1 = max(1, min(n - 1, k1))
    p1 = k1 / (n - 1)
    Smr1 = 100.0 * p1

    k2 = int(np.searchsorted(-z_desc, -y1, side='left'))
    k2 = max(1, min(n - 1, k2))
    p2 = k2 / (n - 1)
    Smr2 = 100.0 * p2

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


def compute_stage1_exact_quad(c_q, p_q, dp_q, c_u, p_u, idx10_q, idx80_q):
    """High-accuracy evaluation of all 16 stage1 params on non-uniform tail-refined grid."""
    def trapz_nu(f):
        return float(0.5 * np.sum((f[:-1] + f[1:]) * dp_q))

    mean = trapz_nu(c_q)
    cq = c_q - mean
    cu = c_u - mean

    Sa = trapz_nu(np.abs(cq))
    m2 = trapz_nu(cq * cq)
    Sq = math.sqrt(m2) if m2 > 0 else 0.0
    if Sq > 0:
        Ssk = trapz_nu(cq ** 3) / (Sq ** 3)
        Sku = trapz_nu(cq ** 4) / (Sq ** 4)
    else:
        Ssk, Sku = 0.0, 0.0

    Sp = float(cq[0])
    Sv = float(-cq[-1])
    Sz = Sp + Sv

    c10 = float(cq[idx10_q])
    c80 = float(cq[idx80_q])

    def trapz_slice(f, i0, i1):
        return float(0.5 * np.sum((f[i0:i1] + f[i0 + 1:i1 + 1]) * dp_q[i0:i1]))

    Vm10 = trapz_slice(cq - c10, 0, idx10_q)
    Vm80 = trapz_slice(cq - c80, 0, idx80_q)
    Vv10 = trapz_slice(c10 - cq, idx10_q, cq.size - 1)
    Vv80 = trapz_slice(c80 - cq, idx80_q, cq.size - 1)

    Vmp = Vm10
    Vmc = Vm80 - Vm10
    Vvc = Vv10 - Vv80
    Vvv = Vv80

    nu = cu.size
    dpu = 1.0 / (nu - 1)
    win = int(round(0.40 * (nu - 1)))
    diffs = cu[:nu - win] - cu[win:]
    i_best = int(np.argmin(diffs))
    pw = p_u[i_best:i_best + win + 1]
    cw = cu[i_best:i_best + win + 1]
    pw_m = pw.mean()
    cw_m = cw.mean()
    slope = float(np.sum((pw - pw_m) * (cw - cw_m)) / np.sum((pw - pw_m) ** 2))
    y0 = float(cw_m - slope * pw_m)
    y1 = float(y0 + slope)
    Sk = y0 - y1

    k1 = int(np.searchsorted(-cu, -y0, side='right'))
    k1 = max(1, min(nu - 1, k1))
    d1 = cu[k1 - 1] - cu[k1]
    p1 = ((k1 - 1) + np.clip((cu[k1 - 1] - y0) / d1, 0.0, 1.0)) * dpu if d1 > 1e-15 else k1 * dpu
    Smr1 = 100.0 * p1

    k2 = int(np.searchsorted(-cu, -y1, side='left'))
    k2 = max(1, min(nu - 1, k2))
    d2 = cu[k2 - 1] - cu[k2]
    p2 = ((k2 - 1) + np.clip((cu[k2 - 1] - y1) / d2, 0.0, 1.0)) * dpu if d2 > 1e-15 else k2 * dpu
    Smr2 = 100.0 * p2

    A1 = trapz_nu(np.maximum(0.0, cq - y0))
    A2 = trapz_nu(np.maximum(0.0, y1 - cq))
    Spk = float(2.0 * A1 / p1) if p1 > 1e-9 else 0.0
    Svk = float(2.0 * A2 / (1.0 - p2)) if (1.0 - p2) > 1e-9 else 0.0

    return {
        "mean": mean,
        "Sa": Sa, "Sq": Sq, "Ssk": Ssk, "Sku": Sku,
        "Sp": Sp, "Sv": Sv, "Sz": Sz,
        "Sk": Sk, "Spk": Spk, "Svk": Svk, "Smr1": Smr1, "Smr2": Smr2,
        "Vmp": Vmp, "Vmc": Vmc, "Vvc": Vvc, "Vvv": Vvv,
    }


class SpatialHybridEvaluator:
    """Precomputed grids & buffers for fast repeated Sal/Str/Std/Sdq/Sdr evaluation."""

    def __init__(self, M, N, dx_um, fast_mode=False, rmax_hint_um=None):
        self.M = M
        self.N = N
        self.dx_um = dx_um
        self.fast_mode = fast_mode
        self.P = sp_fft.next_fast_len(2 * M - 1)
        self.Q = sp_fft.next_fast_len(2 * N - 1)

        self.max_r = M - 1
        self.max_c = N - 1
        self.r_idx = np.concatenate([np.arange(self.P - self.max_r, self.P), np.arange(0, self.max_r + 1)])
        self.c_idx = np.concatenate([np.arange(self.Q - self.max_c, self.Q), np.arange(0, self.max_c + 1)])

        self.n_angles = 180 if fast_mode else 360
        self.angles = np.linspace(0.0, np.pi, self.n_angles, endpoint=False)
        cos_a = np.cos(self.angles)
        sin_a = np.sin(self.angles)
        lim_c = self.max_c / np.maximum(np.abs(cos_a), 1e-9)
        lim_r = self.max_r / np.maximum(np.abs(sin_a), 1e-9)
        self.angle_max_r = np.minimum(lim_c, lim_r)
        max_rad = float(np.max(self.angle_max_r))
        if fast_mode and rmax_hint_um is not None:
            max_rad = min(max_rad, max(80.0, 2.2 * rmax_hint_um / dx_um + 40.0))
        self.step = 0.5
        self.radii = np.arange(0.0, max_rad, self.step, dtype=np.float64)
        self.rr = self.max_r + np.outer(sin_a, self.radii)
        self.cc = self.max_c + np.outer(cos_a, self.radii)
        self.in_bounds = (
            (self.rr >= 0.0) & (self.rr <= 2 * self.max_r - 1e-6) &
            (self.cc >= 0.0) & (self.cc <= 2 * self.max_c - 1e-6)
        )
        rr_c = np.clip(self.rr, 0.0, 2 * self.max_r - 1e-6)
        cc_c = np.clip(self.cc, 0.0, 2 * self.max_c - 1e-6)
        self.r0 = np.floor(rr_c).astype(np.int32)
        self.c0 = np.floor(cc_c).astype(np.int32)
        self.r1 = np.minimum(self.r0 + 1, 2 * self.max_r)
        self.c1 = np.minimum(self.c0 + 1, 2 * self.max_c)
        self.fr = (rr_c - self.r0).astype(np.float32 if fast_mode else np.float64)
        self.fc = (cc_c - self.c0).astype(np.float32 if fast_mode else np.float64)

        yy = (np.arange(M) - (M - 1) / 2.0) / (M / 2.0)
        xx = (np.arange(N) - (N - 1) / 2.0) / (N / 2.0)
        R2 = yy[:, None] ** 2 + xx[None, :] ** 2
        win = np.where(R2 < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.sqrt(np.minimum(R2, 1.0)))), 0.0)
        self.aps_win = win.astype(np.float32 if fast_mode else np.float64)

        ky = sp_fft.fftfreq(M)
        kx = sp_fft.rfftfreq(N)
        KY, KX = np.meshgrid(ky, kx, indexing='ij')
        KR = np.hypot(KX, KY)
        self.aps_mask = (KR > 1.5 / min(M, N)) & (KR < 0.45)
        theta_psd = (np.degrees(np.arctan2(KY[self.aps_mask], KX[self.aps_mask])) + 90.0) % 180.0
        self.aps_mult = np.where(KX[self.aps_mask] > 0, 2.0, 1.0).astype(np.float64)
        self.aps_bins = np.clip(np.floor(theta_psd).astype(np.int32), 0, 179)

        k_sm = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2)
        self.k_sm = k_sm / k_sm.sum()

    def evaluate(self, z, mode="biased"):
        zm = z - np.mean(z)

        gx = (zm[:-1, 1:] - zm[:-1, :-1]) / self.dx_um
        gy = (zm[1:, :-1] - zm[:-1, :-1]) / self.dx_um
        g2 = gx * gx + gy * gy
        Sdq = float(np.sqrt(np.mean(g2)))
        Sdr = float(100.0 * np.mean(np.sqrt(1.0 + g2) - 1.0))

        dtype = np.float32 if self.fast_mode else np.float64
        zm_t = zm.astype(dtype, copy=False)
        if mode == "circular":
            F = sp_fft.rfft2(zm_t, workers=N_WORKERS)
            acf = sp_fft.irfft2(F.real ** 2 + F.imag ** 2, s=(self.M, self.N), workers=N_WORKERS)
            acf /= acf[0, 0]
            acf_shift = np.fft.fftshift(acf)
            cy, cx = self.M // 2, self.N // 2
            max_r_c = min(cy, cx)
            radii_c = np.arange(0.0, max_r_c, 0.5)
            rr_c = cy + np.outer(np.sin(self.angles), radii_c)
            cc_c = cx + np.outer(np.cos(self.angles), radii_c)
            r0 = np.clip(np.floor(rr_c).astype(np.int32), 0, self.M - 1)
            c0 = np.clip(np.floor(cc_c).astype(np.int32), 0, self.N - 1)
            r1 = np.minimum(r0 + 1, self.M - 1)
            c1 = np.minimum(c0 + 1, self.N - 1)
            fr = rr_c - r0
            fc = cc_c - c0
            vals = (
                (1 - fr) * (1 - fc) * acf_shift[r0, c0]
                + (1 - fr) * fc * acf_shift[r0, c1]
                + fr * (1 - fc) * acf_shift[r1, c0]
                + fr * fc * acf_shift[r1, c1]
            )
            below = vals < 0.2
            has_cross = np.any(below, axis=1)
            first_idx = np.argmax(below, axis=1)
            cross_r = np.full(self.n_angles, float(max_r_c))
            valid = has_cross & (first_idx > 0)
            vi = np.where(valid)[0]
            fi = first_idx[vi]
            v_prev = vals[vi, fi - 1]
            v_curr = vals[vi, fi]
            denom = v_prev - v_curr
            frac = np.where(denom > 1e-12, (v_prev - 0.2) / denom, 0.0)
            cross_r[vi] = radii_c[fi - 1] + np.clip(frac, 0.0, 1.0) * 0.5
        else:
            F = sp_fft.rfft2(zm_t, s=(self.P, self.Q), workers=N_WORKERS)
            acf_full = sp_fft.irfft2(F.real ** 2 + F.imag ** 2, s=(self.P, self.Q), workers=N_WORKERS)
            e0 = float(acf_full[0, 0])
            acf_shift = acf_full[np.ix_(self.r_idx, self.c_idx)] / e0
            if mode == "unbiased":
                dr = np.abs(np.arange(-self.max_r, self.max_r + 1))[:, None]
                dc = np.abs(np.arange(-self.max_c, self.max_c + 1))[None, :]
                overlap = ((self.M - dr) * (self.N - dc)) / float(self.M * self.N)
                acf_shift = acf_shift / np.maximum(overlap, 1e-9)

            vals = (
                (1 - self.fr) * (1 - self.fc) * acf_shift[self.r0, self.c0]
                + (1 - self.fr) * self.fc * acf_shift[self.r0, self.c1]
                + self.fr * (1 - self.fc) * acf_shift[self.r1, self.c0]
                + self.fr * self.fc * acf_shift[self.r1, self.c1]
            )
            below = (vals < 0.2) | (~self.in_bounds)
            has_cross = np.any(below, axis=1)
            first_idx = np.argmax(below, axis=1)
            cross_r = np.minimum(self.angle_max_r, float(self.radii[-1]))
            valid = has_cross & (first_idx > 0)
            vi = np.where(valid)[0]
            fi = first_idx[vi]
            in_b = self.in_bounds[vi, fi]
            v_prev = vals[vi, fi - 1]
            v_curr = vals[vi, fi]
            denom = v_prev - v_curr
            frac = np.where(in_b & (denom > 1e-12), (v_prev - 0.2) / denom, 0.0)
            cross_r[vi] = self.radii[fi - 1] + np.clip(frac, 0.0, 1.0) * self.step

        r_min = float(np.min(cross_r))
        r_max = float(np.max(cross_r))
        Sal = r_min * self.dx_um
        Str = r_min / r_max if r_max > 0 else 1.0

        zw = zm_t * self.aps_win
        F_aps = sp_fft.rfft2(zw, workers=N_WORKERS)
        psd = (F_aps.real ** 2 + F_aps.imag ** 2)[self.aps_mask] * self.aps_mult
        hist = np.bincount(self.aps_bins, weights=psd, minlength=180)
        hist_ext = np.concatenate([hist[-3:], hist, hist[:3]])
        hist_sm = np.convolve(hist_ext, self.k_sm, mode='valid')
        best_bin = int(np.argmax(hist_sm))
        hm = hist_sm[(best_bin - 1) % 180]
        h0 = hist_sm[best_bin]
        hp = hist_sm[(best_bin + 1) % 180]
        denom_p = (hm - 2.0 * h0 + hp)
        delta = 0.5 * (hm - hp) / denom_p if abs(denom_p) > 1e-15 else 0.0
        Std = float((best_bin + 0.5 + np.clip(delta, -0.5, 0.5)) % 180.0)

        return {"Sal": Sal, "Str": Str, "Std": Std, "Sdq": Sdq, "Sdr": Sdr}


def watershed_wolf_pruning(z_in, threshold, dx_um):
    """Fast exact steepest-descent watershed + Wolf pruning (topological persistence)."""
    M, N = z_in.shape
    n_pix = M * N
    z = np.asarray(z_in, dtype=np.float64)

    zp = np.pad(z, 1, mode='constant', constant_values=np.inf)
    idx_grid = np.arange(n_pix, dtype=np.int32).reshape(M, N)
    ip = np.pad(idx_grid, 1, mode='constant', constant_values=-1)

    best_z = z.copy()
    best_idx = idx_grid.copy()

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nz = zp[1 + dr:M + 1 + dr, 1 + dc:N + 1 + dc]
            ni = ip[1 + dr:M + 1 + dr, 1 + dc:N + 1 + dc]
            better = (nz < best_z) | ((nz == best_z) & (ni < best_idx))
            best_z = np.where(better, nz, best_z)
            best_idx = np.where(better, ni, best_idx)

    parent = best_idx.ravel()
    for _ in range(16):
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt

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

    b1_list, b2_list, h_list = [], [], []
    m_h = raw_labels_2d[:, :-1] != raw_labels_2d[:, 1:]
    if np.any(m_h):
        b1_list.append(raw_labels_2d[:, :-1][m_h])
        b2_list.append(raw_labels_2d[:, 1:][m_h])
        h_list.append(np.maximum(z[:, :-1][m_h], z[:, 1:][m_h]))
    m_v = raw_labels_2d[:-1, :] != raw_labels_2d[1:, :]
    if np.any(m_v):
        b1_list.append(raw_labels_2d[:-1, :][m_v])
        b2_list.append(raw_labels_2d[1:, :][m_v])
        h_list.append(np.maximum(z[:-1, :][m_v], z[1:, :][m_v]))
    m_d1 = raw_labels_2d[:-1, :-1] != raw_labels_2d[1:, 1:]
    if np.any(m_d1):
        b1_list.append(raw_labels_2d[:-1, :-1][m_d1])
        b2_list.append(raw_labels_2d[1:, 1:][m_d1])
        h_list.append(np.maximum(z[:-1, :-1][m_d1], z[1:, 1:][m_d1]))
    m_d2 = raw_labels_2d[:-1, 1:] != raw_labels_2d[1:, :-1]
    if np.any(m_d2):
        b1_list.append(raw_labels_2d[:-1, 1:][m_d2])
        b2_list.append(raw_labels_2d[1:, :-1][m_d2])
        h_list.append(np.maximum(z[:-1, 1:][m_d2], z[1:, :-1][m_d2]))

    b1 = np.concatenate(b1_list)
    b2 = np.concatenate(b2_list)
    he = np.concatenate(h_list)

    lo = np.minimum(b1, b2).astype(np.int64)
    hi = np.maximum(b1, b2).astype(np.int64)
    keys = lo * K + hi
    order_h = np.argsort(he, kind='mergesort')
    keys_s = keys[order_h]
    _, first_u = np.unique(keys_s, return_index=True)
    sel = order_h[np.sort(first_u)]
    eb1 = b1[sel].tolist()
    eb2 = b2[sel].tolist()
    ehe = he[sel].tolist()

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
            if h_val < saddle_h[r_deep]:
                saddle_h[r_deep] = h_val
            if h_val < saddle_h[r_shal]:
                saddle_h[r_shal] = h_val

    basin_root = np.array([find(i) for i in range(K)], dtype=np.int32)
    surv_roots, remap = np.unique(basin_root, return_inverse=True)
    n_surv = surv_roots.size
    final_labels = remap[raw_labels]

    px_area = dx_um * dx_um
    counts = np.bincount(final_labels, minlength=n_surv)
    areas = counts * px_area

    z_s_arr = np.array([saddle_h[r] for r in surv_roots], dtype=np.float64)
    if n_surv == 1 or np.any(~np.isfinite(z_s_arr)):
        z_max = float(z_flat.max())
        z_s_arr = np.where(np.isfinite(z_s_arr), z_s_arr, z_max)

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

    n_dales, dale_areas, dale_vols, pit_idx, pit_z = watershed_wolf_pruning(zm, thresh, dx_um)
    Sda = float(np.mean(dale_areas))
    Sdv = float(np.mean(dale_vols))

    n_hills, hill_areas, hill_vols, peak_idx, neg_peak_z = watershed_wolf_pruning(-zm, thresh, dx_um)
    peak_z = -neg_peak_z
    Sha = float(np.mean(hill_areas))
    Shv = float(np.mean(hill_vols))

    total_area_mm2 = (M * N * dx_um * dx_um) * 1e-6
    Spd = float(n_hills / total_area_mm2)

    pr = peak_idx // N
    pc = peak_idx % N
    zpad = np.pad(zm, 1, mode='reflect')
    rr = pr + 1
    cc = pc + 1
    z0 = zpad[rr, cc]
    zxx = (zpad[rr, cc + 1] - 2.0 * z0 + zpad[rr, cc - 1]) / (dx_um * dx_um)
    zyy = (zpad[rr + 1, cc] - 2.0 * z0 + zpad[rr - 1, cc]) / (dx_um * dx_um)
    curv_um = -0.5 * (zxx + zyy)
    Spc = float(np.mean(curv_um) * 1000.0)

    k_p = min(5, peak_z.size)
    k_v = min(5, pit_z.size)
    top5_p = np.sort(peak_z)[-k_p:]
    bot5_v = np.sort(-pit_z)[-k_v:]
    S10z = float(np.mean(top5_p) + np.mean(bot5_v))

    return {
        "Spd": Spd, "Spc": Spc, "S10z": S10z,
        "Sda": Sda, "Sha": Sha, "Sdv": Sdv, "Shv": Shv,
    }


# =============================================================================
# Stage 1: Exact Scale-Invariant 1D Height Distribution Synthesis
# =============================================================================

def solve_height_distribution(target_s1, n_total):
    """
    Construct a smooth monotonic height distribution z_sorted (descending, length n_total)
    matching all 16 stage1_params to < 0.05% accuracy, completely scale-invariant.
    """
    Sp_raw = target_s1["Sp"]
    Sv_raw = target_s1["Sv"]
    Sz_raw = target_s1.get("Sz", Sp_raw + Sv_raw)
    S_scale = max(Sz_raw, Sp_raw + Sv_raw, 1e-12)

    linear_keys = {"Sa", "Sq", "Sp", "Sv", "Sz", "Sk", "Spk", "Svk", "Vmp", "Vmc", "Vvc", "Vvv"}
    tgt = {}
    for k, v in target_s1.items():
        tgt[k] = v / S_scale if k in linear_keys else v

    scale_z = tgt["Sz"] / (tgt["Sp"] + tgt["Sv"]) if (tgt["Sp"] + tgt["Sv"]) > 0 else 1.0
    Sp_n = tgt["Sp"] * scale_z
    Sv_n = tgt["Sv"] * scale_z
    Sz_n = Sp_n + Sv_n
    Sq_n = tgt["Sq"]

    base_knots = [
        0.0, 2e-6, 1e-5, 4e-5, 1.5e-4, 5e-4, 1.5e-3, 4e-3, 9e-3, 0.018, 0.032, 0.052, 0.075, 0.10,
        0.135, 0.175, 0.22, 0.27, 0.33, 0.39, 0.45, 0.51, 0.57, 0.63, 0.69, 0.745, 0.80,
        0.835, 0.87, 0.90, 0.928, 0.952, 0.970, 0.983, 0.991, 0.996, 0.9985, 0.9995, 0.99985, 0.99996, 0.99999, 0.999998, 1.0
    ]
    for extra in (tgt.get("Smr1", 10.0) / 100.0, tgt.get("Smr2", 85.0) / 100.0):
        if 0.002 < extra < 0.998:
            base_knots.append(extra)
    knots = np.array(sorted(base_knots))
    keep = [knots[0]]
    for x in knots[1:]:
        if x - keep[-1] > 1e-7:
            keep.append(x)
    knots = np.array(keep)
    knots[-1] = 1.0
    K = knots.size
    dk = np.diff(knots)

    p_q_list = []
    for i in range(K - 1):
        p_q_list.append(np.linspace(knots[i], knots[i + 1], 10, endpoint=False))
    p_q_list.append(np.array([1.0]))
    p_q = np.concatenate(p_q_list)
    dp_q = np.diff(p_q)
    idx10_q = int(np.argmin(np.abs(p_q - 0.10)))
    idx80_q = int(np.argmin(np.abs(p_q - 0.80)))

    p_u = np.linspace(0.0, 1.0, 2001)

    c10_est = tgt.get("Vvc", 0.1) + tgt.get("Vvv", 0.02) - tgt.get("Vmp", 0.01)
    c80_est = tgt.get("Vvv", 0.02) - tgt.get("Vmp", 0.01) - tgt.get("Vmc", 0.1)
    z_norm = norm.ppf(np.clip(1.0 - knots, 1e-6, 1.0 - 1e-6))
    c_init = np.where(
        z_norm >= 0,
        Sp_n * (z_norm / z_norm[0]),
        -Sv_n * (z_norm / z_norm[-1]),
    )
    c_lin = c10_est + (c80_est - c10_est) * (knots - 0.10) / 0.70
    w_core = np.exp(-((knots - 0.45) / 0.35) ** 4)
    c_init = (1.0 - 0.6 * w_core) * c_init + 0.6 * w_core * c_lin
    c_init[0] = Sp_n
    c_init[-1] = -Sv_n
    deltas_init = np.maximum(-np.diff(c_init), 1e-7 * Sz_n * dk)
    u0 = np.log(deltas_init / np.sum(deltas_init))

    param_keys = [
        "Sa", "Sq", "Ssk", "Sku", "Sp", "Sv", "Sz",
        "Sk", "Spk", "Svk", "Smr1", "Smr2",
        "Vmp", "Vmc", "Vvc", "Vvv"
    ]
    active_keys = [k for k in param_keys if k in tgt]

    def eval_curve(u, use_pchip=False):
        u_shift = u - np.max(u)
        w = np.exp(u_shift)
        deltas = Sz_n * (w / np.sum(w))
        c_k = np.empty(K)
        c_k[0] = Sp_n
        c_k[1:] = Sp_n - np.cumsum(deltas)
        c_k[-1] = -Sv_n
        if use_pchip:
            pc = interpolate.PchipInterpolator(knots, c_k)
            c_q = pc(p_q)
            c_u = pc(p_u)
        else:
            c_q = np.interp(p_q, knots, c_k)
            c_u = np.interp(p_u, knots, c_k)
        return c_k, c_q, c_u, deltas

    def make_residuals(use_pchip=False, reg_wt=0.001):
        def residuals(u):
            _, c_q, c_u, deltas = eval_curve(u, use_pchip=use_pchip)
            meas = compute_stage1_exact_quad(c_q, p_q, dp_q, c_u, p_u, idx10_q, idx80_q)
            res = [10.0 * meas["mean"] / max(Sq_n, 1e-9)]
            for k in active_keys:
                tv = tgt[k]
                mv = meas[k]
                if k == "Ssk":
                    denom = max(abs(tv), 0.5)
                    wt = 3.0
                elif k == "Sku":
                    denom = max(abs(tv), 1.0)
                    wt = 3.0
                elif k in ("Sp", "Sv", "Sz", "Sa", "Sq"):
                    denom = max(abs(tv), 1e-6)
                    wt = 4.0
                else:
                    denom = max(abs(tv), 1e-6)
                    wt = 3.0
                res.append(wt * (mv - tv) / denom)
            log_slope = np.log(np.maximum(deltas / dk, 1e-12))
            d2 = np.diff(log_slope, n=2)
            res.extend((reg_wt * d2).tolist())
            return np.array(res, dtype=np.float64)
        return residuals

    opt1 = optimize.least_squares(
        make_residuals(use_pchip=False, reg_wt=0.0015), u0, method='trf',
        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=600
    )
    opt2 = optimize.least_squares(
        make_residuals(use_pchip=True, reg_wt=0.0005), opt1.x, method='trf',
        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=300
    )
    c_k, _, _, _ = eval_curve(opt2.x, use_pchip=True)

    pchip = interpolate.PchipInterpolator(knots, c_k)
    p_full = np.linspace(0.0, 1.0, n_total)
    z_sorted = pchip(p_full) * S_scale
    Sp_use = Sp_n * S_scale
    Sv_use = Sv_n * S_scale

    mean_err = float(np.mean(z_sorted))
    w_int = np.sin(np.pi * p_full) ** 2
    z_sorted -= mean_err * (w_int / np.mean(w_int))
    z_sorted = np.sort(z_sorted)[::-1]
    z_sorted[0] = Sp_use
    z_sorted[-1] = -Sv_use
    rem = float(np.sum(z_sorted))
    z_sorted[1:-1] -= rem / (n_total - 2)
    z_sorted = np.sort(z_sorted)[::-1]

    return z_sorted


def rank_map_to_distribution(field, z_sorted_desc):
    """Map 2D field to exact 1D height distribution z_sorted_desc (highest->z_sorted[0])."""
    flat = field.ravel()
    order = np.argsort(flat)
    out = np.empty_like(z_sorted_desc)
    out[order] = z_sorted_desc[::-1]
    return out.reshape(field.shape)


def remove_plane(z):
    """Subtract least-squares plane from 2D array."""
    M, N = z.shape
    y = np.linspace(-1.0, 1.0, M, dtype=z.dtype)[:, None]
    x = np.linspace(-1.0, 1.0, N, dtype=z.dtype)[None, :]
    m = np.mean(z)
    zm = z - m
    ax = np.sum(zm * x) / (np.sum(x * x) * M)
    ay = np.sum(zm * y) / (np.sum(y * y) * N)
    return zm - ax * x - ay * y


# =============================================================================
# Stage 1 & Stage 2 Spatial Field Synthesis
# =============================================================================

def make_freq_grid(P, Q, dx_um, dtype=np.float64):
    ky = sp_fft.fftfreq(P, d=dx_um).astype(dtype)
    kx = sp_fft.rfftfreq(Q, d=dx_um).astype(dtype)
    return ky[:, None], kx[None, :]


def generate_stage1_field(W_fft, P, Q, M, N, dx_um, z_sorted_desc):
    """Generate Stage 1 height map using ONLY stage1_params and grid geometry."""
    KY, KX = make_freq_grid(P, Q, dx_um, dtype=np.float64)
    K2 = KX * KX + KY * KY
    L0 = 0.04 * min(M, N) * dx_um
    k0 = 1.0 / (2.0 * np.pi * L0)
    k_cut = 0.25 / dx_um
    amp = ((k0 * k0 + K2) ** (-0.65)) * np.exp(-0.5 * (K2 / (k_cut * k_cut)))
    amp[0, 0] = 0.0
    g_full = sp_fft.irfft2(W_fft * amp, s=(P, Q), workers=N_WORKERS)
    r0 = (P - M) // 2
    c0 = (Q - N) // 2
    g = remove_plane(g_full[r0:r0 + M, c0:c0 + N])
    return rank_map_to_distribution(g, z_sorted_desc)


def build_stage2_field(params_vec, W_fft, KY, KX, K2, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=3.0, use_f32=False):
    """
    Synthesize candidate Stage 2 surface from spectral & nonlinear modulation parameters
    using the SAME underlying white noise W_fft as Stage 1!
    """
    (
        log_k1_par, log_k1_perp, p_par, p_perp,
        log_k2_par, log_k2_perp, log_w2, alpha2,
        log_k3, log_w3, alpha3,
        eta2, eta3, beta_nl, dtheta
    ) = params_vec

    dtype = np.float32 if use_f32 else np.float64
    theta = std_rad + dtheta
    ct = dtype(math.cos(theta))
    st = dtype(math.sin(theta))
    K_par = KX * ct + KY * st
    K_perp = -KX * st + KY * ct

    k1_par = dtype(math.exp(log_k1_par))
    k1_perp = dtype(math.exp(log_k1_perp))
    pp = dtype(np.clip(p_par, 1.0, 8.0))
    pr = dtype(np.clip(p_perp, 1.0, 8.0))
    arg1 = (np.abs(K_par) / k1_par) ** pp + (np.abs(K_perp) / k1_perp) ** pr
    A1 = np.exp(dtype(-0.5) * np.minimum(arg1, dtype(70.0)))
    A1[0, 0] = 0.0

    r0 = (P - M) // 2
    c0 = (Q - N) // 2

    def field_from_amp(A):
        f_full = sp_fft.irfft2(W_fft * A, s=(P, Q), workers=N_WORKERS)
        f = f_full[r0:r0 + M, c0:c0 + N]
        f = f - np.mean(f)
        s = float(np.std(f))
        return f / dtype(s) if s > 1e-12 else f

    g1 = field_from_amp(A1)
    w2 = math.exp(log_w2)
    w3 = math.exp(log_w3)

    g12 = g1
    if w2 > 1e-5:
        k2_par = dtype(math.exp(log_k2_par))
        k2_perp = dtype(math.exp(log_k2_perp))
        arg2 = (K_par / k2_par) ** 2 + (K_perp / k2_perp) ** 2
        a2 = float(np.clip(alpha2, 0.0, 2.5))
        if a2 > 0.01:
            A2 = (K2 ** dtype(0.5 * a2)) * np.exp(dtype(-0.5) * np.minimum(arg2, dtype(70.0)))
        else:
            A2 = np.exp(dtype(-0.5) * np.minimum(arg2, dtype(70.0)))
        A2[0, 0] = 0.0
        g2 = field_from_amp(A2)
        if abs(eta2) > 1e-4:
            m2 = np.exp(dtype(np.clip(eta2, -1.2, 1.2)) * np.clip(g1, dtype(-2.2), dtype(2.2)))
            m2 = m2 / dtype(math.sqrt(float(np.mean(m2 * m2))) + 1e-12)
            g12 = g12 + dtype(math.sqrt(w2)) * m2 * g2
        else:
            g12 = g12 + dtype(math.sqrt(w2)) * g2

    # Normalize g12 for consistent nonlinear dome/needle & peak-curvature modulation
    g12_n = g12 - np.mean(g12)
    s12 = float(np.std(g12_n))
    if s12 > 1e-12:
        g12_n = g12_n / dtype(s12)

    g = g12_n

    # Spatial quadratic dome/needle fullness term: LP(g12^2 - 1)
    if abs(beta_nl) > 1e-4:
        q_raw = ndimage.gaussian_filter(g12_n * g12_n - dtype(1.0), sigma=sigma_nl)
        q_raw = q_raw - np.mean(q_raw)
        sq = float(np.std(q_raw))
        if sq > 1e-12:
            g = g + dtype(np.clip(beta_nl, -0.6, 0.6)) * (q_raw / dtype(sq))

    # High-frequency curvature/gradient component with peak-localized modulation
    if w3 > 1e-5:
        k3 = dtype(math.exp(log_k3))
        a3 = float(np.clip(alpha3, 0.0, 3.0))
        arg3 = K2 / (k3 * k3)
        if a3 > 0.01:
            A3 = (K2 ** dtype(0.5 * a3)) * np.exp(dtype(-0.5) * np.minimum(arg3, dtype(70.0)))
        else:
            A3 = np.exp(dtype(-0.5) * np.minimum(arg3, dtype(70.0)))
        A3[0, 0] = 0.0
        g3 = field_from_amp(A3)
        if abs(eta3) > 1e-4:
            m3 = np.exp(dtype(np.clip(eta3, -1.2, 1.5)) * np.clip(g12_n, dtype(-2.5), dtype(2.5)))
            m3 = m3 / dtype(math.sqrt(float(np.mean(m3 * m3))) + 1e-12)
            g = g + dtype(math.sqrt(w3)) * m3 * g3
        else:
            g = g + dtype(math.sqrt(w3)) * g3

    g = remove_plane(g)
    return rank_map_to_distribution(g, z_sorted_desc)


def polish_s10z(z, dx_um, target_s10z):
    """
    Gently adjust peaks 2..5 and pits 2..5 (leaving peak 1 = Sp and pit 1 = -Sv untouched)
    so S10z matches target_s10z closely with <0.05% impact on stage1_params.
    """
    M, N = z.shape
    z_out = z.copy()
    Sz = float(z_out.max() - z_out.min())
    thresh = 0.05 * Sz
    eps_z = 1e-6 * Sz

    rad = 3
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    bump = np.exp(-0.5 * (xx * xx + yy * yy) / (1.2 * 1.2))

    for _ in range(4):
        _, _, _, pit_idx, pit_z = watershed_wolf_pruning(z_out, thresh, dx_um)
        _, _, _, peak_idx, neg_peak_z = watershed_wolf_pruning(-z_out, thresh, dx_um)
        peak_z = -neg_peak_z

        if peak_z.size < 5 or pit_z.size < 5:
            break

        p_ord = np.argsort(peak_z)[::-1][:5]
        v_ord = np.argsort(-pit_z)[::-1][:5]
        cur_s10z = float(np.mean(peak_z[p_ord]) + np.mean(-pit_z[v_ord]))
        err = target_s10z - cur_s10z
        if abs(err) < 0.001 * target_s10z:
            break

        sp_max = float(peak_z[p_ord[0]])
        sv_max = float(-pit_z[v_ord[0]])
        delta_each = err * 5.0 / 8.0

        for k in range(1, 5):
            idx = int(peak_idx[p_ord[k]])
            r, c = idx // N, idx % N
            cur_h = z_out[r, c]
            new_h = min(sp_max - eps_z, max(0.0, cur_h + delta_each))
            dh = new_h - cur_h
            r0, r1 = max(0, r - rad), min(M, r + rad + 1)
            c0, c1 = max(0, c - rad), min(N, c + rad + 1)
            z_out[r0:r1, c0:c1] += dh * bump[r0 - (r - rad):r1 - (r - rad), c0 - (c - rad):c1 - (c - rad)]

        for k in range(1, 5):
            idx = int(pit_idx[v_ord[k]])
            r, c = idx // N, idx % N
            cur_d = -z_out[r, c]
            new_d = min(sv_max - eps_z, max(0.0, cur_d + delta_each))
            dd = new_d - cur_d
            r0, r1 = max(0, r - rad), min(M, r + rad + 1)
            c0, c1 = max(0, c - rad), min(N, c + rad + 1)
            z_out[r0:r1, c0:c1] -= dd * bump[r0 - (r - rad):r1 - (r - rad), c0 - (c - rad):c1 - (c - rad)]

        z_out -= np.mean(z_out)
    return z_out


def synthesize_stage2(W_fft, P, Q, M, N, dx_um, z_sorted_desc, target_s1, target_s2, time_budget=260.0):
    """Optimize Stage 2 spectral & modulation parameters using Trust-Region Least Squares."""
    t_start = time.time()

    W_fft32 = W_fft.astype(np.complex64)
    KY32, KX32 = make_freq_grid(P, Q, dx_um, dtype=np.float32)
    K2_32 = KX32 * KX32 + KY32 * KY32
    KY64, KX64 = make_freq_grid(P, Q, dx_um, dtype=np.float64)
    K2_64 = KX64 * KX64 + KY64 * KY64

    Sal_t = target_s2.get("Sal", 30.0)
    Str_t = max(min(target_s2.get("Str", 0.5), 1.0), 1e-4)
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
    Sz_t = target_s1.get("Sz", float(z_sorted_desc[0] - z_sorted_desc[-1]))

    std_rad = math.radians(Std_t)
    Rmax_t = Sal_t / Str_t
    L_feat = math.sqrt(max(Sha_t, dx_um * dx_um))
    sigma_nl = float(np.clip(0.18 * L_feat / dx_um, 1.5, 8.0))

    sh_eval_fast = SpatialHybridEvaluator(M, N, dx_um, fast_mode=True, rmax_hint_um=Rmax_t)

    k1_perp_0 = np.clip(0.285 / max(Sal_t, dx_um), 1e-5, 0.45 / dx_um)
    k1_par_0 = np.clip(0.285 / max(Rmax_t, dx_um), 1e-5, 0.45 / dx_um)
    k2_perp_0 = np.clip(0.45 / max(Sal_t, dx_um), 1e-4, 0.35 / dx_um)
    k2_par_0 = np.clip(0.45 / max(L_feat, dx_um), 1e-4, 0.35 / dx_um)
    k3_0 = np.clip(0.20 / dx_um, 1e-3, 0.32 / dx_um)

    x0 = np.array([
        math.log(k1_par_0), math.log(k1_perp_0), 3.0, 2.0,
        math.log(k2_par_0), math.log(k2_perp_0), math.log(0.15), 1.0,
        math.log(k3_0), math.log(0.03), 1.5,
        0.0, 0.2, 0.0, 0.0
    ], dtype=np.float64)

    kmin = math.log(1e-5)
    kmax = math.log(0.45 / dx_um)
    dtheta_lim = 1.5 if Str_t > 0.75 else 0.30
    lb = np.array([
        kmin, kmin, 1.0, 1.0,
        kmin, kmin, math.log(1e-5), 0.0,
        math.log(0.02 / dx_um), math.log(1e-5), 0.0,
        -1.2, -1.2, -0.55, -dtheta_lim
    ], dtype=np.float64)
    ub = np.array([
        kmax, kmax, 8.0, 8.0,
        kmax, kmax, math.log(4.0), 2.5,
        math.log(0.36 / dx_um), math.log(3.0), 3.0,
        1.2, 1.5, 0.55, dtheta_lim
    ], dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

    # Phase 1: Quick Spatial + Hybrid fit
    p1_idx = [0, 1, 8, 9, 14]
    p1_lb = lb[p1_idx]
    p1_ub = ub[p1_idx]

    def res_phase1(sub_x):
        vec = x0.copy()
        vec[p1_idx] = sub_x
        z_c = build_stage2_field(vec, W_fft32, KY32, KX32, K2_32, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=sigma_nl, use_f32=True)
        m = sh_eval_fast.evaluate(z_c, mode="biased")
        out = []
        if "Sal" in target_s2:
            out.append(2.0 * (math.log(max(m["Sal"], 1e-6)) - math.log(max(Sal_t, 1e-6))))
        if "Str" in target_s2:
            out.append(2.0 * (math.log(max(m["Str"], 1e-5)) - math.log(Str_t)))
        if "Std" in target_s2 and Str_t < 0.90:
            da = ((m["Std"] - Std_t + 90.0) % 180.0) - 90.0
            w_std = min(1.0, (0.95 - Str_t) / 0.20)
            out.append(w_std * da / 10.0)
        if "Sdq" in target_s2:
            out.append(2.0 * (math.log(max(m["Sdq"], 1e-9)) - math.log(max(Sdq_t, 1e-9))))
        if "Sdr" in target_s2:
            out.append(1.0 * (math.log(max(m["Sdr"], 1e-9)) - math.log(max(Sdr_t, 1e-9))))
        return np.array(out, dtype=np.float64)

    opt1 = optimize.least_squares(
        res_phase1, x0[p1_idx], bounds=(p1_lb, p1_ub),
        method='trf', diff_step=0.05, ftol=1e-4, xtol=1e-4, max_nfev=30
    )
    x_mid = x0.copy()
    x_mid[p1_idx] = opt1.x
    print(f"[Phase 1 done in {time.time() - t_start:.1f}s] nfev={opt1.nfev}, cost={opt1.cost:.6f}")

    # Micro-benchmark 1 full eval
    tb0 = time.time()
    z_tmp = build_stage2_field(x_mid, W_fft32, KY32, KX32, K2_32, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=sigma_nl, use_f32=True)
    tb1 = time.time()
    _ = sh_eval_fast.evaluate(z_tmp, mode="biased")
    tb2 = time.time()
    _ = compute_feature_params(z_tmp, dx_um, Sz=Sz_t)
    tb3 = time.time()
    print(f"[Timing] build={tb1-tb0:.2f}s, spatial/hybrid={tb2-tb1:.2f}s, features={tb3-tb2:.2f}s, total={tb3-tb0:.2f}s")

    best_cost = [float('inf')]
    best_x = [x_mid.copy()]
    eval_count = [0]

    def res_full(vec):
        eval_count[0] += 1
        z_c = build_stage2_field(vec, W_fft32, KY32, KX32, K2_32, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=sigma_nl, use_f32=True)
        m_sh = sh_eval_fast.evaluate(z_c, mode="biased")
        m_ft = compute_feature_params(z_c, dx_um, Sz=Sz_t)

        out = []
        if "Sal" in target_s2:
            out.append(2.5 * (math.log(max(m_sh["Sal"], 1e-6)) - math.log(max(Sal_t, 1e-6))))
        if "Str" in target_s2:
            out.append(2.5 * (math.log(max(m_sh["Str"], 1e-5)) - math.log(Str_t)))
        if "Std" in target_s2 and Str_t < 0.90:
            da = ((m_sh["Std"] - Std_t + 90.0) % 180.0) - 90.0
            w_std = min(1.5, 1.5 * (0.95 - Str_t) / 0.20)
            out.append(w_std * da / 5.0)
        if "Sdq" in target_s2:
            out.append(3.0 * (math.log(max(m_sh["Sdq"], 1e-9)) - math.log(max(Sdq_t, 1e-9))))
        if "Sdr" in target_s2:
            out.append(1.5 * (math.log(max(m_sh["Sdr"], 1e-9)) - math.log(max(Sdr_t, 1e-9))))
        for key, tgt, wt in [
            ("Spd", Spd_t, 2.5),
            ("Spc", Spc_t, 2.8),
            ("Sda", Sda_t, 2.2),
            ("Sha", Sha_t, 2.0),
            ("Sdv", Sdv_t, 2.2),
            ("Shv", Shv_t, 2.5),
        ]:
            if key in target_s2:
                out.append(wt * (math.log(max(m_ft[key], 1e-9)) - math.log(max(tgt, 1e-9))))

        r_arr = np.array(out, dtype=np.float64)
        c_val = float(0.5 * np.sum(r_arr * r_arr))
        if c_val < best_cost[0]:
            best_cost[0] = c_val
            best_x[0] = vec.copy()
        return r_arr

    dt_eval = max(tb3 - tb0, 0.05)
    max_evals_p2a = int(np.clip((time_budget * 0.65) / dt_eval, 50, 180))
    _ = res_full(x_mid)
    print(f"[Phase 2A start] budget={max_evals_p2a} evals, init_cost={best_cost[0]:.5f}")

    optimize.least_squares(
        res_full, best_x[0], bounds=(lb, ub),
        method='trf', diff_step=0.05, ftol=1e-4, xtol=1e-4, max_nfev=max_evals_p2a
    )
    print(f"[Phase 2A done in {time.time() - t_start:.1f}s] total_evals={eval_count[0]}, best_cost={best_cost[0]:.5f}")

    rem_time = time_budget - (time.time() - t_start)
    if rem_time > 20.0 and best_cost[0] > 0.001:
        max_evals_p2b = int(np.clip((rem_time * 0.80) / dt_eval, 30, 100))
        optimize.least_squares(
            res_full, best_x[0], bounds=(lb, ub),
            method='trf', diff_step=0.02, ftol=1e-4, xtol=1e-4, max_nfev=max_evals_p2b
        )
        print(f"[Phase 2B done in {time.time() - t_start:.1f}s] total_evals={eval_count[0]}, best_cost={best_cost[0]:.5f}")

    names = [
        "log_k1_par", "log_k1_perp", "p_par", "p_perp",
        "log_k2_par", "log_k2_perp", "log_w2", "alpha2",
        "log_k3", "log_w3", "alpha3",
        "eta2", "eta3", "beta_nl", "dtheta"
    ]
    print("Best params:", ", ".join(f"{n}={v:.3f}" for n, v in zip(names, best_x[0])))

    z2 = build_stage2_field(best_x[0], W_fft, KY64, KX64, K2_64, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=sigma_nl, use_f32=False)

    if "S10z" in target_s2:
        z2 = polish_s10z(z2, dx_um, S10z_t)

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

    print(f"Grid: {rows}x{cols}, dx={dx_um} um, workers={N_WORKERS}")
    rng = np.random.default_rng()

    z_sorted = solve_height_distribution(s1_params, rows * cols)
    t1 = time.time()
    print(f"Height distribution solved in {t1 - t0:.2f}s")

    P = sp_fft.next_fast_len(2 * rows)
    Q = sp_fft.next_fast_len(2 * cols)
    W = rng.standard_normal((P, Q))
    W_fft = sp_fft.rfft2(W, workers=N_WORKERS)

    z1 = generate_stage1_field(W_fft, P, Q, rows, cols, dx_um, z_sorted)
    t2 = time.time()
    print(f"Stage 1 generated in {t2 - t1:.2f}s")

    z2 = synthesize_stage2(W_fft, P, Q, rows, cols, dx_um, z_sorted, s1_params, s2_params, time_budget=260.0)
    t3 = time.time()
    print(f"Stage 2 generated in {t3 - t2:.2f}s")

    # Exact float64 diagnostics
    m1 = compute_stage1_params(z1)
    m2_s1 = compute_stage1_params(z2)
    sh_eval_exact = SpatialHybridEvaluator(rows, cols, dx_um, fast_mode=False)
    m2_sh = sh_eval_exact.evaluate(z2, mode="biased")
    m2_unb = sh_eval_exact.evaluate(z2, mode="unbiased")
    m2_cir = sh_eval_exact.evaluate(z2, mode="circular")
    m2_ft = compute_feature_params(z2, dx_um, Sz=m2_s1["Sz"])
    m2 = {}
    m2.update(m2_s1)
    m2.update(m2_sh)
    m2.update(m2_ft)

    corr = float(np.corrcoef(z1.ravel(), z2.ravel())[0, 1])
    print(f"\nStage 1 <-> Stage 2 Pearson correlation: {corr:.4f}")

    print("\n--- STAGE 1 PARAMETERS ---")
    for k, tv in s1_params.items():
        mv1 = m1[k]
        mv2 = m2[k]
        r1 = 100.0 * (mv1 - tv) / max(abs(tv), 1e-12)
        r2 = 100.0 * (mv2 - tv) / max(abs(tv), 1e-12)
        print(f"  {k:6s}: target={tv:10.5g}  stage1={mv1:10.5g} ({r1:+6.2f}%)  stage2={mv2:10.5g} ({r2:+6.2f}%)")

    print("\n--- STAGE 2 PARAMETERS ---")
    for k, tv in s2_params.items():
        mv = m2[k]
        rel = 100.0 * (mv - tv) / max(abs(tv), 1e-12)
        print(f"  {k:6s}: target={tv:10.5g}  stage2={mv:10.5g} ({rel:+6.2f}%)")

    # Cross-check alternative discrete formulas for Sdq / Sdr
    gy_c, gx_c = np.gradient(z2, dx_um)
    sdq_central = float(np.sqrt(np.mean(gx_c ** 2 + gy_c ** 2)))
    sdr_central = float(100.0 * np.mean(np.sqrt(1.0 + gx_c ** 2 + gy_c ** 2) - 1.0))
    gx_4 = 0.5 * ((z2[:-1, 1:] - z2[:-1, :-1]) + (z2[1:, 1:] - z2[1:, :-1])) / dx_um
    gy_4 = 0.5 * ((z2[1:, :-1] - z2[:-1, :-1]) + (z2[1:, 1:] - z2[:-1, 1:])) / dx_um
    sdq_4c = float(np.sqrt(np.mean(gx_4 ** 2 + gy_4 ** 2)))
    sdr_4c = float(100.0 * np.mean(np.sqrt(1.0 + gx_4 ** 2 + gy_4 ** 2) - 1.0))
    print(f"\nFormula cross-checks:")
    print(f"  Sdq: fwd={m2_sh['Sdq']:.5f}  central={sdq_central:.5f}  4-corner={sdq_4c:.5f}  (target={s2_params['Sdq']:.5f})")
    print(f"  Sdr: fwd={m2_sh['Sdr']:.5f}%  central={sdr_central:.5f}%  4-corner={sdr_4c:.5f}%  (target={s2_params['Sdr']:.5f}%)")
    print(f"  ACF: biased=(Sal={m2_sh['Sal']:.2f}, Str={m2_sh['Str']:.4f})  "
          f"unbiased=(Sal={m2_unb['Sal']:.2f}, Str={m2_unb['Str']:.4f})  "
          f"circular=(Sal={m2_cir['Sal']:.2f}, Str={m2_cir['Str']:.4f})")

    save_csv(os.path.join(output_dir, "stage1.csv"), z1)
    save_csv(os.path.join(output_dir, "stage2.csv"), z2)
    print(f"\nTotal time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
```sig
```python
```
Let me make sure there's no trailing junk — outputting ONE clean Python code block for Test Run #3!

```python
import sys
import os
import json
import time
import math
import numpy as np
from scipy import fft as sp_fft
from scipy import optimize, interpolate, ndimage
from scipy.stats import norm

N_WORKERS = min(4, os.cpu_count() or 1)


# =============================================================================
# ISO 25178-2 Parameter Measurement
# =============================================================================

def compute_stage1_params(z):
    """Compute all 16 ISO 25178-2 height & functional/volume parameters."""
    flat = np.asarray(z, dtype=np.float64).ravel()
    n = flat.size
    mean = float(flat.mean())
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

    z_desc = np.sort(zf)[::-1]
    Sp = float(z_desc[0])
    Sv = float(-z_desc[-1])
    Sz = Sp + Sv

    idx10 = int(round(0.10 * (n - 1)))
    idx80 = int(round(0.80 * (n - 1)))
    c10 = float(z_desc[idx10])
    c80 = float(z_desc[idx80])

    dp = 1.0 / (n - 1)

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
    M = 2001
    p_m = np.linspace(0.0, 1.0, M)
    idx_m = np.round(p_m * (n - 1)).astype(np.int64)
    c_m = z_desc[idx_m]

    win = int(round(0.40 * (M - 1)))
    diffs = c_m[:M - win] - c_m[win:]
    i_best = int(np.argmin(diffs))

    pw = p_m[i_best:i_best + win + 1]
    cw = c_m[i_best:i_best + win + 1]
    pw_mean = pw.mean()
    cw_mean = cw.mean()
    slope = float(np.sum((pw - pw_mean) * (cw - cw_mean)) / np.sum((pw - pw_mean) ** 2))
    y0 = float(cw_mean - slope * pw_mean)
    y1 = float(y0 + slope)
    Sk = y0 - y1

    k1 = int(np.searchsorted(-z_desc, -y0, side='right'))
    k1 = max(1, min(n - 1, k1))
    p1 = k1 / (n - 1)
    Smr1 = 100.0 * p1

    k2 = int(np.searchsorted(-z_desc, -y1, side='left'))
    k2 = max(1, min(n - 1, k2))
    p2 = k2 / (n - 1)
    Smr2 = 100.0 * p2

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


def compute_stage1_exact_quad(c_q, p_q, dp_q, c_u, p_u, idx10_q, idx80_q):
    """High-accuracy evaluation of all 16 stage1 params on non-uniform tail-refined grid."""
    def trapz_nu(f):
        return float(0.5 * np.sum((f[:-1] + f[1:]) * dp_q))

    mean = trapz_nu(c_q)
    cq = c_q - mean
    cu = c_u - mean

    Sa = trapz_nu(np.abs(cq))
    m2 = trapz_nu(cq * cq)
    Sq = math.sqrt(m2) if m2 > 0 else 0.0
    if Sq > 0:
        Ssk = trapz_nu(cq ** 3) / (Sq ** 3)
        Sku = trapz_nu(cq ** 4) / (Sq ** 4)
    else:
        Ssk, Sku = 0.0, 0.0

    Sp = float(cq[0])
    Sv = float(-cq[-1])
    Sz = Sp + Sv

    c10 = float(cq[idx10_q])
    c80 = float(cq[idx80_q])

    def trapz_slice(f, i0, i1):
        return float(0.5 * np.sum((f[i0:i1] + f[i0 + 1:i1 + 1]) * dp_q[i0:i1]))

    Vm10 = trapz_slice(cq - c10, 0, idx10_q)
    Vm80 = trapz_slice(cq - c80, 0, idx80_q)
    Vv10 = trapz_slice(c10 - cq, idx10_q, cq.size - 1)
    Vv80 = trapz_slice(c80 - cq, idx80_q, cq.size - 1)

    Vmp = Vm10
    Vmc = Vm80 - Vm10
    Vvc = Vv10 - Vv80
    Vvv = Vv80

    nu = cu.size
    dpu = 1.0 / (nu - 1)
    win = int(round(0.40 * (nu - 1)))
    diffs = cu[:nu - win] - cu[win:]
    i_best = int(np.argmin(diffs))
    pw = p_u[i_best:i_best + win + 1]
    cw = cu[i_best:i_best + win + 1]
    pw_m = pw.mean()
    cw_m = cw.mean()
    slope = float(np.sum((pw - pw_m) * (cw - cw_m)) / np.sum((pw - pw_m) ** 2))
    y0 = float(cw_m - slope * pw_m)
    y1 = float(y0 + slope)
    Sk = y0 - y1

    k1 = int(np.searchsorted(-cu, -y0, side='right'))
    k1 = max(1, min(nu - 1, k1))
    d1 = cu[k1 - 1] - cu[k1]
    p1 = ((k1 - 1) + np.clip((cu[k1 - 1] - y0) / d1, 0.0, 1.0)) * dpu if d1 > 1e-15 else k1 * dpu
    Smr1 = 100.0 * p1

    k2 = int(np.searchsorted(-cu, -y1, side='left'))
    k2 = max(1, min(nu - 1, k2))
    d2 = cu[k2 - 1] - cu[k2]
    p2 = ((k2 - 1) + np.clip((cu[k2 - 1] - y1) / d2, 0.0, 1.0)) * dpu if d2 > 1e-15 else k2 * dpu
    Smr2 = 100.0 * p2

    A1 = trapz_nu(np.maximum(0.0, cq - y0))
    A2 = trapz_nu(np.maximum(0.0, y1 - cq))
    Spk = float(2.0 * A1 / p1) if p1 > 1e-9 else 0.0
    Svk = float(2.0 * A2 / (1.0 - p2)) if (1.0 - p2) > 1e-9 else 0.0

    return {
        "mean": mean,
        "Sa": Sa, "Sq": Sq, "Ssk": Ssk, "Sku": Sku,
        "Sp": Sp, "Sv": Sv, "Sz": Sz,
        "Sk": Sk, "Spk": Spk, "Svk": Svk, "Smr1": Smr1, "Smr2": Smr2,
        "Vmp": Vmp, "Vmc": Vmc, "Vvc": Vvc, "Vvv": Vvv,
    }


class SpatialHybridEvaluator:
    """Precomputed grids & buffers for fast repeated Sal/Str/Std/Sdq/Sdr evaluation."""

    def __init__(self, M, N, dx_um, fast_mode=False, rmax_hint_um=None):
        self.M = M
        self.N = N
        self.dx_um = dx_um
        self.fast_mode = fast_mode
        self.P = sp_fft.next_fast_len(2 * M - 1)
        self.Q = sp_fft.next_fast_len(2 * N - 1)

        self.max_r = M - 1
        self.max_c = N - 1
        self.r_idx = np.concatenate([np.arange(self.P - self.max_r, self.P), np.arange(0, self.max_r + 1)])
        self.c_idx = np.concatenate([np.arange(self.Q - self.max_c, self.Q), np.arange(0, self.max_c + 1)])

        self.n_angles = 180 if fast_mode else 360
        self.angles = np.linspace(0.0, np.pi, self.n_angles, endpoint=False)
        cos_a = np.cos(self.angles)
        sin_a = np.sin(self.angles)
        lim_c = self.max_c / np.maximum(np.abs(cos_a), 1e-9)
        lim_r = self.max_r / np.maximum(np.abs(sin_a), 1e-9)
        self.angle_max_r = np.minimum(lim_c, lim_r)
        max_rad = float(np.max(self.angle_max_r))
        if fast_mode and rmax_hint_um is not None:
            max_rad = min(max_rad, max(80.0, 2.2 * rmax_hint_um / dx_um + 40.0))
        self.step = 0.5
        self.radii = np.arange(0.0, max_rad, self.step, dtype=np.float64)
        self.rr = self.max_r + np.outer(sin_a, self.radii)
        self.cc = self.max_c + np.outer(cos_a, self.radii)
        self.in_bounds = (
            (self.rr >= 0.0) & (self.rr <= 2 * self.max_r - 1e-6) &
            (self.cc >= 0.0) & (self.cc <= 2 * self.max_c - 1e-6)
        )
        rr_c = np.clip(self.rr, 0.0, 2 * self.max_r - 1e-6)
        cc_c = np.clip(self.cc, 0.0, 2 * self.max_c - 1e-6)
        self.r0 = np.floor(rr_c).astype(np.int32)
        self.c0 = np.floor(cc_c).astype(np.int32)
        self.r1 = np.minimum(self.r0 + 1, 2 * self.max_r)
        self.c1 = np.minimum(self.c0 + 1, 2 * self.max_c)
        self.fr = (rr_c - self.r0).astype(np.float32 if fast_mode else np.float64)
        self.fc = (cc_c - self.c0).astype(np.float32 if fast_mode else np.float64)

        yy = (np.arange(M) - (M - 1) / 2.0) / (M / 2.0)
        xx = (np.arange(N) - (N - 1) / 2.0) / (N / 2.0)
        R2 = yy[:, None] ** 2 + xx[None, :] ** 2
        win = np.where(R2 < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.sqrt(np.minimum(R2, 1.0)))), 0.0)
        self.aps_win = win.astype(np.float32 if fast_mode else np.float64)

        ky = sp_fft.fftfreq(M)
        kx = sp_fft.rfftfreq(N)
        KY, KX = np.meshgrid(ky, kx, indexing='ij')
        KR = np.hypot(KX, KY)
        self.aps_mask = (KR > 1.5 / min(M, N)) & (KR < 0.45)
        theta_psd = (np.degrees(np.arctan2(KY[self.aps_mask], KX[self.aps_mask])) + 90.0) % 180.0
        self.aps_mult = np.where(KX[self.aps_mask] > 0, 2.0, 1.0).astype(np.float64)
        self.aps_bins = np.clip(np.floor(theta_psd).astype(np.int32), 0, 179)

        k_sm = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2)
        self.k_sm = k_sm / k_sm.sum()

    def evaluate(self, z, mode="biased"):
        zm = z - np.mean(z)

        gx = (zm[:-1, 1:] - zm[:-1, :-1]) / self.dx_um
        gy = (zm[1:, :-1] - zm[:-1, :-1]) / self.dx_um
        g2 = gx * gx + gy * gy
        Sdq = float(np.sqrt(np.mean(g2)))
        Sdr = float(100.0 * np.mean(np.sqrt(1.0 + g2) - 1.0))

        dtype = np.float32 if self.fast_mode else np.float64
        zm_t = zm.astype(dtype, copy=False)
        if mode == "circular":
            F = sp_fft.rfft2(zm_t, workers=N_WORKERS)
            acf = sp_fft.irfft2(F.real ** 2 + F.imag ** 2, s=(self.M, self.N), workers=N_WORKERS)
            acf /= acf[0, 0]
            acf_shift = np.fft.fftshift(acf)
            cy, cx = self.M // 2, self.N // 2
            max_r_c = min(cy, cx)
            radii_c = np.arange(0.0, max_r_c, 0.5)
            rr_c = cy + np.outer(np.sin(self.angles), radii_c)
            cc_c = cx + np.outer(np.cos(self.angles), radii_c)
            r0 = np.clip(np.floor(rr_c).astype(np.int32), 0, self.M - 1)
            c0 = np.clip(np.floor(cc_c).astype(np.int32), 0, self.N - 1)
            r1 = np.minimum(r0 + 1, self.M - 1)
            c1 = np.minimum(c0 + 1, self.N - 1)
            fr = rr_c - r0
            fc = cc_c - c0
            vals = (
                (1 - fr) * (1 - fc) * acf_shift[r0, c0]
                + (1 - fr) * fc * acf_shift[r0, c1]
                + fr * (1 - fc) * acf_shift[r1, c0]
                + fr * fc * acf_shift[r1, c1]
            )
            below = vals < 0.2
            has_cross = np.any(below, axis=1)
            first_idx = np.argmax(below, axis=1)
            cross_r = np.full(self.n_angles, float(max_r_c))
            valid = has_cross & (first_idx > 0)
            vi = np.where(valid)[0]
            fi = first_idx[vi]
            v_prev = vals[vi, fi - 1]
            v_curr = vals[vi, fi]
            denom = v_prev - v_curr
            frac = np.where(denom > 1e-12, (v_prev - 0.2) / denom, 0.0)
            cross_r[vi] = radii_c[fi - 1] + np.clip(frac, 0.0, 1.0) * 0.5
        else:
            F = sp_fft.rfft2(zm_t, s=(self.P, self.Q), workers=N_WORKERS)
            acf_full = sp_fft.irfft2(F.real ** 2 + F.imag ** 2, s=(self.P, self.Q), workers=N_WORKERS)
            e0 = float(acf_full[0, 0])
            acf_shift = acf_full[np.ix_(self.r_idx, self.c_idx)] / e0
            if mode == "unbiased":
                dr = np.abs(np.arange(-self.max_r, self.max_r + 1))[:, None]
                dc = np.abs(np.arange(-self.max_c, self.max_c + 1))[None, :]
                overlap = ((self.M - dr) * (self.N - dc)) / float(self.M * self.N)
                acf_shift = acf_shift / np.maximum(overlap, 1e-9)

            vals = (
                (1 - self.fr) * (1 - self.fc) * acf_shift[self.r0, self.c0]
                + (1 - self.fr) * self.fc * acf_shift[self.r0, self.c1]
                + self.fr * (1 - self.fc) * acf_shift[self.r1, self.c0]
                + self.fr * self.fc * acf_shift[self.r1, self.c1]
            )
            below = (vals < 0.2) | (~self.in_bounds)
            has_cross = np.any(below, axis=1)
            first_idx = np.argmax(below, axis=1)
            cross_r = np.minimum(self.angle_max_r, float(self.radii[-1]))
            valid = has_cross & (first_idx > 0)
            vi = np.where(valid)[0]
            fi = first_idx[vi]
            in_b = self.in_bounds[vi, fi]
            v_prev = vals[vi, fi - 1]
            v_curr = vals[vi, fi]
            denom = v_prev - v_curr
            frac = np.where(in_b & (denom > 1e-12), (v_prev - 0.2) / denom, 0.0)
            cross_r[vi] = self.radii[fi - 1] + np.clip(frac, 0.0, 1.0) * self.step

        r_min = float(np.min(cross_r))
        r_max = float(np.max(cross_r))
        Sal = r_min * self.dx_um
        Str = r_min / r_max if r_max > 0 else 1.0

        zw = zm_t * self.aps_win
        F_aps = sp_fft.rfft2(zw, workers=N_WORKERS)
        psd = (F_aps.real ** 2 + F_aps.imag ** 2)[self.aps_mask] * self.aps_mult
        hist = np.bincount(self.aps_bins, weights=psd, minlength=180)
        hist_ext = np.concatenate([hist[-3:], hist, hist[:3]])
        hist_sm = np.convolve(hist_ext, self.k_sm, mode='valid')
        best_bin = int(np.argmax(hist_sm))
        hm = hist_sm[(best_bin - 1) % 180]
        h0 = hist_sm[best_bin]
        hp = hist_sm[(best_bin + 1) % 180]
        denom_p = (hm - 2.0 * h0 + hp)
        delta = 0.5 * (hm - hp) / denom_p if abs(denom_p) > 1e-15 else 0.0
        Std = float((best_bin + 0.5 + np.clip(delta, -0.5, 0.5)) % 180.0)

        return {"Sal": Sal, "Str": Str, "Std": Std, "Sdq": Sdq, "Sdr": Sdr}


def watershed_wolf_pruning(z_in, threshold, dx_um):
    """Fast exact steepest-descent watershed + Wolf pruning (topological persistence)."""
    M, N = z_in.shape
    n_pix = M * N
    z = np.asarray(z_in, dtype=np.float64)

    zp = np.pad(z, 1, mode='constant', constant_values=np.inf)
    idx_grid = np.arange(n_pix, dtype=np.int32).reshape(M, N)
    ip = np.pad(idx_grid, 1, mode='constant', constant_values=-1)

    best_z = z.copy()
    best_idx = idx_grid.copy()

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nz = zp[1 + dr:M + 1 + dr, 1 + dc:N + 1 + dc]
            ni = ip[1 + dr:M + 1 + dr, 1 + dc:N + 1 + dc]
            better = (nz < best_z) | ((nz == best_z) & (ni < best_idx))
            best_z = np.where(better, nz, best_z)
            best_idx = np.where(better, ni, best_idx)

    parent = best_idx.ravel()
    for _ in range(16):
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt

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

    b1_list, b2_list, h_list = [], [], []
    m_h = raw_labels_2d[:, :-1] != raw_labels_2d[:, 1:]
    if np.any(m_h):
        b1_list.append(raw_labels_2d[:, :-1][m_h])
        b2_list.append(raw_labels_2d[:, 1:][m_h])
        h_list.append(np.maximum(z[:, :-1][m_h], z[:, 1:][m_h]))
    m_v = raw_labels_2d[:-1, :] != raw_labels_2d[1:, :]
    if np.any(m_v):
        b1_list.append(raw_labels_2d[:-1, :][m_v])
        b2_list.append(raw_labels_2d[1:, :][m_v])
        h_list.append(np.maximum(z[:-1, :][m_v], z[1:, :][m_v]))
    m_d1 = raw_labels_2d[:-1, :-1] != raw_labels_2d[1:, 1:]
    if np.any(m_d1):
        b1_list.append(raw_labels_2d[:-1, :-1][m_d1])
        b2_list.append(raw_labels_2d[1:, 1:][m_d1])
        h_list.append(np.maximum(z[:-1, :-1][m_d1], z[1:, 1:][m_d1]))
    m_d2 = raw_labels_2d[:-1, 1:] != raw_labels_2d[1:, :-1]
    if np.any(m_d2):
        b1_list.append(raw_labels_2d[:-1, 1:][m_d2])
        b2_list.append(raw_labels_2d[1:, :-1][m_d2])
        h_list.append(np.maximum(z[:-1, 1:][m_d2], z[1:, :-1][m_d2]))

    b1 = np.concatenate(b1_list)
    b2 = np.concatenate(b2_list)
    he = np.concatenate(h_list)

    lo = np.minimum(b1, b2).astype(np.int64)
    hi = np.maximum(b1, b2).astype(np.int64)
    keys = lo * K + hi
    order_h = np.argsort(he, kind='mergesort')
    keys_s = keys[order_h]
    _, first_u = np.unique(keys_s, return_index=True)
    sel = order_h[np.sort(first_u)]
    eb1 = b1[sel].tolist()
    eb2 = b2[sel].tolist()
    ehe = he[sel].tolist()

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
            if h_val < saddle_h[r_deep]:
                saddle_h[r_deep] = h_val
            if h_val < saddle_h[r_shal]:
                saddle_h[r_shal] = h_val

    basin_root = np.array([find(i) for i in range(K)], dtype=np.int32)
    surv_roots, remap = np.unique(basin_root, return_inverse=True)
    n_surv = surv_roots.size
    final_labels = remap[raw_labels]

    px_area = dx_um * dx_um
    counts = np.bincount(final_labels, minlength=n_surv)
    areas = counts * px_area

    z_s_arr = np.array([saddle_h[r] for r in surv_roots], dtype=np.float64)
    if n_surv == 1 or np.any(~np.isfinite(z_s_arr)):
        z_max = float(z_flat.max())
        z_s_arr = np.where(np.isfinite(z_s_arr), z_s_arr, z_max)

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

    n_dales, dale_areas, dale_vols, pit_idx, pit_z = watershed_wolf_pruning(zm, thresh, dx_um)
    Sda = float(np.mean(dale_areas))
    Sdv = float(np.mean(dale_vols))

    n_hills, hill_areas, hill_vols, peak_idx, neg_peak_z = watershed_wolf_pruning(-zm, thresh, dx_um)
    peak_z = -neg_peak_z
    Sha = float(np.mean(hill_areas))
    Shv = float(np.mean(hill_vols))

    total_area_mm2 = (M * N * dx_um * dx_um) * 1e-6
    Spd = float(n_hills / total_area_mm2)

    pr = peak_idx // N
    pc = peak_idx % N
    zpad = np.pad(zm, 1, mode='reflect')
    rr = pr + 1
    cc = pc + 1
    z0 = zpad[rr, cc]
    zxx = (zpad[rr, cc + 1] - 2.0 * z0 + zpad[rr, cc - 1]) / (dx_um * dx_um)
    zyy = (zpad[rr + 1, cc] - 2.0 * z0 + zpad[rr - 1, cc]) / (dx_um * dx_um)
    curv_um = -0.5 * (zxx + zyy)
    Spc = float(np.mean(curv_um) * 1000.0)

    k_p = min(5, peak_z.size)
    k_v = min(5, pit_z.size)
    top5_p = np.sort(peak_z)[-k_p:]
    bot5_v = np.sort(-pit_z)[-k_v:]
    S10z = float(np.mean(top5_p) + np.mean(bot5_v))

    return {
        "Spd": Spd, "Spc": Spc, "S10z": S10z,
        "Sda": Sda, "Sha": Sha, "Sdv": Sdv, "Shv": Shv,
    }


# =============================================================================
# Stage 1: Exact Scale-Invariant 1D Height Distribution Synthesis
# =============================================================================

def solve_height_distribution(target_s1, n_total):
    """
    Construct a smooth monotonic height distribution z_sorted (descending, length n_total)
    matching all 16 stage1_params to < 0.05% accuracy, completely scale-invariant.
    """
    Sp_raw = target_s1["Sp"]
    Sv_raw = target_s1["Sv"]
    Sz_raw = target_s1.get("Sz", Sp_raw + Sv_raw)
    S_scale = max(Sz_raw, Sp_raw + Sv_raw, 1e-12)

    linear_keys = {"Sa", "Sq", "Sp", "Sv", "Sz", "Sk", "Spk", "Svk", "Vmp", "Vmc", "Vvc", "Vvv"}
    tgt = {}
    for k, v in target_s1.items():
        tgt[k] = v / S_scale if k in linear_keys else v

    scale_z = tgt["Sz"] / (tgt["Sp"] + tgt["Sv"]) if (tgt["Sp"] + tgt["Sv"]) > 0 else 1.0
    Sp_n = tgt["Sp"] * scale_z
    Sv_n = tgt["Sv"] * scale_z
    Sz_n = Sp_n + Sv_n
    Sq_n = tgt["Sq"]

    base_knots = [
        0.0, 2e-6, 1e-5, 4e-5, 1.5e-4, 5e-4, 1.5e-3, 4e-3, 9e-3, 0.018, 0.032, 0.052, 0.075, 0.10,
        0.135, 0.175, 0.22, 0.27, 0.33, 0.39, 0.45, 0.51, 0.57, 0.63, 0.69, 0.745, 0.80,
        0.835, 0.87, 0.90, 0.928, 0.952, 0.970, 0.983, 0.991, 0.996, 0.9985, 0.9995, 0.99985, 0.99996, 0.99999, 0.999998, 1.0
    ]
    for extra in (tgt.get("Smr1", 10.0) / 100.0, tgt.get("Smr2", 85.0) / 100.0):
        if 0.002 < extra < 0.998:
            base_knots.append(extra)
    knots = np.array(sorted(base_knots))
    keep = [knots[0]]
    for x in knots[1:]:
        if x - keep[-1] > 1e-7:
            keep.append(x)
    knots = np.array(keep)
    knots[-1] = 1.0
    K = knots.size
    dk = np.diff(knots)

    p_q_list = []
    for i in range(K - 1):
        p_q_list.append(np.linspace(knots[i], knots[i + 1], 10, endpoint=False))
    p_q_list.append(np.array([1.0]))
    p_q = np.concatenate(p_q_list)
    dp_q = np.diff(p_q)
    idx10_q = int(np.argmin(np.abs(p_q - 0.10)))
    idx80_q = int(np.argmin(np.abs(p_q - 0.80)))

    p_u = np.linspace(0.0, 1.0, 2001)

    c10_est = tgt.get("Vvc", 0.1) + tgt.get("Vvv", 0.02) - tgt.get("Vmp", 0.01)
    c80_est = tgt.get("Vvv", 0.02) - tgt.get("Vmp", 0.01) - tgt.get("Vmc", 0.1)
    z_norm = norm.ppf(np.clip(1.0 - knots, 1e-6, 1.0 - 1e-6))
    c_init = np.where(
        z_norm >= 0,
        Sp_n * (z_norm / z_norm[0]),
        -Sv_n * (z_norm / z_norm[-1]),
    )
    c_lin = c10_est + (c80_est - c10_est) * (knots - 0.10) / 0.70
    w_core = np.exp(-((knots - 0.45) / 0.35) ** 4)
    c_init = (1.0 - 0.6 * w_core) * c_init + 0.6 * w_core * c_lin
    c_init[0] = Sp_n
    c_init[-1] = -Sv_n
    deltas_init = np.maximum(-np.diff(c_init), 1e-7 * Sz_n * dk)
    u0 = np.log(deltas_init / np.sum(deltas_init))

    param_keys = [
        "Sa", "Sq", "Ssk", "Sku", "Sp", "Sv", "Sz",
        "Sk", "Spk", "Svk", "Smr1", "Smr2",
        "Vmp", "Vmc", "Vvc", "Vvv"
    ]
    active_keys = [k for k in param_keys if k in tgt]

    def eval_curve(u, use_pchip=False):
        u_shift = u - np.max(u)
        w = np.exp(u_shift)
        deltas = Sz_n * (w / np.sum(w))
        c_k = np.empty(K)
        c_k[0] = Sp_n
        c_k[1:] = Sp_n - np.cumsum(deltas)
        c_k[-1] = -Sv_n
        if use_pchip:
            pc = interpolate.PchipInterpolator(knots, c_k)
            c_q = pc(p_q)
            c_u = pc(p_u)
        else:
            c_q = np.interp(p_q, knots, c_k)
            c_u = np.interp(p_u, knots, c_k)
        return c_k, c_q, c_u, deltas

    def make_residuals(use_pchip=False, reg_wt=0.001):
        def residuals(u):
            _, c_q, c_u, deltas = eval_curve(u, use_pchip=use_pchip)
            meas = compute_stage1_exact_quad(c_q, p_q, dp_q, c_u, p_u, idx10_q, idx80_q)
            res = [10.0 * meas["mean"] / max(Sq_n, 1e-9)]
            for k in active_keys:
                tv = tgt[k]
                mv = meas[k]
                if k == "Ssk":
                    denom = max(abs(tv), 0.5)
                    wt = 3.0
                elif k == "Sku":
                    denom = max(abs(tv), 1.0)
                    wt = 3.0
                elif k in ("Sp", "Sv", "Sz", "Sa", "Sq"):
                    denom = max(abs(tv), 1e-6)
                    wt = 4.0
                else:
                    denom = max(abs(tv), 1e-6)
                    wt = 3.0
                res.append(wt * (mv - tv) / denom)
            log_slope = np.log(np.maximum(deltas / dk, 1e-12))
            d2 = np.diff(log_slope, n=2)
            res.extend((reg_wt * d2).tolist())
            return np.array(res, dtype=np.float64)
        return residuals

    opt1 = optimize.least_squares(
        make_residuals(use_pchip=False, reg_wt=0.0015), u0, method='trf',
        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=600
    )
    opt2 = optimize.least_squares(
        make_residuals(use_pchip=True, reg_wt=0.0005), opt1.x, method='trf',
        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=300
    )
    c_k, _, _, _ = eval_curve(opt2.x, use_pchip=True)

    pchip = interpolate.PchipInterpolator(knots, c_k)
    p_full = np.linspace(0.0, 1.0, n_total)
    z_sorted = pchip(p_full) * S_scale
    Sp_use = Sp_n * S_scale
    Sv_use = Sv_n * S_scale

    mean_err = float(np.mean(z_sorted))
    w_int = np.sin(np.pi * p_full) ** 2
    z_sorted -= mean_err * (w_int / np.mean(w_int))
    z_sorted = np.sort(z_sorted)[::-1]
    z_sorted[0] = Sp_use
    z_sorted[-1] = -Sv_use
    rem = float(np.sum(z_sorted))
    z_sorted[1:-1] -= rem / (n_total - 2)
    z_sorted = np.sort(z_sorted)[::-1]

    return z_sorted


def rank_map_to_distribution(field, z_sorted_desc):
    """Map 2D field to exact 1D height distribution z_sorted_desc (highest->z_sorted[0])."""
    flat = field.ravel()
    order = np.argsort(flat)
    out = np.empty_like(z_sorted_desc)
    out[order] = z_sorted_desc[::-1]
    return out.reshape(field.shape)


def remove_plane(z):
    """Subtract least-squares plane from 2D array."""
    M, N = z.shape
    y = np.linspace(-1.0, 1.0, M, dtype=z.dtype)[:, None]
    x = np.linspace(-1.0, 1.0, N, dtype=z.dtype)[None, :]
    m = np.mean(z)
    zm = z - m
    ax = np.sum(zm * x) / (np.sum(x * x) * M)
    ay = np.sum(zm * y) / (np.sum(y * y) * N)
    return zm - ax * x - ay * y


# =============================================================================
# Stage 1 & Stage 2 Spatial Field Synthesis
# =============================================================================

def make_freq_grid(P, Q, dx_um, dtype=np.float64):
    ky = sp_fft.fftfreq(P, d=dx_um).astype(dtype)
    kx = sp_fft.rfftfreq(Q, d=dx_um).astype(dtype)
    return ky[:, None], kx[None, :]


def generate_stage1_field(W_fft, P, Q, M, N, dx_um, z_sorted_desc):
    """Generate Stage 1 height map using ONLY stage1_params and grid geometry."""
    KY, KX = make_freq_grid(P, Q, dx_um, dtype=np.float64)
    K2 = KX * KX + KY * KY
    L0 = 0.04 * min(M, N) * dx_um
    k0 = 1.0 / (2.0 * np.pi * L0)
    k_cut = 0.25 / dx_um
    amp = ((k0 * k0 + K2) ** (-0.65)) * np.exp(-0.5 * (K2 / (k_cut * k_cut)))
    amp[0, 0] = 0.0
    g_full = sp_fft.irfft2(W_fft * amp, s=(P, Q), workers=N_WORKERS)
    r0 = (P - M) // 2
    c0 = (Q - N) // 2
    g = remove_plane(g_full[r0:r0 + M, c0:c0 + N])
    return rank_map_to_distribution(g, z_sorted_desc)


def build_stage2_field(params_vec, W_fft, KY, KX, K2, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=3.0, use_f32=False):
    """
    Synthesize candidate Stage 2 surface from spectral & nonlinear modulation parameters
    using the SAME underlying white noise W_fft as Stage 1!
    """
    (
        log_k1_par, log_k1_perp, p_par, p_perp,
        log_k2_par, log_k2_perp, log_w2, alpha2,
        log_k3, log_w3, alpha3,
        eta2, eta3, beta_nl, dtheta
    ) = params_vec

    dtype = np.float32 if use_f32 else np.float64
    theta = std_rad + dtheta
    ct = dtype(math.cos(theta))
    st = dtype(math.sin(theta))
    K_par = KX * ct + KY * st
    K_perp = -KX * st + KY * ct

    k1_par = dtype(math.exp(log_k1_par))
    k1_perp = dtype(math.exp(log_k1_perp))
    pp = dtype(np.clip(p_par, 1.0, 8.0))
    pr = dtype(np.clip(p_perp, 1.0, 8.0))
    arg1 = (np.abs(K_par) / k1_par) ** pp + (np.abs(K_perp) / k1_perp) ** pr
    A1 = np.exp(dtype(-0.5) * np.minimum(arg1, dtype(70.0)))
    A1[0, 0] = 0.0

    r0 = (P - M) // 2
    c0 = (Q - N) // 2

    def field_from_amp(A):
        f_full = sp_fft.irfft2(W_fft * A, s=(P, Q), workers=N_WORKERS)
        f = f_full[r0:r0 + M, c0:c0 + N]
        f = f - np.mean(f)
        s = float(np.std(f))
        return f / dtype(s) if s > 1e-12 else f

    g1 = field_from_amp(A1)
    w2 = math.exp(log_w2)
    w3 = math.exp(log_w3)

    g12 = g1
    if w2 > 1e-5:
        k2_par = dtype(math.exp(log_k2_par))
        k2_perp = dtype(math.exp(log_k2_perp))
        arg2 = (K_par / k2_par) ** 2 + (K_perp / k2_perp) ** 2
        a2 = float(np.clip(alpha2, 0.0, 2.5))
        if a2 > 0.01:
            A2 = (K2 ** dtype(0.5 * a2)) * np.exp(dtype(-0.5) * np.minimum(arg2, dtype(70.0)))
        else:
            A2 = np.exp(dtype(-0.5) * np.minimum(arg2, dtype(70.0)))
        A2[0, 0] = 0.0
        g2 = field_from_amp(A2)
        if abs(eta2) > 1e-4:
            m2 = np.exp(dtype(np.clip(eta2, -1.2, 1.2)) * np.clip(g1, dtype(-2.2), dtype(2.2)))
            m2 = m2 / dtype(math.sqrt(float(np.mean(m2 * m2))) + 1e-12)
            g12 = g12 + dtype(math.sqrt(w2)) * m2 * g2
        else:
            g12 = g12 + dtype(math.sqrt(w2)) * g2

    g12_n = g12 - np.mean(g12)
    s12 = float(np.std(g12_n))
    if s12 > 1e-12:
        g12_n = g12_n / dtype(s12)

    g = g12_n

    # Spatial quadratic dome/needle fullness term: LP(g12^2 - 1)
    if abs(beta_nl) > 1e-4:
        q_raw = ndimage.gaussian_filter(g12_n * g12_n - dtype(1.0), sigma=sigma_nl)
        q_raw = q_raw - np.mean(q_raw)
        sq = float(np.std(q_raw))
        if sq > 1e-12:
            g = g + dtype(np.clip(beta_nl, -0.6, 0.6)) * (q_raw / dtype(sq))

    # High-frequency curvature/gradient component with peak-localized modulation
    if w3 > 1e-5:
        k3 = dtype(math.exp(log_k3))
        a3 = float(np.clip(alpha3, 0.0, 3.0))
        arg3 = K2 / (k3 * k3)
        if a3 > 0.01:
            A3 = (K2 ** dtype(0.5 * a3)) * np.exp(dtype(-0.5) * np.minimum(arg3, dtype(70.0)))
        else:
            A3 = np.exp(dtype(-0.5) * np.minimum(arg3, dtype(70.0)))
        A3[0, 0] = 0.0
        g3 = field_from_amp(A3)
        if abs(eta3) > 1e-4:
            m3 = np.exp(dtype(np.clip(eta3, -1.2, 1.5)) * np.clip(g12_n, dtype(-2.5), dtype(2.5)))
            m3 = m3 / dtype(math.sqrt(float(np.mean(m3 * m3))) + 1e-12)
            g = g + dtype(math.sqrt(w3)) * m3 * g3
        else:
            g = g + dtype(math.sqrt(w3)) * g3

    g = remove_plane(g)
    return rank_map_to_distribution(g, z_sorted_desc)


def polish_s10z(z, dx_um, target_s10z):
    """Gently adjust peaks 2..5 and pits 2..5 so S10z matches target_s10z closely."""
    M, N = z.shape
    z_out = z.copy()
    Sz = float(z_out.max() - z_out.min())
    thresh = 0.05 * Sz
    eps_z = 1e-6 * Sz

    rad = 3
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    bump = np.exp(-0.5 * (xx * xx + yy * yy) / (1.2 * 1.2))

    for _ in range(4):
        _, _, _, pit_idx, pit_z = watershed_wolf_pruning(z_out, thresh, dx_um)
        _, _, _, peak_idx, neg_peak_z = watershed_wolf_pruning(-z_out, thresh, dx_um)
        peak_z = -neg_peak_z

        if peak_z.size < 5 or pit_z.size < 5:
            break

        p_ord = np.argsort(peak_z)[::-1][:5]
        v_ord = np.argsort(-pit_z)[::-1][:5]
        cur_s10z = float(np.mean(peak_z[p_ord]) + np.mean(-pit_z[v_ord]))
        err = target_s10z - cur_s10z
        if abs(err) < 0.001 * target_s10z:
            break

        sp_max = float(peak_z[p_ord[0]])
        sv_max = float(-pit_z[v_ord[0]])
        delta_each = err * 5.0 / 8.0

        for k in range(1, 5):
            idx = int(peak_idx[p_ord[k]])
            r, c = idx // N, idx % N
            cur_h = z_out[r, c]
            new_h = min(sp_max - eps_z, max(0.0, cur_h + delta_each))
            dh = new_h - cur_h
            r0, r1 = max(0, r - rad), min(M, r + rad + 1)
            c0, c1 = max(0, c - rad), min(N, c + rad + 1)
            z_out[r0:r1, c0:c1] += dh * bump[r0 - (r - rad):r1 - (r - rad), c0 - (c - rad):c1 - (c - rad)]

        for k in range(1, 5):
            idx = int(pit_idx[v_ord[k]])
            r, c = idx // N, idx % N
            cur_d = -z_out[r, c]
            new_d = min(sv_max - eps_z, max(0.0, cur_d + delta_each))
            dd = new_d - cur_d
            r0, r1 = max(0, r - rad), min(M, r + rad + 1)
            c0, c1 = max(0, c - rad), min(N, c + rad + 1)
            z_out[r0:r1, c0:c1] -= dd * bump[r0 - (r - rad):r1 - (r - rad), c0 - (c - rad):c1 - (c - rad)]

        z_out -= np.mean(z_out)
    return z_out


def synthesize_stage2(W_fft, P, Q, M, N, dx_um, z_sorted_desc, target_s1, target_s2, time_budget=260.0):
    """Optimize Stage 2 spectral & modulation parameters using Trust-Region Least Squares."""
    t_start = time.time()

    W_fft32 = W_fft.astype(np.complex64)
    KY32, KX32 = make_freq_grid(P, Q, dx_um, dtype=np.float32)
    K2_32 = KX32 * KX32 + KY32 * KY32
    KY64, KX64 = make_freq_grid(P, Q, dx_um, dtype=np.float64)
    K2_64 = KX64 * KX64 + KY64 * KY64

    Sal_t = target_s2.get("Sal", 30.0)
    Str_t = max(min(target_s2.get("Str", 0.5), 1.0), 1e-4)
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
    Sz_t = target_s1.get("Sz", float(z_sorted_desc[0] - z_sorted_desc[-1]))

    std_rad = math.radians(Std_t)
    Rmax_t = Sal_t / Str_t
    L_feat = math.sqrt(max(Sha_t, dx_um * dx_um))
    sigma_nl = float(np.clip(0.18 * L_feat / dx_um, 1.5, 8.0))

    sh_eval_fast = SpatialHybridEvaluator(M, N, dx_um, fast_mode=True, rmax_hint_um=Rmax_t)

    k1_perp_0 = np.clip(0.285 / max(Sal_t, dx_um), 1e-5, 0.45 / dx_um)
    k1_par_0 = np.clip(0.285 / max(Rmax_t, dx_um), 1e-5, 0.45 / dx_um)
    k2_perp_0 = np.clip(0.45 / max(Sal_t, dx_um), 1e-4, 0.35 / dx_um)
    k2_par_0 = np.clip(0.45 / max(L_feat, dx_um), 1e-4, 0.35 / dx_um)
    k3_0 = np.clip(0.20 / dx_um, 1e-3, 0.32 / dx_um)

    x0 = np.array([
        math.log(k1_par_0), math.log(k1_perp_0), 3.0, 2.0,
        math.log(k2_par_0), math.log(k2_perp_0), math.log(0.15), 1.0,
        math.log(k3_0), math.log(0.03), 1.5,
        0.0, 0.2, 0.0, 0.0
    ], dtype=np.float64)

    kmin = math.log(1e-5)
    kmax = math.log(0.45 / dx_um)
    dtheta_lim = 1.5 if Str_t > 0.75 else 0.30
    lb = np.array([
        kmin, kmin, 1.0, 1.0,
        kmin, kmin, math.log(1e-5), 0.0,
        math.log(0.02 / dx_um), math.log(1e-5), 0.0,
        -1.2, -1.2, -0.55, -dtheta_lim
    ], dtype=np.float64)
    ub = np.array([
        kmax, kmax, 8.0, 8.0,
        kmax, kmax, math.log(4.0), 2.5,
        math.log(0.36 / dx_um), math.log(3.0), 3.0,
        1.2, 1.5, 0.55, dtheta_lim
    ], dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

    p1_idx = [0, 1, 8, 9, 14]
    p1_lb = lb[p1_idx]
    p1_ub = ub[p1_idx]

    def res_phase1(sub_x):
        vec = x0.copy()
        vec[p1_idx] = sub_x
        z_c = build_stage2_field(vec, W_fft32, KY32, KX32, K2_32, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=sigma_nl, use_f32=True)
        m = sh_eval_fast.evaluate(z_c, mode="biased")
        out = []
        if "Sal" in target_s2:
            out.append(2.0 * (math.log(max(m["Sal"], 1e-6)) - math.log(max(Sal_t, 1e-6))))
        if "Str" in target_s2:
            out.append(2.0 * (math.log(max(m["Str"], 1e-5)) - math.log(Str_t)))
        if "Std" in target_s2 and Str_t < 0.90:
            da = ((m["Std"] - Std_t + 90.0) % 180.0) - 90.0
            w_std = min(1.0, (0.95 - Str_t) / 0.20)
            out.append(w_std * da / 10.0)
        if "Sdq" in target_s2:
            out.append(2.0 * (math.log(max(m["Sdq"], 1e-9)) - math.log(max(Sdq_t, 1e-9))))
        if "Sdr" in target_s2:
            out.append(1.0 * (math.log(max(m["Sdr"], 1e-9)) - math.log(max(Sdr_t, 1e-9))))
        return np.array(out, dtype=np.float64)

    opt1 = optimize.least_squares(
        res_phase1, x0[p1_idx], bounds=(p1_lb, p1_ub),
        method='trf', diff_step=0.05, ftol=1e-4, xtol=1e-4, max_nfev=30
    )
    x_mid = x0.copy()
    x_mid[p1_idx] = opt1.x
    print(f"[Phase 1 done in {time.time() - t_start:.1f}s] nfev={opt1.nfev}, cost={opt1.cost:.6f}")

    tb0 = time.time()
    z_tmp = build_stage2_field(x_mid, W_fft32, KY32, KX32, K2_32, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=sigma_nl, use_f32=True)
    tb1 = time.time()
    _ = sh_eval_fast.evaluate(z_tmp, mode="biased")
    tb2 = time.time()
    _ = compute_feature_params(z_tmp, dx_um, Sz=Sz_t)
    tb3 = time.time()
    print(f"[Timing] build={tb1-tb0:.2f}s, spatial/hybrid={tb2-tb1:.2f}s, features={tb3-tb2:.2f}s, total={tb3-tb0:.2f}s")

    best_cost = [float('inf')]
    best_x = [x_mid.copy()]
    eval_count = [0]

    def res_full(vec):
        eval_count[0] += 1
        z_c = build_stage2_field(vec, W_fft32, KY32, KX32, K2_32, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=sigma_nl, use_f32=True)
        m_sh = sh_eval_fast.evaluate(z_c, mode="biased")
        m_ft = compute_feature_params(z_c, dx_um, Sz=Sz_t)

        out = []
        if "Sal" in target_s2:
            out.append(2.5 * (math.log(max(m_sh["Sal"], 1e-6)) - math.log(max(Sal_t, 1e-6))))
        if "Str" in target_s2:
            out.append(2.5 * (math.log(max(m_sh["Str"], 1e-5)) - math.log(Str_t)))
        if "Std" in target_s2 and Str_t < 0.90:
            da = ((m_sh["Std"] - Std_t + 90.0) % 180.0) - 90.0
            w_std = min(1.5, 1.5 * (0.95 - Str_t) / 0.20)
            out.append(w_std * da / 5.0)
        if "Sdq" in target_s2:
            out.append(3.0 * (math.log(max(m_sh["Sdq"], 1e-9)) - math.log(max(Sdq_t, 1e-9))))
        if "Sdr" in target_s2:
            out.append(1.5 * (math.log(max(m_sh["Sdr"], 1e-9)) - math.log(max(Sdr_t, 1e-9))))
        for key, tgt, wt in [
            ("Spd", Spd_t, 2.5),
            ("Spc", Spc_t, 2.8),
            ("Sda", Sda_t, 2.2),
            ("Sha", Sha_t, 2.0),
            ("Sdv", Sdv_t, 2.2),
            ("Shv", Shv_t, 2.5),
        ]:
            if key in target_s2:
                out.append(wt * (math.log(max(m_ft[key], 1e-9)) - math.log(max(tgt, 1e-9))))

        r_arr = np.array(out, dtype=np.float64)
        c_val = float(0.5 * np.sum(r_arr * r_arr))
        if c_val < best_cost[0]:
            best_cost[0] = c_val
            best_x[0] = vec.copy()
        return r_arr

    dt_eval = max(tb3 - tb0, 0.05)
    max_evals_p2a = int(np.clip((time_budget * 0.65) / dt_eval, 50, 180))
    _ = res_full(x_mid)
    print(f"[Phase 2A start] budget={max_evals_p2a} evals, init_cost={best_cost[0]:.5f}")

    optimize.least_squares(
        res_full, best_x[0], bounds=(lb, ub),
        method='trf', diff_step=0.05, ftol=1e-4, xtol=1e-4, max_nfev=max_evals_p2a
    )
    print(f"[Phase 2A done in {time.time() - t_start:.1f}s] total_evals={eval_count[0]}, best_cost={best_cost[0]:.5f}")

    rem_time = time_budget - (time.time() - t_start)
    if rem_time > 20.0 and best_cost[0] > 0.001:
        max_evals_p2b = int(np.clip((rem_time * 0.80) / dt_eval, 30, 100))
        optimize.least_squares(
            res_full, best_x[0], bounds=(lb, ub),
            method='trf', diff_step=0.02, ftol=1e-4, xtol=1e-4, max_nfev=max_evals_p2b
        )
        print(f"[Phase 2B done in {time.time() - t_start:.1f}s] total_evals={eval_count[0]}, best_cost={best_cost[0]:.5f}")

    names = [
        "log_k1_par", "log_k1_perp", "p_par", "p_perp",
        "log_k2_par", "log_k2_perp", "log_w2", "alpha2",
        "log_k3", "log_w3", "alpha3",
        "eta2", "eta3", "beta_nl", "dtheta"
    ]
    print("Best params:", ", ".join(f"{n}={v:.3f}" for n, v in zip(names, best_x[0])))

    z2 = build_stage2_field(best_x[0], W_fft, KY64, KX64, K2_64, P, Q, M, N, z_sorted_desc, std_rad, sigma_nl=sigma_nl, use_f32=False)

    if "S10z" in target_s2:
        z2 = polish_s10z(z2, dx_um, S10z_t)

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

    print(f"Grid: {rows}x{cols}, dx={dx_um} um, workers={N_WORKERS}")
    rng = np.random.default_rng()

    z_sorted = solve_height_distribution(s1_params, rows * cols)
    t1 = time.time()
    print(f"Height distribution solved in {t1 - t0:.2f}s")

    P = sp_fft.next_fast_len(2 * rows)
    Q = sp_fft.next_fast_len(2 * cols)
    W = rng.standard_normal((P, Q))
    W_fft = sp_fft.rfft2(W, workers=N_WORKERS)

    z1 = generate_stage1_field(W_fft, P, Q, rows, cols, dx_um, z_sorted)
    t2 = time.time()
    print(f"Stage 1 generated in {t2 - t1:.2f}s")

    z2 = synthesize_stage2(W_fft, P, Q, rows, cols, dx_um, z_sorted, s1_params, s2_params, time_budget=260.0)
    t3 = time.time()
    print(f"Stage 2 generated in {t3 - t2:.2f}s")

    m1 = compute_stage1_params(z1)
    m2_s1 = compute_stage1_params(z2)
    sh_eval_exact = SpatialHybridEvaluator(rows, cols, dx_um, fast_mode=False)
    m2_sh = sh_eval_exact.evaluate(z2, mode="biased")
    m2_unb = sh_eval_exact.evaluate(z2, mode="unbiased")
    m2_cir = sh_eval_exact.evaluate(z2, mode="circular")
    m2_ft = compute_feature_params(z2, dx_um, Sz=m2_s1["Sz"])
    m2 = {}
    m2.update(m2_s1)
    m2.update(m2_sh)
    m2.update(m2_ft)

    corr = float(np.corrcoef(z1.ravel(), z2.ravel())[0, 1])
    print(f"\nStage 1 <-> Stage 2 Pearson correlation: {corr:.4f}")

    print("\n--- STAGE 1 PARAMETERS ---")
    for k, tv in s1_params.items():
        mv1 = m1[k]
        mv2 = m2[k]
        r1 = 100.0 * (mv1 - tv) / max(abs(tv), 1e-12)
        r2 = 100.0 * (mv2 - tv) / max(abs(tv), 1e-12)
        print(f"  {k:6s}: target={tv:10.5g}  stage1={mv1:10.5g} ({r1:+6.2f}%)  stage2={mv2:10.5g} ({r2:+6.2f}%)")

    print("\n--- STAGE 2 PARAMETERS ---")
    for k, tv in s2_params.items():
        mv = m2[k]
        rel = 100.0 * (mv - tv) / max(abs(tv), 1e-12)
        print(f"  {k:6s}: target={tv:10.5g}  stage2={mv:10.5g} ({rel:+6.2f}%)")

    gy_c, gx_c = np.gradient(z2, dx_um)
    sdq_central = float(np.sqrt(np.mean(gx_c ** 2 + gy_c ** 2)))
    sdr_central = float(100.0 * np.mean(np.sqrt(1.0 + gx_c ** 2 + gy_c ** 2) - 1.0))
    gx_4 = 0.5 * ((z2[:-1, 1:] - z2[:-1, :-1]) + (z2[1:, 1:] - z2[1:, :-1])) / dx_um
    gy_4 = 0.5 * ((z2[1:, :-1] - z2[:-1, :-1]) + (z2[1:, 1:] - z2[:-1, 1:])) / dx_um
    sdq_4c = float(np.sqrt(np.mean(gx_4 ** 2 + gy_4 ** 2)))
    sdr_4c = float(100.0 * np.mean(np.sqrt(1.0 + gx_4 ** 2 + gy_4 ** 2) - 1.0))
    print(f"\nFormula cross-checks:")
    print(f"  Sdq: fwd={m2_sh['Sdq']:.5f}  central={sdq_central:.5f}  4-corner={sdq_4c:.5f}  (target={s2_params['Sdq']:.5f})")
    print(f"  Sdr: fwd={m2_sh['Sdr']:.5f}%  central={sdr_central:.5f}%  4-corner={sdr_4c:.5f}%  (target={s2_params['Sdr']:.5f}%)")
    print(f"  ACF: biased=(Sal={m2_sh['Sal']:.2f}, Str={m2_sh['Str']:.4f})  "
          f"unbiased=(Sal={m2_unb['Sal']:.2f}, Str={m2_unb['Str']:.4f})  "
          f"circular=(Sal={m2_cir['Sal']:.2f}, Str={m2_cir['Str']:.4f})")

    save_csv(os.path.join(output_dir, "stage1.csv"), z1)
    save_csv(os.path.join(output_dir, "stage2.csv"), z2)
    print(f"\nTotal time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
```
