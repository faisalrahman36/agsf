'''
Astronomy GMM Source Finder (AGSF)
Author: Syed Faisal ur Rahman
Version: 9.7 (Modular Toggles: Sidelobe Dynamic-Range Guard, dChi2-Gated Collinearity Merge, SNR Split Gate)
'''

import argparse
import numpy as np
import warnings
import csv
import gc
import json
import os
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord, match_coordinates_sky
from astropy.stats import SigmaClip
from astropy.visualization import ZScaleInterval, ImageNormalize
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import detect_sources, SourceCatalog
from scipy.ndimage import map_coordinates, binary_dilation
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture
from joblib import Parallel, delayed
import pandas as pd

warnings.filterwarnings('ignore')

DEFAULT_CONFIG = {
    "output_dir": "gmm_results",
    "save_plot": True,
    "mosaic": True,
    "tile_size": 2500,
    "padding": 100,
    "box_sizes": [50, 150, 400],
    "detection_sigma": 3.0,
    "peak_snr_sigma": 5.0,
    "min_pix": 12,
    "n_jobs": -1,
    "exclusion_radius": 5.0,
    "max_components": 4,
    "bic_split_threshold": 10.0,
    "resample_factor": 100,
    "min_samples": 500,
    "max_samples": 10000,
    "resolved_sigma_threshold": 2.5,
    "resolved_dchi2": 7.5,
    "image_domain_fit": True,
    "model_error_frac": 0.0,
    "map_size_prior_beams": 3.0,
    "fit_max_pixels": 40000,

    # --- OPTIONAL FEATURE TOGGLES ---
    "enable_curve_of_growth": True,
    "curve_of_growth_clamp": 0.9,
    "decouple_spatial_mask": True,
    "enable_purity_filter": True,
    "continuous_morphology": True,
    "iterative_deduplication": True,

    # --- ADDITIONAL INTERFEROMETRIC & DEBLENDING STEPS (Toggleable) ---
    # 1. Dynamic-Range Sidelobe Guard: suppresses radial UV-spoke artifacts around bright sources
    "enable_sidelobe_guard": True,
    "sidelobe_bright_snr": 300.0,
    "sidelobe_radius_beams": 15.0,
    "sidelobe_dr_floor": 0.004,

    # 2. Sub-Beam Collinearity Merge & Refit: prevents bright PSF over-splitting while preserving close pairs
    "enable_collinearity_merge": True,
    "min_comp_sep_beams": 0.35,
    "merge_dchi2_threshold": 9.0,

    # 3. Low-SNR Split Gate: prevents faint extended galaxies from fragmenting into point-source sub-components
    "enable_snr_split_gate": True,
    "split_min_peak_snr": 12.0,

    # --- SOURCE-LEVEL RECOMBINATION (Magliocchetti et al. 1998; see build_sources()) ---
    "make_sources": False,
    "link_theta0_arcsec": 100.0,
    "link_flux0_mjy": 100.0,
    "link_flux_to_mjy": 1000.0,
    "link_max_arcsec": 600.0,
    "link_max_passes": 20,
    "link_ratio_max": 4.0,
    "link_ratio_max_far": 1.5,
    "link_ratio_taper_frac": 0.3,
    "link_require_pa_check": True,
    "link_pa_tolerance_deg": 20.0,
    "link_pa_min_dcmaj_arcsec": 1.0
}

_GAUSS_AREA_K = np.pi / (4.0 * np.log(2.0))


def _island_seed(island_id):
    import zlib
    return zlib.crc32(str(island_id).encode('utf-8'))


def setup_environment(config_path, cli_no_mosaic):
    cfg = DEFAULT_CONFIG.copy()
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            cfg.update(json.load(f))
    if cli_no_mosaic:
        cfg['mosaic'] = False
    out_dir = cfg.get('output_dir', 'gmm_output')
    os.makedirs(out_dir, exist_ok=True)
    return cfg, out_dir


def get_beam_info(header, pixel_scale):
    try:
        bmaj = header['BMAJ']
        bmin = header['BMIN']
        bpa = header.get('BPA', 0.0)
        beam_area = _GAUSS_AREA_K * (bmaj / pixel_scale) * (bmin / pixel_scale)
        return bmaj, bmin, bpa, beam_area
    except KeyError:
        return 1.0 / 3600, 1.0 / 3600, 0.0, 1.0


def deconvolve(maj, min_ax, pa, bmaj, bmin, bpa):
    pa_rad = np.radians(pa)
    bpa_rad = np.radians(bpa)
    fwhm_to_sigma = 1.0 / 2.355

    def get_cov(m_val, min_v, p_v):
        sx = (m_val * fwhm_to_sigma) ** 2
        sy = (min_v * fwhm_to_sigma) ** 2
        cp = np.cos(p_v)
        sp = np.sin(p_v)
        R = np.array([[sp, cp], [-cp, sp]])
        return R.T @ np.diag([sx, sy]) @ R

    Cov_int = get_cov(maj, min_ax, pa_rad) - get_cov(bmaj, bmin, bpa_rad)
    evals, evecs = np.linalg.eigh(Cov_int)
    evals = np.clip(evals, 0.0, None)
    if np.all(evals <= 0):
        return 0.0, 0.0, 0.0

    order = evals.argsort()[::-1]
    dc_maj = np.sqrt(evals[order[0]]) * 2.355
    dc_min = np.sqrt(evals[order[1]]) * 2.355
    dc_pa = np.degrees(np.arctan2(evecs[0, order[0]], evecs[1, order[0]])) % 180
    return dc_maj, dc_min, dc_pa


def calculate_errors(fp, fi, maj, min_ax, pa, bmaj, bmin, snr):
    snr = max(snr, 0.1)
    tn2 = bmaj * bmin
    rho_sq = max((maj * min_ax / (4.0 * tn2)) * (1 + tn2 / maj ** 2) ** 1.5 * (1 + tn2 / min_ax ** 2) ** 1.5 * snr ** 2, 1.0)

    em = maj * np.sqrt(2.0 / rho_sq)
    en = min_ax * np.sqrt(2.0 / rho_sq)

    denom = maj ** 2 - min_ax ** 2
    if denom < 1e-10:
        epa = 90.0
    else:
        epa_rad = np.sqrt(4.0 / rho_sq) * (maj * min_ax / denom)
        epa = min(np.degrees(epa_rad), 90.0)

    pos_factor = np.sqrt(rho_sq * 8.0 * np.log(2.0))
    e_maj_axis = maj / pos_factor
    e_min_axis = min_ax / pos_factor

    pa_rad = np.radians(pa)
    era = np.sqrt((e_maj_axis * np.sin(pa_rad)) ** 2 + (e_min_axis * np.cos(pa_rad)) ** 2)
    edec = np.sqrt((e_maj_axis * np.cos(pa_rad)) ** 2 + (e_min_axis * np.sin(pa_rad)) ** 2)

    ep = fp * np.sqrt(2.0 / rho_sq + 0.01 ** 2)
    ei = fi * np.sqrt(2.0 / rho_sq + (em / maj) ** 2 + (en / min_ax) ** 2 + 0.01 ** 2)

    return ep, ei, em, en, epa, era, edec


# ======================================================================================
# EM refinement stage
# ======================================================================================
_FWHM2SIG = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

COMP_COLS = ['Island_id', 'RA', 'E_RA', 'DEC', 'E_DEC', 'Total_flux', 'E_Total_flux', 'Peak_flux', 'E_Peak_flux',
             'Maj', 'E_Maj', 'Min', 'E_Min', 'PA', 'E_PA', 'DC_Maj', 'DC_Min', 'DC_PA', 'RMS', 'S_Code',
             'Detection_Box', 'E_Isl_flux', 'Fit_mode']
ISL_COLS = ['Island_id', 'N_components', 'RA', 'E_RA', 'DEC', 'E_DEC', 'Total_flux', 'E_Total_flux', 'Peak_flux',
            'E_Peak_flux', 'Maj', 'Min', 'PA', 'Isl_rms', 'Detection_Box']
_COMP_DEFAULTS = {'Fit_mode': 'EM-moment'}


def _east_sign(wcs):
    try:
        return 1.0 if wcs.pixel_scale_matrix[0, 0] > 0 else -1.0
    except Exception:
        return -1.0


def _pa_from_cov(C, es):
    vals, vecs = np.linalg.eigh(C)
    v = vecs[:, np.argmax(vals)]
    return np.degrees(np.arctan2(es * v[0], v[1])) % 180.0


def _beam_cov_pix(bmaj, bmin, bpa, pix_scale, es):
    sa = bmaj / pix_scale * _FWHM2SIG
    sb = bmin / pix_scale * _FWHM2SIG
    th = np.radians(bpa)
    u = np.array([es * np.sin(th), np.cos(th)])
    v = np.array([-u[1], u[0]])
    return sa ** 2 * np.outer(u, u) + sb ** 2 * np.outer(v, v)


def _model_and_jac(th, Sb, detSb, X, Y, want_jac=True):
    K = th.shape[0]
    m = np.zeros(X.size)
    J = np.zeros((X.size, 6 * K)) if want_jac else None
    for k in range(K):
        x0, y0, s, l11, l21, l22 = th[k]
        C00 = Sb[0, 0] + l11 * l11
        C01 = Sb[0, 1] + l11 * l21
        C11 = Sb[1, 1] + l21 * l21 + l22 * l22
        det = C00 * C11 - C01 * C01
        i00, i01, i11 = C11 / det, -C01 / det, C00 / det
        dx, dy = X - x0, Y - y0
        wx, wy = i00 * dx + i01 * dy, i01 * dx + i11 * dy
        g = np.sqrt(detSb / det) * np.exp(-0.5 * (dx * wx + dy * wy))
        sg = s * g
        m += sg
        if want_jac:
            b = 6 * k
            J[:, b], J[:, b + 1], J[:, b + 2] = sg * wx, sg * wy, g
            for j, (d00, d01, d11) in enumerate(((2 * l11, l21, 0.0), (0.0, l11, 2 * l21), (0.0, 0.0, 2 * l22))):
                tr = i00 * d00 + 2 * i01 * d01 + i11 * d11
                J[:, b + 3 + j] = 0.5 * sg * (wx * wx * d00 + 2 * wx * wy * d01 + wy * wy * d11 - tr)
    return m, J


def _em_fit(th0, shape_free, X, Y, d, Sb, detSb, Nc, l_sigma, box, max_iter=400, tol=2e-3):
    K = th0.shape[0]
    th0 = th0.copy()
    th0[~shape_free, 3:] = 0.0
    W, H = box
    eigcap = (0.5 * max(W, H)) ** 2
    mu = th0[:, :2].copy()
    Sint = np.zeros((K, 2, 2))
    for k in range(K):
        l11, l21, l22 = th0[k, 3:]
        Sint[k] = [[l11 * l11, l11 * l21], [l11 * l21, l21 * l21 + l22 * l22]]
    C = Sb[None] + Sint
    A = th0[:, 2] * np.sqrt(detSb / np.linalg.det(C))
    n = X.size
    g = np.empty((n, K))
    ok = False
    for it in range(max_iter):
        Ci = np.linalg.inv(C)
        for k in range(K):
            dx, dy = X - mu[k, 0], Y - mu[k, 1]
            g[:, k] = np.exp(-0.5 * (Ci[k, 0, 0] * dx * dx + 2 * Ci[k, 0, 1] * dx * dy + Ci[k, 1, 1] * dy * dy))
        m = g * A
        M = np.maximum(m.sum(1), 1e-300)
        yh = m + (m / M[:, None]) * (d - M)[:, None]
        mu_old, A_old, C_old = mu.copy(), A.copy(), C.copy()
        for k in range(K):
            w = g[:, k] * yh[:, k]
            sw = w.sum()
            A[k] = max(w.sum() / max(np.sum(g[:, k] ** 2), 1e-300), 0.05)
            if sw <= 0:
                continue
            mu[k] = [np.sum(w * X) / sw, np.sum(w * Y) / sw]
            mu[k, 0] = min(max(mu[k, 0], -0.5), W - 0.5)
            mu[k, 1] = min(max(mu[k, 1], -0.5), H - 0.5)
            if shape_free[k]:
                dx, dy = X - mu[k, 0], Y - mu[k, 1]
                Cn = 2.0 * np.array([[np.sum(w * dx * dx), np.sum(w * dx * dy)],
                                     [np.sum(w * dx * dy), np.sum(w * dy * dy)]]) / sw
                ev, evec = np.linalg.eigh(Cn - Sb)
                Sint[k] = (evec * np.clip(ev, 0.0, eigcap)) @ evec.T
                C[k] = Sb + Sint[k]
        dmu = np.abs(mu - mu_old).max()
        dA = np.max(np.abs(A - A_old) / np.maximum(A, 1.0))
        dC = np.max(np.abs(C - C_old)) / max(np.abs(Sb).max(), 1e-12)
        if dmu < tol and dA < tol and dC < tol:
            ok = True
            break

    th = np.zeros((K, 6))
    for k in range(K):
        L = np.zeros((2, 2))
        if shape_free[k]:
            L = np.linalg.cholesky(Sint[k] + 1e-10 * np.eye(2))
        th[k] = [mu[k, 0], mu[k, 1], A[k] / np.sqrt(detSb / np.linalg.det(C[k])), L[0, 0], L[1, 0], L[1, 1]]
    free = np.concatenate([np.arange(6 * k, 6 * k + (6 if shape_free[k] else 3)) for k in range(K)])
    col = free % 6
    is_shape = col >= 3
    n_sh = int(is_shape.sum())
    sq = 1.0 / np.sqrt(Nc)
    mod, J = _model_and_jac(th, Sb, detSb, X, Y, True)
    P = np.zeros((n_sh, free.size))
    P[np.arange(n_sh), np.where(is_shape)[0]] = 1.0 / l_sigma
    z = th.ravel()[free]
    r = np.concatenate([(mod - d) * sq, z[is_shape] / l_sigma])
    return dict(th=th, free=free, shape_free=shape_free.copy(), J=np.vstack([J[:, free] * sq, P]), r=r,
                chi2=float(np.sum(r[:n] ** 2)), n_sh=n_sh, nd=n, ok=ok, sq=sq, n_iter=it + 1)


def _sandwich_cov(fit, ix, iy, shape2d, Sb, Nc):
    from scipy.signal import fftconvolve
    nd = fit['nd']
    Jd = fit['J'][:nd] / fit['sq']
    ev = np.linalg.eigvalsh(Sb)
    r = int(np.ceil(4.0 * np.sqrt(2.0 * ev.max())))
    ky, kx = np.mgrid[-r:r + 1, -r:r + 1]
    Ci = np.linalg.inv(2.0 * Sb)
    kern = np.exp(-0.5 * (Ci[0, 0] * kx * kx + 2 * Ci[0, 1] * kx * ky + Ci[1, 1] * ky * ky))
    RJ = np.empty_like(Jd)
    img = np.zeros(shape2d)
    for c in range(Jd.shape[1]):
        img[:] = 0.0
        img[iy, ix] = Jd[:, c]
        RJ[:, c] = fftconvolve(img, kern, mode='same')[iy, ix]
    G = Jd.T @ RJ
    A = fit['J'].T @ fit['J']
    Ai = np.linalg.pinv(A)
    return Ai @ (G / Nc ** 2) @ Ai


def _derive(r, Sb, es, pix_scale, sigma):
    x0, y0, s, l11, l21, l22 = r
    Si = np.array([[l11 * l11, l11 * l21], [l11 * l21, l21 * l21 + l22 * l22]])
    C = Sb + Si
    c = np.sqrt(np.linalg.det(Sb) / np.linalg.det(C))
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    evi = np.sort(np.clip(np.linalg.eigvalsh(Si), 0.0, None))[::-1]
    f = pix_scale / _FWHM2SIG
    return np.array([x0, y0, s * sigma, s * c * sigma, np.sqrt(ev[0]) * f, np.sqrt(ev[1]) * f,
                     _pa_from_cov(C, es), np.sqrt(evi[0]) * f, np.sqrt(evi[1]) * f, _pa_from_cov(Si, es)])


def _delta_errors(row, cov6, Sb, es, pix_scale, sigma):
    n_out = 10
    G = np.zeros((n_out, 6))
    for j in range(6):
        h = 1e-3 * max(abs(row[j]), 1.0)
        rp, rm = row.copy(), row.copy()
        rp[j] += h
        rm[j] -= h
        dv = _derive(rp, Sb, es, pix_scale, sigma) - _derive(rm, Sb, es, pix_scale, sigma)
        for q in (6, 9):
            dv[q] = (dv[q] + 90.0) % 180.0 - 90.0
        G[:, j] = dv / (2 * h)
    return np.sqrt(np.clip(np.einsum('ij,jk,ik->i', G, cov6, G), 0.0, None)), G


def _merge_closest_pair(th_arr):
    """Merges the two closest rows in th_arr by flux-weighted centroid and summed flux."""
    dists = np.hypot(th_arr[:, 0:1] - th_arr[:, 0:1].T, th_arr[:, 1:2] - th_arr[:, 1:2].T)
    np.fill_diagonal(dists, np.inf)
    i, j = np.unravel_index(np.argmin(dists), dists.shape)
    fi, fj = max(th_arr[i, 2], 1e-6), max(th_arr[j, 2], 1e-6)
    ftot = fi + fj
    merged = th_arr.copy()
    merged[i, 0] = (fi * th_arr[i, 0] + fj * th_arr[j, 0]) / ftot
    merged[i, 1] = (fi * th_arr[i, 1] + fj * th_arr[j, 1]) / ftot
    merged[i, 2] = th_arr[i, 2] + th_arr[j, 2]
    return np.delete(merged, j, axis=0), float(dists[i, j])


def _image_domain_fit(island_id, fit_in, rms, beam, pix_scale, config, gmms, k_bic, box_origin, wcs_fit):
    bmaj, bmin, bpa, beam_area = beam
    arr, own, off = fit_in['data'], fit_in['own'], fit_in['off']
    es = _east_sign(wcs_fit)
    m_it = int(config.get('fit_margin_pix', 8))
    region = binary_dilation(own, structure=np.ones((3, 3), bool), iterations=m_it) & np.isfinite(arr)
    iy, ix = np.nonzero(region)
    if ix.size < 12 or ix.size > config.get('fit_max_pixels', 40000) or k_bic not in gmms:
        return None
    X, Y = ix.astype(float), iy.astype(float)
    peak_n = float(np.nanmax(arr[iy, ix])) / rms
    rms_stat, rms = rms, rms * np.sqrt(1.0 + (config.get('model_error_frac', 0.0) * max(peak_n, 0.0)) ** 2)
    d = arr[iy, ix] / rms
    H, W = arr.shape
    box = (float(W), float(H))

    Sb = _beam_cov_pix(bmaj, bmin, bpa, pix_scale, es)
    detSb = float(np.linalg.det(Sb))
    omega_b = 2.0 * np.pi * np.sqrt(detSb)
    Nc = float(config.get('noise_corr_pix', omega_b))
    l_sigma = config.get('map_size_prior_beams', 3.0) * np.sqrt(np.linalg.eigvalsh(Sb).max())
    s_isl = max(float(np.sum(d[own[iy, ix]])) / omega_b, 1.0)
    floor = (0.1 * np.sqrt(np.linalg.eigvalsh(Sb).min())) ** 2

    K = k_bic
    g = gmms[K]
    th0 = np.zeros((K, 6))
    for k in range(K):
        Si = g.covariances_[k] - Sb
        w, v = np.linalg.eigh(Si)
        L = np.linalg.cholesky((v * np.clip(w, floor, None)) @ v.T)
        th0[k] = [g.means_[k][0] + off[0], g.means_[k][1] + off[1], max(g.weights_[k] * s_isl, 1.0),
                  L[0, 0], L[1, 0], L[1, 1]]

    use_collinearity_merge = config.get('enable_collinearity_merge', True)
    beam_fwhm_pix = np.sqrt(bmaj * bmin) / pix_scale
    min_sep_pix = config.get('min_comp_sep_beams', 0.35) * beam_fwhm_pix
    merge_dchi2_thr = config.get('merge_dchi2_threshold', 9.0)

    # Optional Step A1: pre-merge GMM seeds that are strictly co-located (< 0.5 * min_sep_pix)
    if use_collinearity_merge:
        while K > 1:
            dists = np.hypot(th0[:, 0:1] - th0[:, 0:1].T, th0[:, 1:2] - th0[:, 1:2].T)
            np.fill_diagonal(dists, np.inf)
            if dists.min() >= 0.5 * min_sep_pix:
                break
            th0, _ = _merge_closest_pair(th0)
            K -= 1

    try:
        fit = _em_fit(th0, np.ones(K, bool), X, Y, d, Sb, detSb, Nc, l_sigma, box)

        # Optional Step A2: dChi2-gated post-fit collinearity merge & refit
        if use_collinearity_merge:
            while K > 1:
                th_cur = fit['th']
                dists = np.hypot(th_cur[:, 0:1] - th_cur[:, 0:1].T, th_cur[:, 1:2] - th_cur[:, 1:2].T)
                np.fill_diagonal(dists, np.inf)
                if dists.min() >= min_sep_pix:
                    break
                th_merged, _ = _merge_closest_pair(th_cur)
                fit_merged = _em_fit(th_merged, np.ones(K - 1, bool), X, Y, d, Sb, detSb, Nc, l_sigma, box)
                # Only accept the merge if collapsing the pair does not significantly worsen chi2
                if (fit_merged['chi2'] - fit['chi2']) <= merge_dchi2_thr:
                    fit = fit_merged
                    K -= 1
                else:
                    break

        # Resolved vs unresolved likelihood-ratio test per component
        sfree = np.ones(K, bool)
        thr = config.get('resolved_dchi2', 7.5)
        for i in range(K):
            sf = np.ones(K, bool)
            sf[i] = False
            fp = _em_fit(fit['th'], sf, X, Y, d, Sb, detSb, Nc, l_sigma, box)
            sfree[i] = (fp['chi2'] - fit['chi2']) > thr
        if not sfree.all():
            fit = _em_fit(fit['th'], sfree, X, Y, d, Sb, detSb, Nc, l_sigma, box)
        cov = _sandwich_cov(fit, ix, iy, arr.shape, Sb, Nc)
    except Exception:
        return None

    th, free = fit['th'], fit['free']
    pos = [np.where((free // 6) == k)[0] for k in range(K)]
    keep, rows, errs = [], [], []
    for k in range(K):
        full = np.zeros((6, 6))
        idx = free[pos[k]] % 6
        full[np.ix_(idx, idx)] = cov[np.ix_(pos[k], pos[k])]
        v = _derive(th[k], Sb, es, pix_scale, rms)
        e, _ = _delta_errors(th[k], full, Sb, es, pix_scale, rms)
        if v[3] / rms < config.get('detection_sigma', 3.0) or v[2] <= 0:
            continue
        keep.append(k)
        rows.append(v)
        errs.append(e)
    if not keep:
        return []

    sidx = np.array([pos[k][np.where(free[pos[k]] % 6 == 2)[0][0]] for k in keep])
    one = np.ones(len(keep))
    e_tot = float(np.sqrt(max(one @ (cov[np.ix_(sidx, sidx)] * rms ** 2) @ one, 0.0)))
    n_kept = len(keep)

    comps = []
    for j, k in enumerate(keep):
        x, y, S, A, maj, mn, pa, dcm, dcn, dcp = rows[j]
        e = errs[j]
        e_maj, e_min, e_pa = e[4], e[5], e[6]
        e_A = e[3]
        if not sfree[k]:
            maj, mn, pa, dcm, dcn, dcp = bmaj, bmin, bpa, 0.0, 0.0, 0.0
            e_maj = e_min = e_pa = np.nan
            A, e_A = S, e[2]
        try:
            sky = wcs_fit.pixel_to_world(x, y)
        except Exception:
            continue
        comps.append({
            'Island_id': island_id, 'RA': sky.ra.deg, 'E_RA': e[0] * pix_scale, 'DEC': sky.dec.deg, 'E_DEC': e[1] * pix_scale,
            'Total_flux': S, 'E_Total_flux': e[2], 'Peak_flux': A, 'E_Peak_flux': e_A,
            'Maj': maj * 3600, 'E_Maj': e_maj * 3600, 'Min': mn * 3600, 'E_Min': e_min * 3600,
            'PA': pa, 'E_PA': e_pa, 'DC_Maj': dcm * 3600, 'DC_Min': dcn * 3600, 'DC_PA': dcp,
            'RMS': rms_stat, 'S_Code': 'S' if n_kept == 1 else 'C', 'Detection_Box': box_origin,
            'E_Isl_flux': e_tot, 'Fit_mode': 'EM-img',
        })
    return comps


def fit_island_worker(task):
    island_id = task['id']
    cutout = task['cutout']
    mask = task['mask']
    wcs_slice = task['wcs']
    beam = task['beam']
    pix_scale = task['pix_scale']
    config = task['config']
    box_origin = task.get('box_origin', 0)
    rms = task['rms']

    if rms == 0 or np.isnan(rms):
        return []

    valid_flux = (mask) & (~np.isnan(cutout))
    flux_vals = cutout[valid_flux]
    if len(flux_vals) < 5 or np.sum(flux_vals) <= 0:
        return []

    bmaj, bmin, bpa, beam_area = beam
    es = _east_sign(wcs_slice)
    island_flux_total = np.sum(flux_vals) / beam_area
    island_peak_snr = float(np.max(flux_vals)) / rms

    if config.get('decouple_spatial_mask', True):
        astrometry_mask = binary_dilation(mask, iterations=3)
        valid_spatial = astrometry_mask & (~np.isnan(cutout))
    else:
        valid_spatial = valid_flux

    y, x = np.indices(cutout.shape)
    spatial_vals = cutout[valid_spatial]
    X = np.vstack([x[valid_spatial], y[valid_spatial]]).T

    prob = np.clip(spatial_vals, 0, None)
    sum_prob = np.sum(prob)
    if sum_prob == 0:
        return []
    prob /= sum_prob

    n_samples = int(np.sum(flux_vals) * config.get('resample_factor', 100))
    n_samples = min(max(n_samples, config.get('min_samples', 500)), config.get('max_samples', 10000))

    try:
        X_resampled = X[np.random.default_rng(_island_seed(island_id)).choice(len(X), size=n_samples, p=prob)]
    except ValueError:
        return []

    best_bic = np.inf
    best_gmm = None
    gmms_all = {}
    bic_threshold = config.get('bic_split_threshold', 10.0)

    # Optional Step B: Low-SNR Split Gate
    if config.get('enable_snr_split_gate', True):
        split_min_snr = config.get('split_min_peak_snr', 12.0)
        eff_max_comp = 1 if island_peak_snr < split_min_snr else config['max_components']
    else:
        eff_max_comp = config['max_components']

    for n in range(1, eff_max_comp + 1):
        try:
            gmm = GaussianMixture(n_components=n, covariance_type='full',
                                  reg_covar=1e-6, random_state=42, n_init=3)
            gmm.fit(X_resampled)
            gmms_all[n] = gmm
            cur_bic = gmm.bic(X_resampled)

            if n == 1:
                best_bic = cur_bic
                best_gmm = gmm
            else:
                if cur_bic < best_bic - bic_threshold:
                    best_bic = cur_bic
                    best_gmm = gmm
        except Exception:
            continue

    if not best_gmm:
        return []

    fit_in = task.get('fit')
    if fit_in is not None and config.get('image_domain_fit', True):
        try:
            refined = _image_domain_fit(island_id, fit_in, rms, beam, pix_scale, config, gmms_all,
                                        best_gmm.n_components, box_origin, fit_in['wcs'])
        except Exception:
            refined = None
        if refined:
            return refined

    comps = []
    threshold_level = config.get('detection_sigma', 3.0) * rms

    for i in range(best_gmm.n_components):
        mx, my = best_gmm.means_[i]
        vals, vecs = np.linalg.eigh(best_gmm.covariances_[i])
        order = vals.argsort()[::-1]

        maj_deg = np.sqrt(vals[order[0]]) * 2.355 * pix_scale
        min_deg = np.sqrt(vals[order[1]]) * 2.355 * pix_scale
        pa = np.degrees(np.arctan2(es * vecs[0, order[0]], vecs[1, order[0]])) % 180
        cw = best_gmm.weights_[i]

        comp_peak_intensity = map_coordinates(cutout, [[my], [mx]], order=1)[0]

        if config.get('enable_purity_filter', True):
            if comp_peak_intensity < threshold_level:
                continue

        if config.get('enable_curve_of_growth', True):
            clamp = config.get('curve_of_growth_clamp', 0.9)
            if comp_peak_intensity > 0:
                ratio = min(threshold_level / comp_peak_intensity, clamp)
            else:
                ratio = clamp
            curve_of_growth_factor = 1.0 / (1.0 - ratio)
        else:
            curve_of_growth_factor = 1.0

        int_f = island_flux_total * cw * curve_of_growth_factor
        snr_est = int_f / rms if rms > 0 else 0.1

        if config.get('continuous_morphology', True):
            maj_deg = max(maj_deg, bmaj)
            min_deg = max(min_deg, bmin)
            dc_maj, dc_min, dc_pa = deconvolve(maj_deg, min_deg, pa, bmaj, bmin, bpa)
            g_area_pixels = _GAUSS_AREA_K * (maj_deg / pix_scale) * (min_deg / pix_scale)
            peak_f_comp = int_f * (beam_area / g_area_pixels)
        else:
            rho_sq_est = max((maj_deg * min_deg / (bmaj * bmin)) * (snr_est ** 2), 1.0)
            sigma_maj_est = maj_deg * np.sqrt(2.0 / rho_sq_est)
            resolved_sigma_threshold = config.get("resolved_sigma_threshold", 2.5)
            is_resolved_maj = maj_deg >= (bmaj + resolved_sigma_threshold * sigma_maj_est)

            if not is_resolved_maj or min_deg < bmin:
                maj_deg, min_deg, pa = bmaj, bmin, bpa
                dc_maj, dc_min, dc_pa = 0.0, 0.0, 0.0
                peak_f_comp = int_f
            else:
                dc_maj, dc_min, dc_pa = deconvolve(maj_deg, min_deg, pa, bmaj, bmin, bpa)
                g_area_pixels = _GAUSS_AREA_K * (maj_deg / pix_scale) * (min_deg / pix_scale)
                peak_f_comp = int_f * (beam_area / g_area_pixels)

        errs = calculate_errors(peak_f_comp, int_f, maj_deg, min_deg, pa, bmaj, bmin, peak_f_comp / rms if rms > 0 else 0.1)

        try:
            sky = wcs_slice.pixel_to_world(mx, my)
            comp_data = {
                'Island_id': island_id, 'RA': sky.ra.deg, 'E_RA': errs[5], 'DEC': sky.dec.deg, 'E_DEC': errs[6],
                'Total_flux': int_f, 'E_Total_flux': errs[1], 'Peak_flux': peak_f_comp, 'E_Peak_flux': errs[0],
                'Maj': maj_deg * 3600, 'E_Maj': errs[2] * 3600, 'Min': min_deg * 3600, 'E_Min': errs[3] * 3600,
                'PA': pa, 'E_PA': errs[4], 'DC_Maj': dc_maj * 3600, 'DC_Min': dc_min * 3600, 'DC_PA': dc_pa,
                'RMS': rms, 'S_Code': 'S' if best_gmm.n_components == 1 else 'C', 'Detection_Box': box_origin
            }
            comps.append(comp_data)
        except Exception:
            continue

    return comps


def generate_production_plot(data, wcs, components, output_path, pixel_scale):
    fig = plt.figure(figsize=(12, 10))
    ax = plt.subplot(projection=wcs)
    norm = ImageNormalize(data, interval=ZScaleInterval())
    ax.imshow(data, origin='lower', cmap='Greys', norm=norm)
    for c in components:
        sky = SkyCoord(c['RA'], c['DEC'], unit='deg')
        x_pix, y_pix = wcs.world_to_pixel(sky)
        e = Ellipse((x_pix, y_pix), width=(c['Min'] / 3600) / pixel_scale, height=(c['Maj'] / 3600) / pixel_scale,
                    angle=np.degrees(np.arctan2(np.cos(np.radians(c['PA'])), _east_sign(wcs) * np.sin(np.radians(c['PA'])))) - 90,
                    edgecolor='red', facecolor='none', lw=0.8)
        ax.add_patch(e)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def process_candidates(cands, beam, scale, config, f_isl, f_comp, group_id, append=False):
    if not cands:
        return []

    fit_tasks = [{'id': f"{group_id}_{i+1}", 'cutout': c['cutout'], 'mask': c['mask'], 'rms': c['rms'],
                  'wcs': c['wcs'], 'beam': beam, 'pix_scale': scale, 'config': config,
                  'box_origin': c['box'], 'fit': c.get('fit')} for i, c in enumerate(cands)]
    results = Parallel(n_jobs=config['n_jobs'])(delayed(fit_island_worker)(t) for t in fit_tasks)

    comps = []
    for sublist in results:
        comps.extend(sublist)
    comps = [{k: c.get(k, _COMP_DEFAULTS.get(k, np.nan)) for k in COMP_COLS} for c in comps]

    island_list = []
    for i, cand in enumerate(cands):
        uid = f"{group_id}_{i+1}"
        isl_comps = [c for c in comps if c['Island_id'] == uid]

        if not isl_comps:
            continue

        tot_f = sum([c['Total_flux'] for c in isl_comps])
        ra_avg = sum([c['RA'] * c['Total_flux'] for c in isl_comps]) / tot_f
        dec_avg = sum([c['DEC'] * c['Total_flux'] for c in isl_comps]) / tot_f
        e_ra = np.sqrt(sum([(c['E_RA'] * c['Total_flux']) ** 2 for c in isl_comps])) / tot_f
        e_dec = np.sqrt(sum([(c['E_DEC'] * c['Total_flux']) ** 2 for c in isl_comps])) / tot_f
        maj_v = cand['maj_sig'] if not np.isnan(cand['maj_sig']) else 0.0
        min_v = cand['min_sig'] if not np.isnan(cand['min_sig']) else 0.0
        pa_v = (90 - _east_sign(cand['wcs']) * (90 - np.degrees(cand['orient']))) % 180 if not np.isnan(cand['orient']) else 0.0

        island_list.append({
            'Island_id': uid, 'N_components': len(isl_comps), 'RA': ra_avg, 'E_RA': e_ra, 'DEC': dec_avg, 'E_DEC': e_dec,
            'Total_flux': tot_f, 'E_Total_flux': (isl_comps[0]['E_Isl_flux'] if np.isfinite(isl_comps[0]['E_Isl_flux'])
                                                  else np.sqrt(sum([c['E_Total_flux'] ** 2 for c in isl_comps]))),
            'Peak_flux': max([c['Peak_flux'] for c in isl_comps]), 'E_Peak_flux': max([c['E_Peak_flux'] for c in isl_comps]),
            'Maj': (maj_v * 2.355 * scale) * 3600, 'Min': (min_v * 2.355 * scale) * 3600, 'PA': pa_v,
            'Isl_rms': cand['rms'], 'Detection_Box': cand['box']
        })

    for f_path, data in [(f_isl, island_list), (f_comp, comps)]:
        if not data:
            continue
        mode = 'a' if append else 'w'
        write_header = not append or not os.path.exists(f_path) or os.path.getsize(f_path) == 0
        with open(f_path, mode, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            if write_header:
                writer.writeheader()
            writer.writerows(data)
    return comps


def apply_sidelobe_guard(candidates, beam_fwhm_pix, config):
    """
    Optional Step C: Dynamic-Range Sidelobe Guard.
    Suppresses radial UV-spoke and ring calibration artifacts surrounding high-SNR sources
    by requiring secondary detections within `sidelobe_radius_beams` to exceed a dynamic-range
    noise floor: sigma_eff = hypot(local_rms, sidelobe_dr_floor * bright_peak).
    """
    if not candidates or not config.get('enable_sidelobe_guard', True):
        return candidates

    bright_snr_thr = float(config.get('sidelobe_bright_snr', 300.0))
    rad_pix = float(config.get('sidelobe_radius_beams', 15.0)) * max(beam_fwhm_pix, 1.0)
    dr_floor = float(config.get('sidelobe_dr_floor', 0.004))
    peak_snr_req = float(config.get('peak_snr_sigma', 5.0))

    bright = [c for c in candidates if (c['peak'] / max(c['rms'], 1e-30)) >= bright_snr_thr]
    if not bright:
        return candidates

    b_xy = np.array([[b['cx'], b['cy']] for b in bright])
    b_peaks = np.array([b['peak'] for b in bright])
    tree = cKDTree(b_xy)

    kept = []
    for c in candidates:
        c_snr = c['peak'] / max(c['rms'], 1e-30)
        if c_snr >= bright_snr_thr:
            kept.append(c)
            continue

        idxs = tree.query_ball_point([c['cx'], c['cy']], r=rad_pix)
        if not idxs:
            kept.append(c)
            continue

        # Strongest bright source affecting this candidate
        max_b_peak = float(np.max(b_peaks[idxs]))
        eff_rms = np.hypot(c['rms'], dr_floor * max_b_peak)
        if c['peak'] >= peak_snr_req * eff_rms:
            kept.append(c)

    return kept


def detect_on_data(data, wcs, config, edge_info=None, beam_fwhm_pix=6.0):
    all_candidates = []
    h, w = data.shape
    nan_mask = np.isnan(data)

    for box in config['box_sizes']:
        try:
            bkg = Background2D(data, (box, box), filter_size=(3, 3), sigma_clip=SigmaClip(sigma=3.0),
                               bkg_estimator=MedianBackground(), coverage_mask=nan_mask, fill_value=0.0)
            sub = data - bkg.background
            rms = bkg.background_rms

            segm = detect_sources(sub, config['detection_sigma'] * rms, npixels=config['min_pix'], mask=nan_mask)
            if segm is None:
                continue

            cat = SourceCatalog(sub, segm, error=rms, wcs=wcs, mask=nan_mask)
            for s in cat:
                l_rms = rms[int(s.centroid[1]), int(s.centroid[0])]
                if s.max_value < (config['peak_snr_sigma'] * l_rms):
                    continue
                if edge_info:
                    il, ir, ib, it = edge_info
                    p = config['padding']
                    if (not il and s.centroid[0] < p) or (not ir and s.centroid[0] > w - p) or \
                       (not ib and s.centroid[1] < p) or (not it and s.centroid[1] > h - p):
                        continue
                fit_patch = None
                if config.get('image_domain_fit', True):
                    mg = int(config.get('fit_margin_pix', 8))
                    sl = s.slices
                    y0p, y1p = max(sl[0].start - mg, 0), min(sl[0].stop + mg, h)
                    x0p, x1p = max(sl[1].start - mg, 0), min(sl[1].stop + mg, w)
                    psl = (slice(y0p, y1p), slice(x0p, x1p))
                    lab = segm.data[psl]
                    own = lab == s.label
                    fdat = sub[psl].copy()
                    fdat[(lab != 0) & ~own] = np.nan
                    fit_patch = {'data': fdat, 'own': own, 'wcs': wcs.slice(psl),
                                 'off': (sl[1].start - x0p, sl[0].start - y0p)}
                all_candidates.append({
                    'cx': s.centroid[0], 'cy': s.centroid[1], 'flux': s.segment_flux, 'peak': s.max_value,
                    'maj_sig': getattr(s.semimajor_sigma, 'value', s.semimajor_sigma),
                    'min_sig': getattr(s.semiminor_sigma, 'value', s.semiminor_sigma),
                    'orient': getattr(s.orientation, 'value', s.orientation), 'cutout': sub[s.slices].copy(),
                    'mask': (segm.data[s.slices] == s.label), 'rms': l_rms, 'wcs': wcs.slice(s.slices),
                    'box': box, 'fit': fit_patch
                })
        except Exception as e:
            print(f"Background estimation failed for box {box}: {e}")
            continue

    if not all_candidates:
        return [], None
    all_candidates.sort(key=lambda x: x['flux'], reverse=True)
    unique_cands = []
    excl_sq = config['exclusion_radius'] ** 2
    while all_candidates:
        curr = all_candidates.pop(0)
        unique_cands.append(curr)
        all_candidates = [c for c in all_candidates if ((c['cx'] - curr['cx']) ** 2 + (c['cy'] - curr['cy']) ** 2) > excl_sq]

    # Apply optional dynamic-range sidelobe guard
    unique_cands = apply_sidelobe_guard(unique_cands, beam_fwhm_pix, config)
    return unique_cands, None


def run_mosaic(data, full_wcs, beam, scale, config, f_isl, f_comp, out_dir):
    ts = config['tile_size']
    pad = config['padding']
    h, w = data.shape
    all_comps = []
    beam_fwhm_pix = np.sqrt(beam[0] * beam[1]) / scale

    for f_path in [f_isl, f_comp]:
        if os.path.exists(f_path):
            os.remove(f_path)
    with open(f_isl, 'w', newline='') as f:
        csv.writer(f).writerow(ISL_COLS)
    with open(f_comp, 'w', newline='') as f:
        csv.writer(f).writerow(COMP_COLS)

    for y in range(0, h, ts):
        for x in range(0, w, ts):
            x0 = max(0, x - pad)
            x1 = min(w, x + ts + pad)
            y0 = max(0, y - pad)
            y1 = min(h, y + ts + pad)

            print(f"Processing Tile: T{x}_{y}...")
            edge_info = (x0 == 0, x1 == w, y0 == 0, y1 == h)
            cands, _ = detect_on_data(data[y0:y1, x0:x1], full_wcs[y0:y1, x0:x1], config, edge_info, beam_fwhm_pix)
            tc = process_candidates(cands, beam, scale, config, f_isl, f_comp, f"T{x}_{y}", append=True)
            if tc:
                all_comps.extend(tc)
            gc.collect()

    print("Mosaic Processing Complete.")
    if config['save_plot'] and all_comps and data.size < 8000 ** 2:
        generate_production_plot(data, full_wcs, all_comps, os.path.join(out_dir, "mosaic_overview.png"), scale)


# ======================================================================================
# Source-level catalogue: recombination of components into physical radio sources.
# ======================================================================================
SRC_COLS = ['Source_id', 'N_comp', 'RA', 'E_RA', 'DEC', 'E_DEC', 'Total_flux', 'E_Total_flux', 'Peak_flux',
            'LAS', 'Flux_ratio', 'Link_arcsec', 'Island_ids', 'Members']


def _sep_arcsec(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    a = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))) * 3600.0


def _bearing_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    dra = r2 - r1
    x = np.sin(dra) * np.cos(d2)
    y = np.cos(d1) * np.sin(d2) - np.sin(d1) * np.cos(d2) * np.cos(dra)
    return np.degrees(np.arctan2(x, y)) % 360.0


def _unit(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def _pa_angle_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def build_sources(df, cfg):
    th0 = cfg.get('link_theta0_arcsec', 100.0)
    f0 = cfg.get('link_flux0_mjy', 100.0)
    to_mjy = cfg.get('link_flux_to_mjy', 1000.0)
    ratio_max = cfg.get('link_ratio_max', 4.0)
    cap = cfg.get('link_max_arcsec', 600.0)
    link = lambda f_tot: np.minimum(th0 * np.sqrt(np.maximum(f_tot * to_mjy, 0.0) / f0), cap)

    ratio_max_far = cfg.get('link_ratio_max_far', 1.5)
    taper_frac = cfg.get('link_ratio_taper_frac', 0.3)

    def ratio_gate(sep, link_len):
        if link_len <= 0:
            return ratio_max
        x = np.clip((sep / link_len - taper_frac) / max(1.0 - taper_frac, 1e-6), 0.0, 1.0)
        return ratio_max * (1 - x) + ratio_max_far * x

    pa_check = cfg.get('link_require_pa_check', True)
    pa_tol = cfg.get('link_pa_tolerance_deg', 20.0)
    pa_min_dcmaj = cfg.get('link_pa_min_dcmaj_arcsec', 1.0)

    ra0, dec0 = df['RA'].values.astype(float), df['DEC'].values.astype(float)
    F0 = df['Total_flux'].values.astype(float)
    PA0 = df['PA'].values.astype(float) if 'PA' in df else np.full(len(df), np.nan)
    DCM0 = df['DC_Maj'].values.astype(float) if 'DC_Maj' in df else np.zeros(len(df))
    n0 = len(df)
    group = np.arange(n0)
    is_primitive = np.ones(n0, dtype=bool)

    for _ in range(int(cfg.get('link_max_passes', 20))):
        ids = np.unique(group)
        order = {g: k for k, g in enumerate(ids)}
        gi = np.array([order[g] for g in group])
        n = len(ids)
        F = np.bincount(gi, weights=F0, minlength=n)
        xyz = np.zeros((n, 3))
        np.add.at(xyz, gi, _unit(ra0, dec0))
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
        ra = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360.0
        dec = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))
        parent = np.arange(n)

        obj_primitive = np.zeros(n, dtype=bool)
        obj_pa = np.full(n, np.nan)
        obj_dcm = np.zeros(n)
        for k in range(n):
            members = np.where(gi == k)[0]
            if len(members) == 1 and is_primitive[members[0]]:
                obj_primitive[k] = True
                obj_pa[k] = PA0[members[0]]
                obj_dcm[k] = DCM0[members[0]]

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        rad = link(F * (1.0 + ratio_max))
        chord = 2 * np.sin(np.radians(rad / 3600.0) / 2)
        tree = cKDTree(xyz)
        nb = tree.query_ball_point(xyz, r=chord)
        merged = False
        for i in range(n):
            if F[i] <= 0:
                continue
            for j in nb[i]:
                if j <= i or F[j] <= 0:
                    continue
                sep = _sep_arcsec(ra[i], dec[i], ra[j], dec[j])
                link_len = link(F[i] + F[j])
                if sep > link_len:
                    continue

                q = F[i] / F[j]
                allowed_ratio = ratio_gate(sep, link_len)
                if not (1.0 / allowed_ratio <= q <= allowed_ratio):
                    continue

                if pa_check and obj_primitive[i] and obj_primitive[j]:
                    usable_i = np.isfinite(obj_pa[i]) and obj_dcm[i] >= pa_min_dcmaj
                    usable_j = np.isfinite(obj_pa[j]) and obj_dcm[j] >= pa_min_dcmaj
                    if usable_i or usable_j:
                        bearing = _bearing_deg(ra[i], dec[i], ra[j], dec[j]) % 180.0
                        ok = ((usable_i and _pa_angle_diff(bearing, obj_pa[i]) <= pa_tol) or
                              (usable_j and _pa_angle_diff(bearing, obj_pa[j]) <= pa_tol))
                        if not ok:
                            continue

                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
                    merged = True
        if not merged:
            break
        root = np.array([find(k) for k in range(n)])
        group = ids[root][gi]
        new_ids, new_counts = np.unique(group, return_counts=True)
        grown = set(new_ids[new_counts > 1])
        is_primitive = np.array([g not in grown for g in group])

    rows = []
    cnt = df.groupby('Island_id')['Island_id'].transform('size').values if 'Island_id' in df else None
    for sid, g in enumerate(np.unique(group)):
        m = np.where(group == g)[0]
        u = _unit(ra0[m], dec0[m]).mean(0)
        u /= np.linalg.norm(u)
        ra = float(np.degrees(np.arctan2(u[1], u[0])) % 360.0)
        dec = float(np.degrees(np.arcsin(np.clip(u[2], -1, 1))))
        S = float(F0[m].sum())
        e_ra = float(np.sqrt(np.sum(df['E_RA'].values[m] ** 2)) / len(m))
        e_dec = float(np.sqrt(np.sum(df['E_DEC'].values[m] ** 2)) / len(m))
        e_S = float(np.sqrt(np.sum(df['E_Total_flux'].values[m] ** 2)))
        if 'E_Isl_flux' in df and len(m) > 1 and df['Island_id'].values[m].tolist().count(df['Island_id'].values[m[0]]) == len(m) \
                and cnt[m[0]] == len(m) and np.isfinite(df['E_Isl_flux'].values[m[0]]):
            e_S = float(df['E_Isl_flux'].values[m[0]])
        las = 0.0
        if len(m) > 1:
            las = max(_sep_arcsec(ra0[a], dec0[a], ra0[b], dec0[b]) for a in m for b in m if a < b)
        fl = F0[m]
        rows.append({
            'Source_id': sid, 'N_comp': len(m), 'RA': ra, 'E_RA': e_ra, 'DEC': dec, 'E_DEC': e_dec,
            'Total_flux': S, 'E_Total_flux': e_S, 'Peak_flux': float(df['Peak_flux'].values[m].max()),
            'LAS': las, 'Flux_ratio': float(fl.max() / max(fl.min(), 1e-30)), 'Link_arcsec': float(link(S)),
            'Island_ids': ';'.join(sorted({str(x) for x in df['Island_id'].values[m]})),
            'Members': ';'.join(str(x) for x in m),
        })
    return pd.DataFrame(rows, columns=SRC_COLS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fits_file")
    p.add_argument("--prefix", default=None, help="Output file prefix (defaults to FITS filename)")
    p.add_argument("--config", default="config.json")
    p.add_argument("--no-mosaic", action="store_true")
    args = p.parse_args()

    if args.prefix is None:
        args.prefix = os.path.splitext(os.path.basename(args.fits_file))[0]

    cfg, out_dir = setup_environment(args.config, args.no_mosaic)

    hdul = fits.open(args.fits_file, memmap=True)
    header = hdul[0].header
    data = np.squeeze(hdul[0].data)
    wcs = WCS(header).celestial

    freq_hz = None
    for key in ['RESTFRQ', 'RESTFREQ', 'CRVAL3']:
        if key in header:
            freq_hz = header[key]
            break

    print("\n" + "=" * 50)
    print("--- METADATA & PROVENANCE CHECK ---")
    print(f"Filename: {args.fits_file}")
    if freq_hz:
        freq_mhz = freq_hz / 1e6
        print(f"Header Frequency Detected: {freq_mhz:.3f} MHz")
        if "3ghz" in args.fits_file.lower() and freq_mhz < 500:
            print("[!] CRITICAL WARNING: Filename implies 3 GHz but FITS header reports ~145 MHz!")
    else:
        print("[!] WARNING: Could not detect Rest Frequency in FITS header.")
    print("=" * 50 + "\n")

    if data.ndim > 2:
        data = data[0] if data.ndim == 3 else data[0, 0]

    try:
        from astropy.wcs.utils import proj_plane_pixel_scales
        pscale = float(proj_plane_pixel_scales(wcs)[1])
    except Exception:
        try:
            pscale = abs(wcs.wcs.cdelt[1])
        except AttributeError:
            pscale = abs(wcs.pixel_scale_matrix[1, 1])

    beam = get_beam_info(header, pscale)
    beam_fwhm_pix = np.sqrt(beam[0] * beam[1]) / pscale
    cfg.setdefault('fit_margin_pix', int(np.ceil(beam[0] / pscale)))

    f_isl = os.path.join(out_dir, f"{args.prefix}_islands.csv")
    f_comp = os.path.join(out_dir, f"{args.prefix}_components.csv")

    for f_path in [f_isl, f_comp]:
        if os.path.exists(f_path):
            os.remove(f_path)

    with open(f_isl, 'w', newline='') as f:
        csv.writer(f).writerow(ISL_COLS)
    with open(f_comp, 'w', newline='') as f:
        csv.writer(f).writerow(COMP_COLS)

    if cfg['mosaic']:
        run_mosaic(data, wcs, beam, pscale, cfg, f_isl, f_comp, out_dir)
    else:
        cands, _ = detect_on_data(data, wcs, cfg, beam_fwhm_pix=beam_fwhm_pix)
        tc = process_candidates(cands, beam, pscale, cfg, f_isl, f_comp, "FullFrame")
        if cfg['save_plot'] and tc:
            generate_production_plot(data, wcs, tc, os.path.join(out_dir, "full_frame_plot.png"), pscale)

    hdul.close()

    try:
        def global_deduplicate(file_path, exclusion_radius_arcsec, is_iterative):
            print(f"\n[+] Running {'iterative ' if is_iterative else ''}global cross-tile deduplication on {os.path.basename(file_path)}...")
            df = pd.read_csv(file_path)
            if len(df) < 2:
                return

            while True:
                initial_count = len(df)
                coords = SkyCoord(ra=df['RA'].values, dec=df['DEC'].values, unit='deg')
                idx, d2d, _ = match_coordinates_sky(coords, coords, nthneighbor=2)

                keep = np.ones(initial_count, dtype=bool)
                for j in np.where(d2d.arcsec < exclusion_radius_arcsec)[0]:
                    partner = idx[j]
                    # Never delete sibling components that belong to the same island
                    if 'Island_id' in df.columns and str(df['Island_id'].iloc[j]) == str(df['Island_id'].iloc[partner]):
                        continue
                    if keep[j] and keep[partner]:
                        if df['Peak_flux'].iloc[j] < df['Peak_flux'].iloc[partner]:
                            keep[j] = False
                        else:
                            keep[partner] = False

                df = df[keep].reset_index(drop=True)

                if not is_iterative or len(df) == initial_count:
                    break

            df.to_csv(file_path, index=False)
            print(f"[SUCCESS] Final deduplicated count: {len(df)}")

        if cfg.get('mosaic', True):
            dedup_radius_arcsec = cfg.get('global_dedup_radius_arcsec', cfg['exclusion_radius'] * pscale * 3600)
            iterative_dedup = cfg.get('iterative_deduplication', True)
            global_deduplicate(f_comp, dedup_radius_arcsec, iterative_dedup)
            global_deduplicate(f_isl, dedup_radius_arcsec, iterative_dedup)

        if cfg.get('make_sources', False):
            f_src = os.path.join(out_dir, f"{args.prefix}_sources.csv")
            dfc = pd.read_csv(f_comp)
            src = build_sources(dfc, cfg) if len(dfc) else pd.DataFrame(columns=SRC_COLS)
            src.to_csv(f_src, index=False)
            print(f"[+] Source catalogue: {len(dfc)} components -> {len(src)} sources "
                  f"({int((src['N_comp'] > 1).sum()) if len(src) else 0} multi-component) -> {os.path.basename(f_src)}")

    except ImportError:
        print("[!] Error: 'pandas' is not installed. Global deduplication skipped.")