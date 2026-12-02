'''
AGSF vs PyBDSF benchmark - please check config.json for the parameters used.

  python benchmark_test.py --fits sim_field_bc.fits --config config.json \
         --module gmm_source_finder --out bench_sim_field_bc_mag
'''
import os
import sys
import json
import time
import argparse
import subprocess
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.visualization import ZScaleInterval, ImageNormalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SNR_BINS = [(3, 5), (5, 10), (10, 30), (30, 100), (100, 1e9)]


# ------------------------------------------------------------------------------------------------
# arguments
# ------------------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="AGSF vs PyBDSF benchmark")
    p.add_argument("--fits", default="sim_field_bc.fits")
    p.add_argument("--config", default="config.json", help="AGSF config JSON (merged over DEFAULT_CONFIG)")
    p.add_argument("--module", default="gmm_source_finder", help="AGSF module name (without .py)")
    p.add_argument("--out", default=None, help="output directory (default: benchmark_<fits>_<module>)_make_source")
    p.add_argument("--mode", choices=["auto", "cli", "inprocess"], default="auto",
                   help="auto: CLI for modules that have build_sources, else in-process")
    p.add_argument("--force-sources", action="store_true", help="set make_sources=True in the AGSF config")
    p.add_argument("--match-radius", type=float, default=1.0, help="component match radius (arcsec)")
    p.add_argument("--src-match-radius", type=float, default=3.0, help="island/source match radius (arcsec)")
    p.add_argument("--reuse-pybdsf", action="store_true", help="reuse pybdsf_*.csv already in the output dir")
    p.add_argument("--skip-pybdsf", action="store_true", help="run AGSF only (truth comparison still possible)")
    p.add_argument("--truth-comp", default=None, help="CSV with RA, DEC, Total_flux of true COMPONENTS")
    p.add_argument("--truth-src", default=None, help="CSV with RA, DEC, Total_flux of true physical SOURCES")
    p.add_argument("--truth-radius", type=float, default=3.0, help="truth match radius (arcsec)")
    p.add_argument("--no-overlay", action="store_true")
    p.add_argument("--pybdsf-variants", nargs="+", default=list(PYBDSF_VARIANTS),
                   help="PyBDSF configurations to run (default: all)")
    p.add_argument("--pybdsf-primary", default="hard_matched",
                   help="variant used for the AGSF-vs-PyBDSF comparison plots (and copied to pybdsf_*.csv)")
    p.add_argument("--truth-csv", default=None,
                   help="simulation truth CSV (RA, DEC, flux_true_jy, snr_true, ...) -> truth_report_*.csv for AGSF + every PyBDSF variant")
    p.add_argument("--truth-match-radius", type=float, default=8.0, help="radius (arcsec) for --truth-csv matching")
    return p.parse_args()


# ------------------------------------------------------------------------------------------------
# 1. PyBDSF  (v9.3: several honest configurations, explicit thresholding, diagnostics)
# ------------------------------------------------------------------------------------------------
# Why this differs from v9.2:
#   * v9.2 never set `thresh`.  PyBDSF's default (thresh=None) switches to false-detection-rate (FDR)
#     thresholding on large images and then IGNORES thresh_pix.  Here thresh='hard' is always explicit,
#     so thresh_pix=5 / thresh_isl=3 really are the 5 sigma / 3 sigma used by AGSF.
#   * v9.2 passed adaptive_thresh=True.  adaptive_thresh is a SIGMA LEVEL (float) that only matters when
#     adaptive_rms_box=True; it is not a switch.  It is now only set together with adaptive_rms_box=True.
#   * AGSF takes the union of detections from three background boxes (50/150/400 px).  PyBDSF gets the
#     same opportunity in the 'hard_multibox' variant (union of three rms_box runs, de-duplicated with the
#     same exclusion radius), so neither code is handicapped.
#   * 'hard_const_rms' uses one global rms and zero mean: the natural choice for a flat simulated field.
#   * 'hard_noflag' switches off PyBDSF's post-fit Gaussian flagging, which can drop faint point sources.
# Option names are wrapped in try/except: a variant that this PyBDSF version rejects is reported, skipped.
_PB_COMMON = dict(thresh='hard', thresh_pix=5.0, thresh_isl=3.0, atrous_do=False, quiet=True)
PYBDSF_VARIANTS = {
    'hard_matched':   dict(rms_box=(150, 50), adaptive_rms_box=False),
    'hard_autobox':   dict(),                                           # PyBDSF's own default box
    'hard_const_rms': dict(rms_map=False, mean_map='zero'),
    'hard_noflag':    dict(rms_box=(150, 50), adaptive_rms_box=False,
                           flag_minsnr=0.0, flag_maxsize_bm=100.0, flag_minsize_bm=0.0),
    'hard_adaptive':  dict(rms_box=(150, 50), adaptive_rms_box=True, rms_box_bright=(40, 10),
                           adaptive_thresh=50.0),
    'hard_multibox':  None,                                             # union of three rms_box runs
}
MULTIBOX = [(50, 16), (150, 50), (400, 130)]       # AGSF box_sizes 50/150/400 with step ~ box/3


def _header_freq(fits_path):
    h = fits.getheader(fits_path)
    for k in ('RESTFRQ', 'RESTFREQ', 'CRVAL3'):
        if k in h:
            return float(h[k])
    return None


def _bdsf_once(fits_path, extra, gau_file, srl_file, label):
    import bdsf
    kw = dict(_PB_COMMON)
    kw.update(extra)
    t0 = time.time()
    try:
        img = bdsf.process_image(fits_path, **kw)
    except Exception as e:
        if 'requency' not in str(e):
            raise
        f = _header_freq(fits_path) or 1.4e9
        print(f"    [{label}] PyBDSF needed a frequency ({e}); retrying with frequency={f:.4g} Hz")
        img = bdsf.process_image(fits_path, frequency=f, **kw)
    img.write_catalog(outfile=gau_file, catalog_type='gaul', format='csv', clobber=True)
    img.write_catalog(outfile=srl_file, catalog_type='srl', format='csv', clobber=True)
    o = img.opts
    print(f"    [{label}] thresh={o.thresh} thresh_pix={o.thresh_pix} thresh_isl={o.thresh_isl} "
          f"rms_box={o.rms_box} adaptive_rms_box={o.adaptive_rms_box}  ->  islands={img.nisl}  "
          f"sources={img.nsrc}  gaussians={len(img.gaussians)}  ({time.time() - t0:.1f} s)")


def _pixel_scale_arcsec(fits_path):
    h = fits.getheader(fits_path)
    w = WCS(h).celestial
    return float(proj_plane_pixel_scales(w)[0]) * 3600.0


def _union_dedup(frames, radius_arcsec, dec0):
    """Union of catalogues; greedy by descending Total_flux, drop anything within radius of a kept row."""
    from scipy.spatial import cKDTree
    df = pd.concat(frames, ignore_index=True).sort_values('Total_flux', ascending=False).reset_index(drop=True)
    xy = np.c_[df['RA'].values * np.cos(np.radians(dec0)) * 3600.0, df['DEC'].values * 3600.0]
    tree = cKDTree(xy)
    dropped = np.zeros(len(df), bool)
    for i in range(len(df)):
        if dropped[i]:
            continue
        for j in tree.query_ball_point(xy[i], radius_arcsec):
            if j > i:
                dropped[j] = True
    return df[~dropped].reset_index(drop=True)


def run_pybdsf_variants(fits_path, out_dir, variants, reuse=False, union_radius_pix=5.0):
    """Returns {variant: (gaul_csv, srl_csv)}."""
    try:
        import bdsf  
    except ImportError as e:
        print(f"[!] PyBDSF is not importable ({e}); no PyBDSF catalogues produced.")
        return {}
    out = {}
    for v in variants:
        if v not in PYBDSF_VARIANTS:
            print(f"[!] unknown PyBDSF variant '{v}' (choose from {list(PYBDSF_VARIANTS)})")
            continue
        gau = os.path.join(out_dir, f"pybdsf_{v}_gaussians.csv")
        srl = os.path.join(out_dir, f"pybdsf_{v}_sources.csv")
        if reuse and os.path.exists(gau) and os.path.exists(srl):
            print(f">>> reusing PyBDSF variant {v}")
            out[v] = (gau, srl)
            continue
        print(f"\n>>> RUNNING PYBDSF variant '{v}' on {fits_path}")
        try:
            if v == 'hard_multibox':
                parts_g, parts_s = [], []
                for k, box in enumerate(MULTIBOX):
                    g_k = os.path.join(out_dir, f"_tmp_{v}_{k}_gaul.csv")
                    s_k = os.path.join(out_dir, f"_tmp_{v}_{k}_srl.csv")
                    _bdsf_once(fits_path, dict(rms_box=box, adaptive_rms_box=False), g_k, s_k, f"{v} box={box}")
                    parts_g.append(read_pybdsf(g_k))
                    parts_s.append(read_pybdsf(s_k))
                    os.remove(g_k)
                    os.remove(s_k)
                rad = union_radius_pix * _pixel_scale_arcsec(fits_path)
                dec0 = float(np.median(np.concatenate([p['DEC'].values for p in parts_s])))
                _union_dedup(parts_g, rad, dec0).to_csv(gau, index=False)
                su = _union_dedup(parts_s, rad, dec0)
                su.to_csv(srl, index=False)
                print(f"    [{v}] union -> {len(su)} sources (de-dup radius {rad:.1f} arcsec)")
            else:
                _bdsf_once(fits_path, PYBDSF_VARIANTS[v], gau, srl, v)
        except Exception as e:
            print(f"[!] PyBDSF variant '{v}' failed: {type(e).__name__}: {e}")
            continue
        out[v] = (gau, srl)
    return out


def read_pybdsf(path):
    with open(path, 'r') as f:
        header_row = 0
        for i, line in enumerate(f):
            if "Total_flux" in line:             # the real column-header line (comment lines never contain it)
                header_row = i
                break
    df = pd.read_csv(path, skiprows=header_row, skipinitialspace=True)
    df.columns = [c.strip().replace('#', '').strip() for c in df.columns]
    return df


# ------------------------------------------------------------------------------------------------
# 1b. Truth report: every catalogue scored with the SAME rules against the same truth file
# ------------------------------------------------------------------------------------------------
TRUTH_SNR_BINS = [(3, 4), (4, 5), (5, 7), (7, 10), (10, 20), (20, 50), (50, 1e9)]


def truth_report(truth_path, cats, radius_arcsec, out_dir):
    """cats: {name: DataFrame with RA, DEC, Total_flux}.  Truth CSV needs RA, DEC, flux_true_jy, snr_true
    (peak_flux_true_jy / Maj_true_arcsec / is_resolved_true are used if present).  One-to-nearest matching,
    identical for all catalogues; completeness is counted per TRUTH source (duplicates do not inflate it)."""
    from scipy.spatial import cKDTree
    t = pd.read_csv(truth_path)
    dec0 = float(t['DEC'].median())
    xy = lambda d: np.c_[d['RA'].values * np.cos(np.radians(dec0)) * 3600.0, d['DEC'].values * 3600.0]
    tree = cKDTree(xy(t))
    rows_all, rows_bin = [], []
    for name, c in cats.items():
        d, i = tree.query(xy(c))
        m = d < radius_arcsec
        hit = np.zeros(len(t), bool)
        hit[i[m]] = True
        nuniq = int(hit.sum())
        agg = pd.DataFrame({'ti': i[m], 'F': c['Total_flux'].values[m]}).groupby('ti')['F'].sum()
        fr = (agg / t['flux_true_jy'].reindex(agg.index)).values
        high = (t['snr_true'] >= 5)
        rows_all.append(dict(catalogue=name, rows=len(c), truth_recovered=nuniq, duplicates=int(m.sum()) - nuniq,
                             unmatched=int((~m).sum()), completeness=nuniq / len(t),
                             completeness_snr_ge5=float(hit[high.values].mean()),
                             completeness_snr_7_10=float(hit[((t['snr_true'] >= 7) & (t['snr_true'] < 10)).values].mean()),
                             flux_ratio_median=float(np.median(fr)),
                             pos_rms_arcsec=float(np.sqrt(np.mean(d[m] ** 2))),
                             total_flux_Jy=float(c['Total_flux'].sum())))
        for lo, hi in TRUTH_SNR_BINS:
            sel = ((t['snr_true'] >= lo) & (t['snr_true'] < hi)).values
            if not sel.any():
                continue
            ids = np.where(sel)[0]
            r = fr[np.isin(agg.index.values, ids)]
            rows_bin.append(dict(catalogue=name, snr_lo=lo, snr_hi=hi, n_truth=int(sel.sum()),
                                 completeness=float(hit[sel].mean()),
                                 flux_ratio_median=float(np.median(r)) if len(r) else np.nan,
                                 flux_ratio_robust_scatter=float(1.4826 * np.median(np.abs(r - np.median(r)))) if len(r) else np.nan))
    summ, bins = pd.DataFrame(rows_all), pd.DataFrame(rows_bin)
    summ.to_csv(os.path.join(out_dir, "truth_report_summary.csv"), index=False)
    bins.to_csv(os.path.join(out_dir, "truth_report_by_snr.csv"), index=False)
    pd.set_option('display.width', 220, 'display.max_columns', 30)
    print(f"\n=== TRUTH REPORT ({len(t)} truth sources, match radius {radius_arcsec} arcsec) ===")
    print(summ.round(3).to_string(index=False))
    print("\nCompleteness by true SNR:")
    print(bins.pivot(index=['snr_lo', 'snr_hi'], columns='catalogue', values='completeness').round(2).to_string())
    for _, r in summ.iterrows():                      # sanity: a true 5-sigma peak cut finds ~all 7-10 sigma point sources
        if r['completeness_snr_7_10'] < 0.9:
            print(f"[!] WARNING: '{r['catalogue']}' recovers only {r['completeness_snr_7_10']:.0%} of 7-10 sigma truth "
                  f"sources; a working 5-sigma detection should find >90%.  Check thresholding / rms map / flagging.")
    return summ, bins


# ------------------------------------------------------------------------------------------------
# 2. AGSF
# ------------------------------------------------------------------------------------------------
def _load_cfg(gmm_tool, config_file, out_dir, force_sources):
    cfg = gmm_tool.DEFAULT_CONFIG.copy()
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            cfg.update(json.load(f))
    else:
        print(f"[!] config file {config_file} not found -> using DEFAULT_CONFIG")
    cfg['output_dir'] = out_dir
    cfg['save_plot'] = False
    if force_sources:
        cfg['make_sources'] = True
    return cfg


def run_agsf(gmm_tool, fits_path, config_file, out_dir, mode, force_sources):
    """Returns dict(comp=, isl=, src=) of CSV paths (src None if not produced)."""
    cfg = _load_cfg(gmm_tool, config_file, out_dir, force_sources)
    has_src = hasattr(gmm_tool, 'build_sources')
    if mode == 'auto':
        mode = 'cli' if has_src else 'inprocess'
    print(f"\n>>> RUNNING AGSF ({gmm_tool.__name__}) on {fits_path}   [mode={mode}, make_sources="
          f"{cfg.get('make_sources', False) if has_src else 'n/a (module has no sources stage)'}]")
    t0 = time.time()
    f_isl = os.path.join(out_dir, "gmm_islands.csv")
    f_comp = os.path.join(out_dir, "gmm_components.csv")
    f_src = os.path.join(out_dir, "gmm_sources.csv")
    for f in (f_isl, f_comp, f_src):
        if os.path.exists(f):
            os.remove(f)

    if mode == 'cli':
        cfg_path = os.path.join(out_dir, "_bench_config.json")
        with open(cfg_path, 'w') as f:
            json.dump(cfg, f, indent=2)
        cmd = [sys.executable, gmm_tool.__file__, fits_path, "--prefix", "gmm", "--config", cfg_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        with open(os.path.join(out_dir, "agsf_run.log"), 'w') as f:
            f.write(r.stdout + "\n" + r.stderr)
        if r.returncode != 0:
            print(r.stdout[-1500:], r.stderr[-1500:])
            raise RuntimeError("AGSF CLI run failed (see agsf_run.log)")
        for line in r.stdout.splitlines():
            if line.startswith("[SUCCESS]") or line.startswith("[+] Source catalogue"):
                print("   ", line)
    else:
        hdul = fits.open(fits_path)
        header = hdul[0].header
        data = np.squeeze(hdul[0].data)
        wcs = WCS(header).celestial
        if data.ndim > 2:
            data = data[0] if data.ndim == 3 else data[0, 0]
        pscale = proj_plane_pixel_scales(wcs)[0]
        beam = gmm_tool.get_beam_info(header, pscale)
        if hasattr(gmm_tool, '_em_fit'):          # EM-refinement modules size the fit margin from the beam
            cfg.setdefault('fit_margin_pix', int(np.ceil(beam[0] / pscale)))
        if cfg.get('mosaic', True):
            gmm_tool.run_mosaic(data, wcs, beam, pscale, cfg, f_isl, f_comp, out_dir)
        else:
            cands, _ = gmm_tool.detect_on_data(data, wcs, cfg)
            gmm_tool.process_candidates(cands, beam, pscale, cfg, f_isl, f_comp, "FullFrame")
        hdul.close()
        print("    (in-process run: no global de-duplication, no source recombination)")
    print(f"AGSF finished in {time.time() - t0:.1f} s")
    return dict(comp=f_comp, isl=f_isl, src=f_src if os.path.exists(f_src) else None)


# ------------------------------------------------------------------------------------------------
# 3. matching and statistics
# ------------------------------------------------------------------------------------------------
def _sky(df):
    return SkyCoord(ra=df['RA'].values * u.deg, dec=df['DEC'].values * u.deg)


def mutual_match(cat, ref, radius_arcsec):
    """Mutual-nearest-neighbour match. Returns index arrays (i_cat, i_ref) and separations (arcsec)."""
    if len(cat) == 0 or len(ref) == 0:
        return np.array([], int), np.array([], int), np.array([])
    c, r = _sky(cat), _sky(ref)
    j, d, _ = c.match_to_catalog_sky(r)
    i_back, _, _ = r.match_to_catalog_sky(c)
    i = np.arange(len(cat))
    ok = (d.arcsec <= radius_arcsec) & (i_back[j] == i)
    return i[ok], j[ok], d.arcsec[ok]


def _mad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def ref_snr(ref, global_rms):
    peak = ref['Peak_flux'] if 'Peak_flux' in ref else ref['Total_flux']
    for c in ('Isl_rms', 'RMS'):
        if c in ref:
            rms = ref[c].values.astype(float)
            rms = np.where(np.isfinite(rms) & (rms > 0), rms, global_rms)
            return peak.values / rms
    return peak.values / global_rms


def compare(cat, ref, label, radius, global_rms, with_pulls=False):
    """Statistics of `cat` relative to `ref` (PyBDSF or truth), binned by reference S/N."""
    ic, ir, sep = mutual_match(cat, ref, radius)
    n_cat, n_ref, n_m = len(cat), len(ref), len(ic)
    out = dict(label=label, n_cat=n_cat, n_ref=n_ref, n_matched=n_m,
               completeness=n_m / max(n_ref, 1), reliability=n_m / max(n_cat, 1))
    print(f"\n--- {label}:  {n_cat} catalogue entries, {n_ref} reference, {n_m} matched "
          f"(completeness vs ref {100 * out['completeness']:.1f}%, reliability {100 * out['reliability']:.1f}%) ---")
    if n_m == 0:
        return out, pd.DataFrame(), None
    c, r = cat.iloc[ic].reset_index(drop=True), ref.iloc[ir].reset_index(drop=True)
    snr = ref_snr(r, global_rms)
    dec_r = np.radians(r['DEC'].values)
    dra = (c['RA'].values - r['RA'].values) * np.cos(dec_r) * 3600.0
    ddec = (c['DEC'].values - r['DEC'].values) * 3600.0
    m = pd.DataFrame(dict(snr=snr, dra=dra, ddec=ddec, sep=sep,
                          fratio=c['Total_flux'].values / r['Total_flux'].values,
                          ref_flux=r['Total_flux'].values, cat_flux=c['Total_flux'].values))
    if 'Peak_flux' in c and 'Peak_flux' in r:
        m['pratio'] = c['Peak_flux'].values / r['Peak_flux'].values
    if with_pulls:
        if 'E_Total_flux' in c:
            m['fpull'] = (c['Total_flux'].values - r['Total_flux'].values) / c['E_Total_flux'].values
        if 'E_RA' in c and 'E_DEC' in c:
            m['ppull_ra'] = dra / (c['E_RA'].values * 3600.0)
            m['ppull_dec'] = ddec / (c['E_DEC'].values * 3600.0)
    rows = []
    hdr = f"{'S/N':>10} {'n':>5} {'F ratio med':>12} {'F scat':>8} {'P ratio':>8} {'pos rms\"':>9} {'pos rob\"':>9}"
    if with_pulls:
        hdr += f" {'F pull':>7} {'pos pull':>9}"
    print(hdr)
    for lo, hi in SNR_BINS:
        s = m[(m.snr >= lo) & (m.snr < hi)]
        if len(s) < 3:
            continue
        row = dict(label=label, snr=f"{lo:g}-{'inf' if hi > 1e8 else format(hi, 'g')}", n=len(s),
                   fratio_med=np.median(s.fratio), fratio_scat=_mad(s.fratio),
                   pratio_med=np.median(s.pratio) if 'pratio' in s else np.nan,
                   pos_rms=np.sqrt(np.mean(s.dra ** 2 + s.ddec ** 2) / 2), pos_rob=_mad(np.r_[s.dra, s.ddec]))
        line = (f"{row['snr']:>10} {row['n']:>5} {row['fratio_med']:>12.3f} {row['fratio_scat']:>8.3f} "
                f"{row['pratio_med']:>8.3f} {row['pos_rms']:>9.3f} {row['pos_rob']:>9.3f}")
        if with_pulls and 'fpull' in s:
            row['fpull_mad'] = _mad(s.fpull)
            row['ppull_mad'] = _mad(np.r_[s.ppull_ra, s.ppull_dec]) if 'ppull_ra' in s else np.nan
            line += f" {row['fpull_mad']:>7.2f} {row['ppull_mad']:>9.2f}"
        print(line)
        rows.append(row)
    return out, pd.DataFrame(rows), m


def plot_comparison(m, label, ref_name, out_dir, fname):
    if m is None or len(m) == 0:
        return
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    x, y = m['ref_flux'], m['cat_flux']
    ok = (x > 0) & (y > 0)
    ax[0].scatter(x[ok], y[ok], s=9, alpha=0.5, c=np.log10(np.clip(m.snr[ok], 1, None)), cmap='viridis')
    lim = [x[ok].min(), x[ok].max()]
    ax[0].plot(lim, lim, 'r--')
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel(f'{ref_name} total flux (Jy)'); ax[0].set_ylabel('AGSF total flux (Jy)')
    ax[0].set_title(f'Flux recovery: {label}')
    ax[1].scatter(m.snr, m.fratio, s=9, alpha=0.5)
    ax[1].axhline(1, color='r', ls='--')
    edges = np.logspace(np.log10(max(m.snr.min(), 1)), np.log10(m.snr.max() + 1), 9)
    mid, med = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = m[(m.snr >= a) & (m.snr < b)]
        if len(s) >= 3:
            mid.append(np.sqrt(a * b)); med.append(np.median(s.fratio))
    ax[1].plot(mid, med, 'k-o', ms=4, label='binned median')
    ax[1].set_xscale('log'); ax[1].set_ylim(0.3, 2.0)
    ax[1].set_xlabel(f'{ref_name} peak S/N'); ax[1].set_ylabel(f'AGSF / {ref_name} total flux')
    ax[1].legend(); ax[1].set_title('Flux ratio vs S/N')
    sc = ax[2].scatter(m.dra, m.ddec, s=9, alpha=0.6, c=np.log10(np.clip(m.snr, 1, None)), cmap='viridis')
    ax[2].axhline(0, color='grey', lw=0.5); ax[2].axvline(0, color='grey', lw=0.5)
    lim = max(2.0, np.percentile(np.abs(np.r_[m.dra, m.ddec]), 98) * 1.3)
    ax[2].set_xlim(-lim, lim); ax[2].set_ylim(-lim, lim); ax[2].set_aspect('equal')
    ax[2].set_xlabel('dRA cos(dec) (arcsec)'); ax[2].set_ylabel('dDec (arcsec)')
    ax[2].set_title('Position offset (AGSF - ref)')
    plt.colorbar(sc, ax=ax[2], label='log10 S/N')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, fname), dpi=130)
    plt.close()


# ------------------------------------------------------------------------------------------------
# 4. overlay
# ------------------------------------------------------------------------------------------------
def _east_sign(wcs):
    try:
        return 1.0 if wcs.pixel_scale_matrix[0, 0] > 0 else -1.0
    except Exception:
        return -1.0


def plot_overlay(gmm, pyb, srcs, fits_path, out_dir, astro_pa):
    print("Generating overlay map...")
    with fits.open(fits_path) as hdul:
        data = np.squeeze(hdul[0].data)
        wcs = WCS(hdul[0].header).celestial
        if data.ndim > 2:
            data = data[0] if data.ndim == 3 else data[0, 0]
    deg_per_pix = proj_plane_pixel_scales(wcs)[0]
    es = _east_sign(wcs)

    def angle(pa):
        # Ellipse(width=minor, height=major, angle=a): the major axis lies at a+90 degrees from +x.
        # A position angle East of North puts it at atan2(cos PA, es*sin PA) from +x.
        return np.degrees(np.arctan2(np.cos(np.radians(pa)), es * np.sin(np.radians(pa)))) - 90.0

    fig = plt.figure(figsize=(12, 12))
    ax = plt.subplot(projection=wcs)
    ax.imshow(data, origin='lower', cmap='Greys', norm=ImageNormalize(data, interval=ZScaleInterval()))
    if pyb is not None:                              # PyBDSF: Maj/Min FWHM in degrees, PA East of North
        for _, row in pyb.iterrows():
            try:
                x, y = wcs.world_to_pixel_values(row['RA'], row['DEC'])
                ax.add_patch(Ellipse((x, y), width=row['Min'] / deg_per_pix, height=row['Maj'] / deg_per_pix,
                                     angle=angle(row['PA']), edgecolor='lime', facecolor='none', lw=1.0))
            except Exception:
                pass
    for _, row in gmm.iterrows():                    # AGSF: Maj/Min FWHM in arcsec
        try:
            x, y = wcs.world_to_pixel_values(row['RA'], row['DEC'])
            pa = row['PA'] if astro_pa else (-row['PA']) % 180.0      # pre-EM modules stored a mirrored PA
            ax.add_patch(Ellipse((x, y), width=(row['Min'] / 3600.0) / deg_per_pix,
                                 height=(row['Maj'] / 3600.0) / deg_per_pix, angle=angle(pa),
                                 edgecolor='red', facecolor='none', lw=1.0, linestyle='--'))
        except Exception:
            pass
    handles = [Line2D([0], [0], color='lime', lw=2), Line2D([0], [0], color='red', lw=2, ls='--')]
    names = ['PyBDSF (Gaussians)', 'AGSF (Components)']
    if srcs is not None and len(srcs):
        multi = srcs[srcs['N_comp'] > 1]
        for _, s in multi.iterrows():                # link each merged source to its member components
            sx, sy = wcs.world_to_pixel_values(s['RA'], s['DEC'])
            for mi in str(s['Members']).split(';'):
                try:
                    g = gmm.iloc[int(mi)]
                    gx, gy = wcs.world_to_pixel_values(g['RA'], g['DEC'])
                    ax.plot([sx, gx], [sy, gy], color='cyan', lw=0.8)
                except Exception:
                    pass
        if len(multi):
            xs, ys = wcs.world_to_pixel_values(multi['RA'].values, multi['DEC'].values)
            ax.scatter(xs, ys, marker='+', s=80, c='blue', lw=1.5)
            handles.append(Line2D([0], [0], color='cyan', marker='+', mfc='blue', mec='blue', lw=1))
            names.append(f'AGSF merged sources ({len(multi)})')
    ax.legend(handles, names)
    plt.savefig(os.path.join(out_dir, "overlay_map.png"), dpi=200)
    plt.close()

def _normalize_truth_cols(df):
    df = df.copy()
    if 'Total_flux' not in df.columns and 'flux_true_jy' in df.columns:
        df['Total_flux'] = df['flux_true_jy']
    if 'Peak_flux' not in df.columns and 'peak_flux_true_jy' in df.columns:
        df['Peak_flux'] = df['peak_flux_true_jy']
    return df

# ------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------
def main():
    a = parse_args()
    mod_tag = a.module.replace('gmm_source_finder_', '')
    out_dir = a.out or f"benchmark_{os.path.splitext(os.path.basename(a.fits))[0]}_{mod_tag}"
    os.makedirs(out_dir, exist_ok=True)
    print(a.fits, a.config, a.module, out_dir)

    gmm_tool = importlib.import_module(a.module)
    astro_pa = hasattr(gmm_tool, '_east_sign')

    gau_file = srl_file = None
    pb_runs = {}
    if not a.skip_pybdsf:
        pb_runs = run_pybdsf_variants(a.fits, out_dir, a.pybdsf_variants, a.reuse_pybdsf)
        prim = a.pybdsf_primary if a.pybdsf_primary in pb_runs else (next(iter(pb_runs)) if pb_runs else None)
        if prim:
            print(f"\nPrimary PyBDSF variant for comparisons: {prim}")
            gau_file, srl_file = pb_runs[prim]
            import shutil
            shutil.copy(gau_file, os.path.join(out_dir, "pybdsf_gaussians.csv"))
            shutil.copy(srl_file, os.path.join(out_dir, "pybdsf_sources.csv"))
    paths = run_agsf(gmm_tool, a.fits, a.config, out_dir, a.mode, a.force_sources)

    comp = pd.read_csv(paths['comp'])
    isl = pd.read_csv(paths['isl'])
    src = pd.read_csv(paths['src']) if paths['src'] else None
    pyb_g = read_pybdsf(gau_file) if gau_file else None
    pyb_s = read_pybdsf(srl_file) if srl_file else None

    # global noise estimate (robust) used only when a reference catalogue has no local rms column
    with fits.open(a.fits) as hdul:
        d = np.squeeze(hdul[0].data).astype(float)
        d = d[np.isfinite(d)]
    global_rms = 1.4826 * np.median(np.abs(d - np.median(d)))
    print(f"\nAGSF components: {len(comp)}   islands: {len(isl)}   sources: "
          f"{'n/a' if src is None else len(src)}   |   global rms ~ {global_rms:.3g}")
    if 'Fit_mode' in comp:
        print("Fit_mode counts:", comp['Fit_mode'].value_counts().to_dict())
    if src is not None and len(src):
        print(f"Source stage: {len(comp)} components -> {len(src)} sources "
              f"({int((src['N_comp'] > 1).sum())} multi-component, max N_comp {int(src['N_comp'].max())})")

    summary, tables = [], []

    def run_cmp(cat, ref, label, ref_name, radius, fname, pulls=False):
        o, t, m = compare(cat, ref, label, radius, global_rms, with_pulls=pulls)
        summary.append(o)
        if len(t):
            tables.append(t)
        plot_comparison(m, label, ref_name, out_dir, fname)

    if pyb_g is not None:
        run_cmp(comp, pyb_g, "AGSF components vs PyBDSF gaussians", "PyBDSF", a.match_radius, "cmp_components.png")
        run_cmp(isl, pyb_s, "AGSF islands vs PyBDSF sources", "PyBDSF", a.src_match_radius, "cmp_islands.png")
        if src is not None and len(src):
            run_cmp(src, pyb_s, "AGSF sources vs PyBDSF sources", "PyBDSF", a.src_match_radius, "cmp_sources.png")

    # --- optional truth comparisons: who is closer to the truth, AGSF or PyBDSF? ---
    for tpath, level in ((a.truth_comp, 'components'), (a.truth_src, 'sources')):
        if not tpath:
            continue
        truth = _normalize_truth_cols(pd.read_csv(tpath))
        if level == 'components':
            run_cmp(comp, truth, "TRUTH: AGSF components", "truth", a.truth_radius, "truth_agsf_components.png", True)
            if pyb_g is not None:
                run_cmp(pyb_g, truth, "TRUTH: PyBDSF gaussians", "truth", a.truth_radius, "truth_pybdsf_gaussians.png", True)
        else:
            if src is not None and len(src):
                run_cmp(src, truth, "TRUTH: AGSF sources", "truth", a.truth_radius, "truth_agsf_sources.png", True)
            run_cmp(isl, truth, "TRUTH: AGSF islands", "truth", a.truth_radius, "truth_agsf_islands.png", True)
            if pyb_s is not None:
                run_cmp(pyb_s, truth, "TRUTH: PyBDSF sources", "truth", a.truth_radius, "truth_pybdsf_sources.png", True)

    if a.truth_csv:
        cats = {'AGSF components': comp, 'AGSF islands': isl}
        if src is not None and len(src):
            cats['AGSF sources'] = src
        for v, (g_f, s_f) in pb_runs.items():
            cats[f'PyBDSF[{v}] sources'] = read_pybdsf(s_f)
            cats[f'PyBDSF[{v}] gaussians'] = read_pybdsf(g_f)
        truth_report(a.truth_csv, cats, a.truth_match_radius, out_dir)

    pd.DataFrame(summary).to_csv(os.path.join(out_dir, "benchmark_summary.csv"), index=False)
    if tables:
        pd.concat(tables).to_csv(os.path.join(out_dir, "benchmark_by_snr.csv"), index=False)
    if not a.no_overlay:
        plot_overlay(comp, pyb_g, src, a.fits, out_dir, astro_pa)
    print(f"\nWrote results to {out_dir}/  (benchmark_summary.csv, benchmark_by_snr.csv, plots)")


if __name__ == "__main__":
    main()
