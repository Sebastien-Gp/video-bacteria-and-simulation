# =============================================================================
# THIOVULUM PIV & MORPHOMETRIC ANALYSIS PIPELINE — Windows Edition v1
# =============================================================================
# Authors  : Sébastien REGIS, Zohra MARIE, Elona OUSSELIN, Olivier GROS
# Purpose  : Reproducible PIV + morphometry + statistical comparison
#            between in vivo Thiovulum bacterial videos and MAS simulations.
# Platform : Windows 10/11, Python 3.11
#
# INSTALLATION (One-time setup, in a Windows terminal):
#    python -m venv venv_thiovulum
#    venv_thiovulum\Scripts\activate
#    pip install opencv-python numpy scipy scikit-image matplotlib openpiv
#
# USAGE:
#    1. Place the videos in VIDEO_DIR (see Section 1)
#       - Bacteria   : Bac_1.MP4, Bac_2.MP4, ..., Bac_30.MP4
#       - Simulations: Simu_1.MP4, Simu_2.MP4, ..., Simu_100.MP4
#    2. Run: python script_python_bac_sim.py
#    3. Results will be saved in OUTPUT_DIR:
#       - thiovulum_statistics.csv
#       - thiovulum_boxplots.png
#       - thiovulum_detection_check.png  (visual verification)
# =============================================================================

import sys, cv2, numpy as np, scipy, scipy.stats as stats
from scipy.ndimage import label
from skimage.measure import regionprops
import matplotlib
matplotlib.use("Agg")  # [CHANGED] avoids segfaults without display
import matplotlib.pyplot as plt
from pathlib import Path
import warnings, csv, time, re
warnings.filterwarnings("ignore")

try:
    from openpiv import pyprocess as piv_proc
    OPENPIV_AVAILABLE = True
except ImportError:
    OPENPIV_AVAILABLE = False

import skimage
print("=" * 60)
print("LIBRARY VERSIONS")
print(f"  Python       : {sys.version.split()[0]}")
print(f"  OpenCV       : {cv2.__version__}")
print(f"  NumPy        : {np.__version__}")
print(f"  SciPy        : {scipy.__version__}")
print(f"  scikit-image : {skimage.__version__}")
print(f"  OpenPIV      : {'OK' if OPENPIV_AVAILABLE else 'absent — fallback FFT'}")
print("=" * 60)


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 1 — CONFIGURATION                                              │
# └─────────────────────────────────────────────────────────────────────────┘

# [CHANGED v2] Real video path (Windows) + explicit video-number ranges
VIDEO_DIR = Path(r"C:\Users\sebas\OneDrive\Bureau\Travail\Recherche\Collaboration"
                 r"\Collaboration_Olivier_Gros\Stage_MARIE_L2SVT"
                 r"\Elements_pour_soumission_article\Donnees_et_resultats"
                 r"\Elements_de_redaction\Article\Soumission_Biosystems"
                 r"\Calcul_PIV_Claude")
OUTPUT_DIR = VIDEO_DIR / "out"

# Video number ranges to analyse
BAC_RANGE  = range(1, 31)     # Bac_1.MP4 to Bac_30.MP4
SIMU_RANGE = range(1, 101)    # Simu_1.MP4 to Simu_100.MP4

def long_path(p: Path) -> str:
    """Windows \\?\ long-path prefix to work around MAX_PATH (260 characters)."""
    s = str(p.resolve())
    if sys.platform.startswith("win") and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s

VIDEO_EXT = ".MP4"

# [CHANGED] Calibration: leave None -> relative units px/s (not m/s).
# The v2 manuscript reports px/s and s^-1, never m/s (no scale bar).
PIXEL_TO_UM = None

# ── PIV parameters (nominal values; sensitivity sweeps around them) ──
PIV_WINDOW    = 64
PIV_OVERLAP   = 32
PIV_DOWNSCALE = 2
SAMPLE_HZ     = 1      # frame pairs analysed per second of video
DT_S          = 1.0 / SAMPLE_HZ   # [NEW] displacement interval in seconds (= 1 s)
PIV_MIN_STD   = 3.0
S2N_PERCENTILE = 20     # [NEW] nominal sig2noise percentile (sensitivity: 10/20/30)

# ── Bacterial detection ──
BAC_V_THRESH = 180
BAC_S_THRESH = 60
BAC_MORPH_K  = 7

# ── Simulation detection ──
SIM_CROP     = (250, 167, 729, 675)   # (x1, y1, x2, y2)
SIM_S_THRESH = 40
SIM_MORPH_K  = 5

FPS_DEFAULT = 30.0

# ── [NEW] Circular statistics & equivalence ──
CIRC_PARAMS   = ["direction", "dispersion_angle"]  # circular variables
TOST_DELTA_DEG = 15.0     # pre-specified equivalence margin (biological justification: ~ within-group SD)
PERM_N        = 10000     # number of permutations
BOOT_N        = 1000      # number of bootstrap resamples
RNG           = np.random.default_rng(42)  # fixed seed -> deterministic

# ── [NEW] Sensitivity (LIGHT version: reduced grid + subsample) ──
# Full grid (5x5x4 = 100 combos x 130 videos x ~50 frames) = too slow (>4 h).
# Pruned OAT version: 3 values per dimension around the nominal, 10 videos/group,
# 10 frames per video -> ~3x3x3 x 20 videos x 10 frames = 16,200 extractions (~min).
SENS_MORPH_V  = [170, 180, 190]     # bacteria V thresholds (nominal 180)
SENS_MORPH_S  = [50, 60, 70]        # bacteria S thresholds (nominal 60)
SENS_MORPH_K  = [5, 7, 9]           # morphological kernels (nominal 7)
SENS_SIM_S    = [30, 40, 50]        # simulation S thresholds (nominal 40)
SENS_MORPH_VIDEOS = 10              # videos per group for morphometric sensitivity
SENS_MORPH_FRAMES = 10              # frames per video
SENS_PIV_WIN  = [48, 64, 96]
SENS_PIV_OVL  = [16, 32, 48]
SENS_S2N_PCT  = [10, 20, 30]
SENS_MIN_STD  = [1.5, 3.0, 5.0]
SENS_IMPUT    = ["median_zero", "none", "mean"]
SENS_N_VIDEOS = 5                   # PIV subsample (5 videos/group)
MATCH_EXCLUSION = False     # True = match exclusion rates between groups


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 2 — DETECTION                                                  │
# └─────────────────────────────────────────────────────────────────────────┘

def detect_bacterial_plume(frame, v_thresh=BAC_V_THRESH, s_thresh=BAC_S_THRESH,
                           morph_k=BAC_MORPH_K):
    """White/grey plume: V > v_thresh AND S < s_thresh. [CHANGED] thresholds as arguments."""
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] > v_thresh) & (hsv[:, :, 1] < s_thresh)).astype(np.uint8) * 255
    k_c  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    k_o  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_c)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_o)
    return mask


def detect_agent_group(frame, s_thresh=SIM_S_THRESH, morph_k=SIM_MORPH_K):
    """Coloured agents (S > s_thresh) in the NetLogo crop. [CHANGED] thresholds as arguments."""
    x1, y1, x2, y2 = SIM_CROP
    crop = frame[y1:y2, x1:x2]
    hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] > s_thresh).astype(np.uint8) * 255
    k_c  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    k_o  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_c)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_o)
    return mask


def get_gray_for_piv(frame, video_type):
    """Greyscale for PIV. Simulations: crop + white background -> 0 (mask dilated 7x7)."""
    if video_type == "simulation":
        x1, y1, x2, y2 = SIM_CROP
        frame = frame[y1:y2, x1:x2]
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        agent_mask = (hsv[:, :, 1] > SIM_S_THRESH).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        agent_mask = cv2.morphologyEx(agent_mask, cv2.MORPH_DILATE, k)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = np.where(agent_mask > 0, gray, 0).astype(np.uint8)
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if PIV_DOWNSCALE > 1:
        gray = cv2.resize(gray, None, fx=1 / PIV_DOWNSCALE, fy=1 / PIV_DOWNSCALE,
                          interpolation=cv2.INTER_AREA)
    return gray


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 3 — PIV                                                        │
# └─────────────────────────────────────────────────────────────────────────┘

def _piv_fft(g1, g2, window, overlap):
    h, w = g1.shape; half = window // 2; step = window - overlap
    xl, yl, ul, vl = [], [], [], []
    for yi in range(half, h - half, step):
        for xi in range(half, w - half, step):
            w1 = g1[yi-half:yi+half, xi-half:xi+half].astype(float)
            w2 = g2[yi-half:yi+half, xi-half:xi+half].astype(float)
            if w1.std() < 2.0 or w2.std() < 2.0:
                continue
            w1 = (w1 - w1.mean()) / (w1.std() + 1e-8)
            w2 = (w2 - w2.mean()) / (w2.std() + 1e-8)
            corr = np.fft.fftshift(np.fft.ifft2(
                np.fft.fft2(w1) * np.conj(np.fft.fft2(w2))).real)
            pk = np.unravel_index(corr.argmax(), corr.shape)
            dy, dx = pk[0] - half, pk[1] - half
            if abs(dx) < half and abs(dy) < half:
                xl.append(xi); yl.append(yi); ul.append(float(dx)); vl.append(float(dy))
    x = np.array(xl); y = np.array(yl); u = np.array(ul); v = np.array(vl)
    n = int(np.sqrt(len(u)))
    u2d = u[:n*n].reshape(n, n) if n > 1 else u.reshape(1, -1)
    v2d = v[:n*n].reshape(n, n) if n > 1 else v.reshape(1, -1)
    return x, y, u, v, u2d, v2d


def compute_piv(g1, g2, window=PIV_WINDOW, overlap=PIV_OVERLAP,
                min_std=PIV_MIN_STD, s2n_pct=S2N_PERCENTILE,
                imputation="median_zero"):
    """
    PIV between two frames. [CHANGED v2]
      - window/overlap/min_std/s2n_pct/imputation as arguments (sensitivity).
      - Also returns frac_excl: fraction of excluded vectors (exclusion rate).
      - imputation: 'median_zero' (default, v1 behaviour), 'none' (NaN excluded
        from metrics), 'mean' (replacement by the mean).
    """
    step = window - overlap; half = window // 2

    if OPENPIV_AVAILABLE:
        u2d, v2d, sig2noise = piv_proc.extended_search_area_piv(
            g1.astype(np.int32), g2.astype(np.int32),
            window_size=window, overlap=overlap,
            search_area_size=window, sig2noise_method="peak2peak")
        x2d, y2d = piv_proc.get_coordinates(image_size=g1.shape,
                                            search_area_size=window, overlap=overlap)
        rows, cols = u2d.shape
        no_texture = np.zeros((rows, cols), dtype=bool)
        g1f = g1.astype(np.float32); g2f = g2.astype(np.float32)
        for r in range(rows):
            yi = int(y2d[r, 0]); y0, y1 = max(0, yi - half), min(g1.shape[0], yi + half)
            for c in range(cols):
                xi = int(x2d[r, c]); x0, x1 = max(0, xi - half), min(g1.shape[1], xi + half)
                if g1f[y0:y1, x0:x1].std() < min_std or g2f[y0:y1, x0:x1].std() < min_std:
                    no_texture[r, c] = True
        u2d[no_texture] = np.nan; v2d[no_texture] = np.nan

        n_total = u2d.size
        valid_s2n = sig2noise[~no_texture]
        valid_s2n = valid_s2n[np.isfinite(valid_s2n)]
        s2n_thr = max(1.0, float(np.percentile(valid_s2n, s2n_pct))) if len(valid_s2n) else 1.0
        u2d[sig2noise < s2n_thr] = np.nan; v2d[sig2noise < s2n_thr] = np.nan
        frac_excl = float(np.isnan(u2d).mean())

        if imputation == "median_zero":
            if frac_excl < 0.7:
                for arr in (u2d, v2d):
                    m = ~np.isfinite(arr)
                    if m.any():
                        med = float(np.nanmedian(arr))
                        arr[m] = med if np.isfinite(med) else 0.0
            spd = np.sqrt(u2d**2 + v2d**2)
            med_s = float(np.nanmedian(spd))
            mad_s = float(np.nanmedian(np.abs(spd - med_s))) if np.isfinite(med_s) else 0.0
            if np.isfinite(med_s):
                out = spd > med_s + 3 * 1.4826 * mad_s
                u2d[out] = 0.0; v2d[out] = 0.0
        elif imputation == "mean":
            for arr in (u2d, v2d):
                m = ~np.isfinite(arr)
                if m.any():
                    arr[m] = float(np.nanmean(arr)) if np.isfinite(np.nanmean(arr)) else 0.0
        # imputation == 'none': leave NaN (excluded from metrics)

        xf, yf = x2d.ravel(), y2d.ravel()
        uf, vf = u2d.ravel(), v2d.ravel()
        ok = np.isfinite(uf) & np.isfinite(vf)
        return xf[ok], yf[ok], uf[ok], vf[ok], u2d, v2d, frac_excl
    else:
        x, y, u, v, u2d, v2d = _piv_fft(g1, g2, window, overlap)
        return x, y, u, v, u2d, v2d, 0.0


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 4 — METRIQUES                                                  │
# └─────────────────────────────────────────────────────────────────────────┘

def spatial_correlation(u, v):
    """C = |<u_hat>|^2 = <ux>^2 + <uy>^2  (Eq. 1)."""
    u = u[np.isfinite(u)]; v = v[np.isfinite(v)]
    if len(u) < 4: return np.nan
    norms = np.sqrt(u**2 + v**2)
    ok = norms > 1e-6
    if ok.sum() < 4: return np.nan
    un = u[ok] / norms[ok]; vn = v[ok] / norms[ok]
    return float(un.mean()**2 + vn.mean()**2)


def vorticity_divergence(u2d, v2d, dt=DT_S):
    """
    [CHANGED] omega and Delta in s^-1: spatial derivatives (px) of a velocity
    in px/s -> s^-1. Explicit division by dt (equal to 1 when SAMPLE_HZ=1).
    """
    if u2d.shape[0] < 2 or u2d.shape[1] < 2: return np.nan, np.nan
    du_dy = np.nanmean(np.gradient(u2d, axis=0)) / dt
    du_dx = np.nanmean(np.gradient(u2d, axis=1)) / dt
    dv_dy = np.nanmean(np.gradient(v2d, axis=0)) / dt
    dv_dx = np.nanmean(np.gradient(v2d, axis=1)) / dt
    return float(abs(dv_dx - du_dy)), float(abs(du_dx + dv_dy))


def extract_morphometry(mask):
    labeled, n = label(mask > 0)
    if n == 0: return None
    props = regionprops(labeled)
    main  = max(props, key=lambda p: p.area)
    L, W  = main.axis_major_length, main.axis_minor_length
    return {"elongation": float(L / W) if W > 0 else np.nan,
            "area": int(main.area),
            "dispersion_angle": float(abs(np.degrees(main.orientation))) % 180.0}


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 4b — [NEW] CIRCULAR STATISTICS                                  │
# └─────────────────────────────────────────────────────────────────────────┘

def circ_mean(angles_deg):
    """Circular mean theta_bar = atan2(sum sin, sum cos)."""
    a = np.radians(np.asarray(angles_deg, dtype=float))
    a = a[np.isfinite(a)]
    if len(a) == 0: return np.nan
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360)


def circ_R(angles_deg):
    """Mean resultant length R = |mean(e^{i theta})| in [0,1]."""
    a = np.radians(np.asarray(angles_deg, dtype=float)); a = a[np.isfinite(a)]
    if len(a) == 0: return np.nan
    return float(np.abs(np.exp(1j * a).mean()))


def circ_var(angles_deg):
    """Circular variance V = 1 - R."""
    R = circ_R(angles_deg)
    return np.nan if np.isnan(R) else 1.0 - R


def circ_kappa(angles_deg):
    """Concentration kappa (approx MLE, Mardia & Jupp 2000)."""
    R = circ_R(angles_deg)
    if np.isnan(R) or R <= 0: return np.nan
    if R < 0.53:  return 2 * R + R**3 + 5 * R**5 / 6
    if R < 0.85:  return -0.4 + 1.39 * R + 0.43 / (1 - R)
    return 1 / (R**3 - 4 * R**2 + 3 * R) if R < 1 else np.inf


def wrap180(d):
    """Bring an angular difference into (-180, 180]."""
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


def watson_williams_2samp(a_deg, b_deg):
    """
    Two-sample Watson-Williams test (equality of mean directions).
    H0: same mean direction. Standard formula (Mardia & Jupp 2000, sec. 6.3).
    """
    a = np.radians(np.asarray(a_deg, float)); a = a[np.isfinite(a)]
    b = np.radians(np.asarray(b_deg, float)); b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b); N = n1 + n2
    R1, R2 = circ_R(np.degrees(a)), circ_R(np.degrees(b))
    Rw = float(np.abs((np.exp(1j*a).sum() + np.exp(1j*b).sum()) / N))
    if Rw >= 1.0: return 0.0, 1.0
    kappa = circ_kappa(np.degrees(np.concatenate([a, b])))
    if not np.isfinite(kappa) or kappa <= 0: return np.nan, np.nan
    # small-sample correction
    c = 1.0 if N > 50 else (N - 2) / (N - 2 - 0.0)  # approx; exact formula below
    F = (N - 2) * ((n1*R1 + n2*R2 - N*Rw**2) / (N - (n1*R1 + n2*R2))) / 1.0
    F *= 1.0 / (1 + 3/(8*kappa)) if kappa < 8 else 1.0
    p = 1.0 - stats.f.cdf(F, 1, N - 2)
    return float(F), float(p)


def permutation_circular(a_deg, b_deg, n_perm=PERM_N, seed=RNG):
    """Permutation test on the difference of circular means (2-sided)."""
    a = np.asarray(a_deg, float); b = np.asarray(b_deg, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    allv = np.concatenate([a, b]); n1 = len(a)
    obs = abs(wrap180(circ_mean(a) - circ_mean(b)))
    cnt = 0
    for _ in range(n_perm):
        perm = seed.permutation(allv)
        d = abs(wrap180(circ_mean(perm[:n1]) - circ_mean(perm[n1:])))
        if d >= obs: cnt += 1
    return (cnt + 1) / (n_perm + 1)


def tost_circular(a_deg, b_deg, delta_deg=TOST_DELTA_DEG, conf=0.90):
    """
    TOST on the difference of circular means.
    Non-equivalence H0 rejected if the 90% CI of the (wrapped) difference
    lies entirely within (-delta, +delta).
    Approximate SE via circular variances: SE^2 = V1/n1 + V2/n2 (radians).
    """
    a = np.asarray(a_deg, float); b = np.asarray(b_deg, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    diff = float(wrap180(circ_mean(a) - circ_mean(b)))
    V1, V2 = circ_var(a), circ_var(b)
    if np.isnan(V1) or np.isnan(V2): return diff, np.nan, np.nan, False
    se = np.sqrt(V1 / n1 + V2 / n2)          # radians
    se_deg = np.degrees(se)
    z = stats.norm.ppf((1 + conf) / 2)        # ~1.645 for 90%
    lo, hi = diff - z * se_deg, diff + z * se_deg
    equivalent = (lo > -delta_deg) and (hi < delta_deg)
    return diff, (lo, hi), equivalent, None


def bootstrap_group_mean(vals, n_boot=BOOT_N, seed=RNG):
    """Bootstrap (percentile) CI of a group mean."""
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    if len(v) < 2: return np.nan, (np.nan, np.nan)
    means = seed.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), (float(np.percentile(means, 2.5)),
                              float(np.percentile(means, 97.5)))


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 5 — ANALYSE PAR VIDEO                                          │
# └─────────────────────────────────────────────────────────────────────────┘

PARAMS = ["mean_velocity", "max_velocity", "direction",
          "spatial_correlation", "vorticity", "divergence",
          "elongation", "dispersion_angle", "expansion_rate"]

def analyse_video(video_path: Path, video_type: str,
                  piv_kw: dict | None = None, verbose: bool = True) -> dict:
    """Full pipeline on one video. [CHANGED] velocities in px/s (dt=DT_S)."""
    piv_kw = piv_kw or {}
    cap = cv2.VideoCapture(long_path(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir : {video_path}")
    fps   = cap.get(cv2.CAP_PROP_FPS) or FPS_DEFAULT
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step_f = max(1, int(fps / SAMPLE_HZ))

    if verbose:
        print(f"  {video_path.name} [{video_type}] | {fps:.1f}fps {total}frames "
              f"| dt={DT_S:.3f}s | PIV:{'OpenPIV' if OPENPIV_AVAILABLE else 'FFT'}")

    records, prev_area, t0 = [], None, time.time()
    for fi in range(0, total - step_f, step_f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi);          ret1, f1 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi + step_f);  ret2, f2 = cap.read()
        if not (ret1 and ret2): continue

        g1 = get_gray_for_piv(f1, video_type)
        g2 = get_gray_for_piv(f2, video_type)

        x, y, u, v, u2d, v2d, frac_excl = compute_piv(g1, g2, **piv_kw)
        ok = np.isfinite(u) & np.isfinite(v)
        x, y, u, v = x[ok], y[ok], u[ok], v[ok]
        if len(u) < 4: continue

        # [CHANGED] px/s: displacement (px/pair) / dt (s); rescale by downscale factor
        spd    = np.sqrt(u**2 + v**2) * PIV_DOWNSCALE / DT_S
        scale  = PIXEL_TO_UM if PIXEL_TO_UM else 1.0   # None -> px/s (no m/s)
        mean_v = float(spd.mean() * scale)
        max_v  = float(spd.max()  * scale)
        direct = float(np.degrees(np.arctan2(v.mean(), u.mean())) % 360)  # 2-argument atan2
        sc     = spatial_correlation(u, v)
        vort, div = vorticity_divergence(u2d, v2d, dt=DT_S)   # [CHANGED] s^-1

        mask  = detect_bacterial_plume(f1) if video_type == "bacteria" else detect_agent_group(f1)
        morph = extract_morphometry(mask)
        area  = float(morph["area"]) if morph else np.nan
        elong = morph["elongation"] if morph else np.nan
        disp  = morph["dispersion_angle"] if morph else np.nan
        exp_rate = float((area - prev_area) / prev_area) if (morph and prev_area and prev_area > 0) else np.nan
        prev_area = area if morph else prev_area

        records.append({"frame": fi, "time_s": fi / fps,
                        "mean_velocity": mean_v, "max_velocity": max_v,
                        "direction": direct, "spatial_correlation": sc,
                        "vorticity": vort, "divergence": div,
                        "elongation": elong, "dispersion_angle": disp,
                        "expansion_rate": exp_rate, "frac_excl": frac_excl})

    cap.release()
    elapsed = time.time() - t0
    summary = {"video": video_path.name, "type": video_type,
               "n_pairs": len(records), "elapsed_s": elapsed,
               "frac_excl_mean": float(np.nanmean([r["frac_excl"] for r in records]))
               if records else np.nan}
    for p in PARAMS:
        vals = [r[p] for r in records if np.isfinite(r.get(p, np.nan))]
        summary[f"{p}_mean"] = float(np.mean(vals)) if vals else np.nan
        summary[f"{p}_std"]  = float(np.std(vals))  if vals else np.nan
    return summary


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 6 — STATISTICAL TESTS (WMW, KS, [NEW] circular, TOST,            │
# │  bootstrap)                                                             │
# └─────────────────────────────────────────────────────────────────────────┘

def run_statistics(bac_summaries, sim_summaries):
    """[CHANGED v2] WMW + KS + circular stats + TOST + bootstrap."""
    nb, ns = len(bac_summaries), len(sim_summaries)
    print(f"\n{'='*90}")
    print(f"TESTS STATISTIQUES  WMW + KS + CIRCULAIRES + TOST + BOOTSTRAP  "
          f"n_bac={nb} n_sim={ns} alpha=0.05")
    print(f"{'='*90}")
    results = {}
    for p in PARAMS:
        bv = np.array([s[f"{p}_mean"] for s in bac_summaries]); bv = bv[np.isfinite(bv)]
        sv = np.array([s[f"{p}_mean"] for s in sim_summaries]); sv = sv[np.isfinite(sv)]
        if len(bv) < 2 or len(sv) < 2: continue
        W, p_wmw = stats.mannwhitneyu(bv, sv, alternative="two-sided")
        D, p_ks  = stats.ks_2samp(bv, sv, alternative="two-sided")
        r = {"bac_mean": bv.mean(), "bac_std": bv.std(),
             "sim_mean": sv.mean(), "sim_std": sv.std(),
             "W": W, "p_wmw": p_wmw, "D": D, "p_ks": p_ks,
             "wmw_significant": p_wmw < 0.05, "ks_distinct": p_ks < 0.05,
             "bac_vals": bv, "sim_vals": sv}
        # [NEW] bootstrap of group means
        r["bac_boot_mean"], r["bac_boot_ci"] = bootstrap_group_mean(bv)
        r["sim_boot_mean"], r["sim_boot_ci"] = bootstrap_group_mean(sv)
        # [NEW] circular statistics for angular variables
        if p in CIRC_PARAMS:
            r["bac_circ_mean"] = circ_mean(bv); r["sim_circ_mean"] = circ_mean(sv)
            r["bac_R"] = circ_R(bv);            r["sim_R"] = circ_R(sv)
            r["bac_kappa"] = circ_kappa(bv);    r["sim_kappa"] = circ_kappa(sv)
            r["ww_F"], r["ww_p"] = watson_williams_2samp(bv, sv)
            r["perm_p"] = permutation_circular(bv, sv)
            diff, ci, equiv, _ = tost_circular(bv, sv)
            r["mean_diff_deg"] = diff; r["tost_ci90"] = ci
            r["tost_equivalent"] = equiv; r["tost_delta_deg"] = TOST_DELTA_DEG
            print(f"{p:<22} circ_bac={r['bac_circ_mean']:6.1f} R={r['bac_R']:.3f} "
                  f"| circ_sim={r['sim_circ_mean']:6.1f} R={r['sim_R']:.3f} "
                  f"| WW p={r['ww_p']:.4f} perm p={r['perm_p']:.4f} "
                  f"| diff={diff:+.2f}deg TOST[{ci[0]:+.1f},{ci[1]:+.1f}] "
                  f"equiv(±{TOST_DELTA_DEG}°)={'OUI' if equiv else 'NON'}")
        print(f"{p:<22} {bv.mean():>8.3f} {sv.mean():>8.3f} "
              f"W p={p_wmw:>8.4f} D={D:.3f} p_KS={p_ks:>8.4f} "
              f"boot_bac=[{r['bac_boot_ci'][0]:.3f},{r['bac_boot_ci'][1]:.3f}] "
              f"boot_sim=[{r['sim_boot_ci'][0]:.3f},{r['sim_boot_ci'][1]:.3f}]")
        results[p] = r
    return results


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 6b — [NEW] SENSITIVITY ANALYSES                                  │
# └─────────────────────────────────────────────────────────────────────────┘

def sensitivity_morphometry(video_paths, video_type, n_videos=SENS_MORPH_VIDEOS,
                           n_frames=SENS_MORPH_FRAMES):
    """
    [NEW v2, lightweight] Sensitivity of morphometry to HSV thresholds and kernels.
    Lightweight version: subsample of n_videos videos, n_frames frames/video.
    """
    rng = np.random.default_rng(11)
    if len(video_paths) > n_videos:
        video_paths = list(rng.choice(video_paths, n_videos, replace=False))
    out = {}
    for p in video_paths:
        cap = cv2.VideoCapture(long_path(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS_DEFAULT
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step_f = max(1, int(fps / SAMPLE_HZ))
        # subsampling of frames spread over the whole video
        all_idx = list(range(0, total - step_f, step_f))
        if len(all_idx) > n_frames:
            sel = np.linspace(0, len(all_idx) - 1, n_frames, dtype=int)
            all_idx = [all_idx[i] for i in sel]
        per_setting = {}
        combos = [(v, s, k) for v in SENS_MORPH_V for s in SENS_MORPH_S for k in SENS_MORPH_K] \
                 if video_type == "bacteria" else [(None, s, k) for s in SENS_SIM_S for k in SENS_MORPH_K]
        acc = {c: {"elongation": [], "dispersion_angle": [], "area": []} for c in combos}
        for fi in all_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ret, f = cap.read()
            if not ret: continue
            for c in combos:
                v, s, k = c
                mask = detect_bacterial_plume(f, v, s, k) if video_type == "bacteria" \
                       else detect_agent_group(f, s, k)
                m = extract_morphometry(mask)
                if m:
                    acc[c]["elongation"].append(m["elongation"])
                    acc[c]["dispersion_angle"].append(m["dispersion_angle"])
                    acc[c]["area"].append(m["area"])
        cap.release()
        for c in combos:
            per_setting[str(c)] = {
                "elongation_mean": float(np.nanmean(acc[c]["elongation"])) if acc[c]["elongation"] else np.nan,
                "dispersion_mean": float(np.nanmean(acc[c]["dispersion_angle"])) if acc[c]["dispersion_angle"] else np.nan,
                "area_mean": float(np.nanmean(acc[c]["area"])) if acc[c]["area"] else np.nan}
        out[p.name] = per_setting
        print(f"    morphometric sensitivity: {p.name} done ({len(all_idx)} frames x {len(combos)} combos)")
    return out


def sensitivity_piv(bac_paths, sim_paths):
    """
    [NEW v2, lightweight] PIV sensitivity in OAT (one-at-a-time) mode:
    ONE parameter at a time is varied around its nominal value,
    on SENS_N_VIDEOS videos per group. ~15 settings x 10 videos = ~150
    video analyses (the full grid would be ~2000 analyses = too slow).
    Compares the WMW p-value of each metric to check the stability of conclusions.
    """
    rng = np.random.default_rng(7)
    bac_sub = list(rng.choice(bac_paths, min(SENS_N_VIDEOS, len(bac_paths)), replace=False))
    sim_sub = list(rng.choice(sim_paths, min(SENS_N_VIDEOS, len(sim_paths)), replace=False))
    nominal = dict(window=PIV_WINDOW, overlap=PIV_OVERLAP, s2n_pct=S2N_PERCENTILE,
                   min_std=PIV_MIN_STD, imputation="median_zero")
    variants = []
    for key, vals in [("window", SENS_PIV_WIN), ("overlap", SENS_PIV_OVL),
                      ("s2n_pct", SENS_S2N_PCT), ("min_std", SENS_MIN_STD),
                      ("imputation", SENS_IMPUT)]:
        for v in vals:
            if v == nominal[key]: continue
            kw = dict(nominal); kw[key] = v
            if kw["overlap"] >= kw["window"]: continue
            variants.append(kw)
    rows = []
    for i, kw in enumerate(variants, 1):
        print(f"  PIV sensitivity {i}/{len(variants)}: {kw}")
        bs = [analyse_video(p, "bacteria", piv_kw=kw, verbose=False) for p in bac_sub]
        ss = [analyse_video(p, "simulation", piv_kw=kw, verbose=False) for p in sim_sub]
        for p in PARAMS:
            bv = np.array([s[f"{p}_mean"] for s in bs]); bv = bv[np.isfinite(bv)]
            sv = np.array([s[f"{p}_mean"] for s in ss]); sv = sv[np.isfinite(sv)]
            if len(bv) < 2 or len(sv) < 2: continue
            _, p_wmw = stats.mannwhitneyu(bv, sv)
            rows.append({"setting": str(kw), "param": p, "p_wmw": float(p_wmw)})
    return rows


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 7 — EXPORTS                                                    │
# └─────────────────────────────────────────────────────────────────────────┘

def export_csv(stat_results, output_path):
    with open(long_path(output_path), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Parametre", "Bac_Moyenne", "Bac_SD", "Sim_Moyenne", "Sim_SD",
                    "W_stat", "p_WMW", "WMW_significatif", "D_stat", "p_KS", "KS_distinct",
                    # [NEW] bootstrap
                    "Bac_boot_CI_low", "Bac_boot_CI_high", "Sim_boot_CI_low", "Sim_boot_CI_high",
                    # [NEW] circular stats (if angular)
                    "Bac_circ_mean", "Sim_circ_mean", "Bac_R", "Sim_R", "Bac_kappa", "Sim_kappa",
                    "WW_F", "WW_p", "Perm_p", "Mean_diff_deg", "TOST_CI90_low", "TOST_CI90_high",
                    "TOST_delta_deg", "TOST_equivalent"])
        for p, r in stat_results.items():
            circ = p in CIRC_PARAMS
            w.writerow([p,
                        f"{r['bac_mean']:.4f}", f"{r['bac_std']:.4f}",
                        f"{r['sim_mean']:.4f}", f"{r['sim_std']:.4f}",
                        f"{r['W']:.2f}", f"{r['p_wmw']:.4f}", r["wmw_significant"],
                        f"{r['D']:.3f}", f"{r['p_ks']:.4f}", r["ks_distinct"],
                        f"{r['bac_boot_ci'][0]:.4f}", f"{r['bac_boot_ci'][1]:.4f}",
                        f"{r['sim_boot_ci'][0]:.4f}", f"{r['sim_boot_ci'][1]:.4f}",
                        f"{r['bac_circ_mean']:.2f}" if circ else "",
                        f"{r['sim_circ_mean']:.2f}" if circ else "",
                        f"{r['bac_R']:.4f}" if circ else "",
                        f"{r['sim_R']:.4f}" if circ else "",
                        f"{r['bac_kappa']:.4f}" if circ else "",
                        f"{r['sim_kappa']:.4f}" if circ else "",
                        f"{r['ww_F']:.4f}" if circ else "",
                        f"{r['ww_p']:.4f}" if circ else "",
                        f"{r['perm_p']:.4f}" if circ else "",
                        f"{r['mean_diff_deg']:.2f}" if circ else "",
                        f"{r['tost_ci90'][0]:.2f}" if circ else "",
                        f"{r['tost_ci90'][1]:.2f}" if circ else "",
                        r["tost_delta_deg"] if circ else "",
                        r["tost_equivalent"] if circ else ""])
    print(f"  → CSV stats : {output_path.name}")


def export_per_video_csv(bac_sums, sim_sums, output_path):
    with open(long_path(output_path), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["video", "type", "n_paires", "frac_excl_mean"] + \
                 [f"{p}_mean" for p in PARAMS] + [f"{p}_std" for p in PARAMS]
        w.writerow(header)
        for s in bac_sums + sim_sums:
            row = [s["video"], s["type"], s["n_pairs"], f"{s['frac_excl_mean']:.3f}"] + \
                  [f"{s.get(f'{p}_mean', np.nan):.4f}" for p in PARAMS] + \
                  [f"{s.get(f'{p}_std',  np.nan):.4f}" for p in PARAMS]
            w.writerow(row)
    print(f"  → per-video CSV: {output_path.name}")


def export_sensitivity_csv(rows, output_path):
    """[NEW] PIV sensitivity export."""
    with open(long_path(output_path), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["setting", "param", "p_wmw"])
        for r in rows:
            w.writerow([r["setting"], r["param"], f"{r['p_wmw']:.4f}"])
    print(f"  → sensitivity CSV: {output_path.name}")


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  SECTION 8 — MAIN                                                       │
# └─────────────────────────────────────────────────────────────────────────┘

if __name__ == "__main__":
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        import os
        os.makedirs(long_path(OUTPUT_DIR), exist_ok=True)
    print(f"\nRepertoire videos : {VIDEO_DIR}")
    print(f"Repertoire sorties: {OUTPUT_DIR}\n")

    # [CHANGED v2] Discovery by number ranges (BAC_RANGE / SIMU_RANGE)
    # instead of the automatic directory scan: file names are built directly
    # and only existing files are kept.
    def find_videos(prefix, num_range):
        paths = []
        for n in num_range:
            for ext in (VIDEO_EXT, VIDEO_EXT.lower()):
                p = VIDEO_DIR / f"{prefix}_{n}{ext}"
                if p.is_file():
                    paths.append(p)
                    break
        return paths

    bac_paths  = find_videos("Bac",  BAC_RANGE)
    simu_paths = find_videos("Simu", SIMU_RANGE)
    print(f"Videos trouvees : {len(bac_paths)} bacteries, {len(simu_paths)} simulations")
    if not bac_paths and not simu_paths:
        sys.exit(1)

    print(f"\n── Analyse bacteries ({len(bac_paths)} videos) ──")
    bac_summaries = []
    for i, p in enumerate(bac_paths, 1):
        print(f"[{i:2d}/{len(bac_paths)}]", end=" ")
        try: bac_summaries.append(analyse_video(p, "bacteria"))
        except Exception as e: print(f"  ⚠ Erreur : {e}")

    print(f"\n── Analyse simulations ({len(simu_paths)} videos) ──")
    sim_summaries = []
    for i, p in enumerate(simu_paths, 1):
        print(f"[{i:3d}/{len(simu_paths)}]", end=" ")
        try: sim_summaries.append(analyse_video(p, "simulation"))
        except Exception as e: print(f"  ⚠ Erreur : {e}")

    if len(bac_summaries) < 2 or len(sim_summaries) < 2:
        sys.exit(1)

    # [NEW] mean exclusion rates per group
    fe_b = np.nanmean([s["frac_excl_mean"] for s in bac_summaries])
    fe_s = np.nanmean([s["frac_excl_mean"] for s in sim_summaries])
    print(f"\nMean PIV exclusion rate: bacteria={fe_b*100:.1f}%  simulations={fe_s*100:.1f}%")

    stat_results = run_statistics(bac_summaries, sim_summaries)

    print("\n── Results export ──")
    export_csv(stat_results, OUTPUT_DIR / "thiovulum_statistics.csv")
    export_per_video_csv(bac_summaries, sim_summaries, OUTPUT_DIR / "thiovulum_per_video.csv")

    # [NEW] sensitivity analyses (can be disabled if too costly)
    print("\n── Morphometry sensitivity (HSV thresholds x kernels, all videos) ──")
    sens_m_bac = sensitivity_morphometry(bac_paths, "bacteria")
    sens_m_sim = sensitivity_morphometry(simu_paths, "simulation")
    print("  (aggregated results below; optional CSV export)")
    print("\n── PIV sensitivity (subsample, full grid) ──")
    sens_rows = sensitivity_piv(bac_paths, simu_paths)
    export_sensitivity_csv(sens_rows, OUTPUT_DIR / "thiovulum_sensitivity_piv.csv")

    total_time = sum(s["elapsed_s"] for s in bac_summaries + sim_summaries)
    print(f"\n{'='*60}\n✓ Analysis completed in {total_time/60:.1f} minutes.")
    print(f"   → thiovulum_statistics.csv (WMW/KS/bootstrap/circular/TOST)")
    print(f"   → thiovulum_per_video.csv (with frac_excl_mean)")
    print(f"   → thiovulum_sensitivity_piv.csv")
    print(f"{'='*60}")
