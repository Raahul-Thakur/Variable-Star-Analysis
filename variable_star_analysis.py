pip install astropy photutils matplotlib pandas scipy requests astroquery -q

import os
import glob
import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from astropy.io import fits
from astropy.time import Time
from astropy.stats import sigma_clipped_stats, sigma_clip
from astropy.timeseries import LombScargle
from astropy.wcs import WCS

from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
from photutils.detection import DAOStarFinder
from photutils.centroids import centroid_com

warnings.filterwarnings("ignore")

API_ROOT = "https://archive-api.lco.global"
FRAMES_URL = f"{API_ROOT}/frames/"

LCO_USERNAME = os.getenv("LCO_USERNAME", "YOUR_USERNAME")
LCO_PASSWORD = os.getenv("LCO_PASSWORD", "YOUR_PASSWORD")

DATA_DIR = Path("data")
SCIENCE_DIR = DATA_DIR / "science"
OUTPUT_DIR = Path("outputs")
PLOTS_DIR = OUTPUT_DIR / "plots"

for folder in [SCIENCE_DIR, OUTPUT_DIR, PLOTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

SCIENCE_PATTERN = str(SCIENCE_DIR / "*.fits*")

SEARCH_TARGET = "RR Lyrae"
SCIENCE_START = "2023-01-01"
SCIENCE_END = "2025-12-31"
PREFERRED_FILTER = "ip"
USE_LCO_REDUCED_E91 = True
DEFAULT_AP_RADIUS = 8.0
APERTURE_RADII_TO_TEST = [4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
ANNULUS_GAP = 4.0
ANNULUS_WIDTH = 8.0

DETECTION_FWHM = 4.0
DETECTION_SIGMA = 5.0
MAX_STARS = 150
MIN_STARS_REQUIRED = 10
EDGE_MARGIN = 40
SATURATION_LIMIT = 60000

MIN_POSITIVE_FLUX = 1.0
MAX_CENTROID_SHIFT_PIX = 6.0
MIN_VALID_POINTS_FOR_CANDIDATE = 8
MIN_CLEAN_POINTS_FOR_CLASSIFICATION = 20
PREFERRED_CLEAN_POINTS_FOR_CLASSIFICATION = 30
MIN_GOOD_FRACTION = 0.65

STRICT_COMP_MAG_STD_MAX = 0.10
STRICT_COMP_AMP_MAX = 0.25
STRICT_COMP_MIN_N_GOOD = 8
STRICT_COMP_GOOD_FRACTION_MIN = 0.65
MIN_COMPARISON_STARS = 3
MAX_COMPARISON_STARS = 8

MIN_PERIOD_DAYS = 0.03
MAX_PERIOD_DAYS = 20.0
MAX_PERIOD_FRACTION_OF_BASELINE = 0.80
MIN_PERIOD_BOUNDARY_FACTOR = 1.20
ALIAS_TOLERANCE = 0.03

MIN_AMPLITUDE_MAG = 0.05
UNREALISTIC_AMPLITUDE_MAG = 2.0
MAX_REASONABLE_AMPLITUDE_MAG = 5.0

MIN_DETECTED_STARS_PER_FRAME = 10
MAX_FRAME_MEDIAN_CENTROID_SHIFT = 4.0
MAX_FRAME_BACKGROUND_FACTOR = 3.0
MAX_FRAME_ZEROPOINT_OFFSET_MAG = 0.75

SIGMA_CLIP_SIGMA = 3.0
SIGMA_CLIP_MAXITERS = 3

GAIN_E_PER_ADU = 1.0
READ_NOISE_E = 5.0

def lco_get(url, params=None):
    response = requests.get(
        url,
        params=params,
        auth=(LCO_USERNAME, LCO_PASSWORD),
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def search_lco_frames(
    target_name=None,
    start_date=None,
    end_date=None,
    reduction_level=None,
    observation_type=None,
    site=None,
    telescope=None,
    instrument=None,
    limit=300,
):
    params = {"limit": limit}

    if target_name:
        params["OBJECT"] = target_name
    if start_date:
        params["start"] = start_date
    if end_date:
        params["end"] = end_date
    if reduction_level is not None:
        params["RLEVEL"] = reduction_level
    if observation_type:
        params["OBSTYPE"] = observation_type
    if site:
        params["SITEID"] = site
    if telescope:
        params["TELID"] = telescope
    if instrument:
        params["INSTRUME"] = instrument

    data = lco_get(FRAMES_URL, params=params)
    return pd.DataFrame(data.get("results", data))


def get_filter_from_row(row):
    for key in ["filter", "FILTER", "primary_optical_element"]:
        if key in row and pd.notna(row[key]):
            return str(row[key])
    return "unknown"


def filter_frames_by_common_metadata(df, columns=("instrument_id", "site_id", "telescope_id")):
    if df is None or df.empty:
        raise ValueError("No frames found.")

    valid_columns = [c for c in columns if c in df.columns]
    if not valid_columns:
        return df.copy()

    grouped_sizes = df.groupby(valid_columns).size()
    largest_group_key = grouped_sizes.idxmax()
    filtered_df = df.groupby(valid_columns).get_group(largest_group_key).copy()

    print(f"Filtered frames to most common instrument/site/telescope group: {largest_group_key}")
    print(f"Frames before: {len(df)}, after: {len(filtered_df)}")
    return filtered_df


def filter_frames_by_filter(df, preferred_filter=PREFERRED_FILTER):
    df = df.copy()
    df["analysis_filter"] = df.apply(get_filter_from_row, axis=1)
    before = len(df)
    df = df[df["analysis_filter"] == preferred_filter].copy()
    print(f"Filter selection: kept {len(df)}/{before} frames with filter = {preferred_filter}")
    return df


def download_frames_dataframe(df, category="science", max_downloads=None, overwrite=False, clear_existing=True):
    target_dir = DATA_DIR / category
    target_dir.mkdir(parents=True, exist_ok=True)

    if clear_existing:
        for old_file in target_dir.glob("*.fits*"):
            old_file.unlink()
        print(f"Cleared existing FITS files in {target_dir}")

    if df is None or df.empty:
        raise ValueError(f"No {category} frames to download.")

    frames_to_download = df.head(max_downloads) if max_downloads else df
    downloaded_files = []

    for _, row in frames_to_download.iterrows():
        if "url" not in row or pd.isna(row["url"]):
            continue

        filename = row.get("filename", None)
        if filename is None or pd.isna(filename):
            filename = row["url"].split("/")[-1].split("?")[0]

        filepath = target_dir / filename

        if filepath.exists() and not overwrite:
            downloaded_files.append(filepath)
            continue

        print(f"Downloading {filename}...")
        response = requests.get(row["url"], timeout=120, stream=True)
        response.raise_for_status()

        with open(filepath, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

        downloaded_files.append(filepath)

    print(f"Downloaded {len(downloaded_files)} files to {target_dir}")
    return downloaded_files


def prepare_science_frames():
    frames = search_lco_frames(
        target_name=SEARCH_TARGET,
        start_date=SCIENCE_START,
        end_date=SCIENCE_END,
        observation_type="EXPOSE",
        reduction_level=None,
        limit=300,
    )

    if frames.empty:
        raise ValueError("No science frames found from LCO search.")

    frames = filter_frames_by_common_metadata(frames)
    frames = filter_frames_by_filter(frames, PREFERRED_FILTER)

    if frames.empty:
        raise ValueError(f"No frames found for filter {PREFERRED_FILTER}.")

    print("Reduction levels after filter selection:")
    print(frames["reduction_level"].value_counts(dropna=False))

    if USE_LCO_REDUCED_E91:
        selected = frames[frames["filename"].str.contains("e91", na=False)].copy()
        if selected.empty:
            raise ValueError("No LCO e91 reduced frames found. Use raw calibration or choose another dataset.")
        calibration_mode = "lco_reduced_e91"
    else:
        selected = frames[frames["filename"].str.contains("e00", na=False)].copy()
        calibration_mode = "raw_e00"

    display(selected.head())

    download_frames_dataframe(
        selected,
        category="science",
        max_downloads=None,
        overwrite=False,
        clear_existing=True,
    )

    return selected, calibration_mode

def list_fits(pattern):
    files = sorted(glob.glob(pattern))
    print(f"{pattern}: {len(files)} files found")
    return files


def get_image_data_header(path):
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and isinstance(hdu.data, np.ndarray) and hdu.data.ndim >= 2:
                return hdu.data.astype(float), hdu.header
    raise ValueError(f"No valid image HDU found in {path}")


def safe_header_value(header, keys, default=None):
    if isinstance(keys, str):
        keys = [keys]
    for key in keys:
        if key in header:
            return header[key]
    return default

def extract_time_from_header(header):
    for key in ["BJD", "HJD", "JD", "MJD"]:
        if key in header:
            value = float(header[key])
            if key == "MJD":
                return value + 2400000.5
            return value

    for key in ["DATE-OBS", "DATE_OBS", "DATEOBS"]:
        if key in header:
            return float(Time(header[key], format="isot", scale="utc").jd)

    raise KeyError("No JD/MJD/BJD/HJD or DATE-OBS found.")


def get_wcs(header):
    try:
        wcs = WCS(header)
        if wcs.has_celestial:
            return wcs
    except Exception:
        pass
    return None


def get_frame_times(science_files):
    rows = []
    for f in science_files:
        _, header = get_image_data_header(f)
        rows.append({
            "file": os.path.basename(f),
            "jd": extract_time_from_header(header),
            "filter": safe_header_value(header, ["FILTER", "filter", "primary_optical_element"], "unknown"),
        })
    return pd.DataFrame(rows).sort_values("jd").reset_index(drop=True)


def cadence_diagnostics(science_files):
    times = get_frame_times(science_files)
    jd = times["jd"].values
    diffs = np.diff(jd) if len(jd) > 1 else np.array([])

    baseline = float(np.nanmax(jd) - np.nanmin(jd)) if len(jd) > 1 else 0.0
    cadence = {
        "n_frames": int(len(jd)),
        "time_baseline_days": baseline,
        "time_baseline_hours": baseline * 24.0,
        "median_cadence_days": float(np.nanmedian(diffs)) if len(diffs) else np.nan,
        "median_cadence_minutes": float(np.nanmedian(diffs) * 24 * 60) if len(diffs) else np.nan,
        "min_cadence_days": float(np.nanmin(diffs)) if len(diffs) else np.nan,
        "min_cadence_minutes": float(np.nanmin(diffs) * 24 * 60) if len(diffs) else np.nan,
        "max_cadence_days": float(np.nanmax(diffs)) if len(diffs) else np.nan,
        "max_cadence_hours": float(np.nanmax(diffs) * 24) if len(diffs) else np.nan,
    }

    print("\nCADENCE DIAGNOSTICS")
    for k, v in cadence.items():
        print(f"{k}: {v}")

    pd.DataFrame([cadence]).to_csv(OUTPUT_DIR / "cadence_diagnostics.csv", index=False)
    return cadence, times

def get_xy_columns(sources):
    if "xcentroid" in sources.columns and "ycentroid" in sources.columns:
        return "xcentroid", "ycentroid"
    if "x_centroid" in sources.columns and "y_centroid" in sources.columns:
        return "x_centroid", "y_centroid"
    if "x_peak" in sources.columns and "y_peak" in sources.columns:
        return "x_peak", "y_peak"
    return None, None


def detect_sources(data, max_sources=MAX_STARS):
    mean, median, std = sigma_clipped_stats(data, sigma=3.0)
    daofind = DAOStarFinder(
        fwhm=DETECTION_FWHM,
        threshold=DETECTION_SIGMA * std,
    )
    sources = daofind(data - median)

    if sources is None:
        raise ValueError("No sources detected. Try lowering DETECTION_SIGMA.")

    df = sources.to_pandas()
    x_col, y_col = get_xy_columns(df)

    if x_col is None:
        raise ValueError(f"Could not find centroid columns. Columns: {df.columns.tolist()}")

    df = df.rename(columns={x_col: "x", y_col: "y"})

    h, w = data.shape
    df = df[np.isfinite(df["x"]) & np.isfinite(df["y"])].copy()
    df = df[(df["x"] > EDGE_MARGIN) & (df["x"] < w - EDGE_MARGIN)]
    df = df[(df["y"] > EDGE_MARGIN) & (df["y"] < h - EDGE_MARGIN)]

    if "peak" in df.columns:
        df = df[df["peak"] < SATURATION_LIMIT]

    if "flux" in df.columns:
        df = df[df["flux"] > 0]
        df = df.sort_values("flux", ascending=False)

    df = df.head(max_sources).reset_index(drop=True)
    return df


def initialize_reference_stars(first_data, first_header):
    stars_df = detect_sources(first_data, max_sources=MAX_STARS)
    stars_df["star_id"] = [f"star_{i:03d}" for i in range(len(stars_df))]

    wcs = get_wcs(first_header)
    if wcs is not None:
        sky = wcs.pixel_to_world(stars_df["x"].values, stars_df["y"].values)
        stars_df["ra_deg"] = sky.ra.deg
        stars_df["dec_deg"] = sky.dec.deg
    else:
        stars_df["ra_deg"] = np.nan
        stars_df["dec_deg"] = np.nan

    if len(stars_df) < MIN_STARS_REQUIRED:
        raise ValueError(f"Only {len(stars_df)} usable stars detected. Need at least {MIN_STARS_REQUIRED}.")

    return stars_df


def refine_position_safely(data, position, box_size=15, max_shift=MAX_CENTROID_SHIFT_PIX):
    x0, y0 = position
    x = int(round(x0))
    y = int(round(y0))
    half = box_size // 2

    x_min = max(x - half, 0)
    x_max = min(x + half + 1, data.shape[1])
    y_min = max(y - half, 0)
    y_max = min(y + half + 1, data.shape[0])

    cutout = data[y_min:y_max, x_min:x_max]
    if cutout.size == 0:
        return position, np.nan, False

    try:
        cy, cx = centroid_com(cutout)
        new_pos = (x_min + cx, y_min + cy)
        shift = float(np.sqrt((new_pos[0] - x0) ** 2 + (new_pos[1] - y0) ** 2))

        if not np.isfinite(shift) or shift > max_shift:
            return position, shift, False

        return new_pos, shift, True
    except Exception:
        return position, np.nan, False


def frame_positions_from_wcs_or_reference(header, stars_df):
    wcs = get_wcs(header)
    if wcs is not None and stars_df["ra_deg"].notna().all():
        x, y = wcs.world_to_pixel_values(stars_df["ra_deg"].values, stars_df["dec_deg"].values)
        return list(zip(x, y)), "wcs"
    return list(zip(stars_df["x"].values, stars_df["y"].values)), "reference_pixel"

def aperture_photometry_with_errors(data, positions, aperture_radius):
    r_in = aperture_radius + ANNULUS_GAP
    r_out = r_in + ANNULUS_WIDTH

    apertures = CircularAperture(positions, r=aperture_radius)
    annuli = CircularAnnulus(positions, r_in=r_in, r_out=r_out)

    phot_table = aperture_photometry(data, [apertures, annuli])

    aperture_sum = np.array(phot_table["aperture_sum_0"], dtype=float)
    annulus_sum = np.array(phot_table["aperture_sum_1"], dtype=float)

    n_ap = apertures.area
    n_ann = annuli.area

    bkg_mean = annulus_sum / n_ann
    bkg_total = bkg_mean * n_ap
    net_flux = aperture_sum - bkg_total
    global_mean, global_median, global_std = sigma_clipped_stats(data, sigma=3.0)
    bkg_std = np.full_like(net_flux, float(global_std), dtype=float)

    source_e = np.maximum(net_flux * GAIN_E_PER_ADU, 0.0)
    bkg_var_e = n_ap * (bkg_std * GAIN_E_PER_ADU) ** 2
    read_var_e = n_ap * READ_NOISE_E ** 2
    total_var_e = source_e + bkg_var_e + read_var_e

    flux_err = np.sqrt(np.maximum(total_var_e, 0.0)) / GAIN_E_PER_ADU

    mag = np.full_like(net_flux, np.nan, dtype=float)
    mag_err = np.full_like(net_flux, np.nan, dtype=float)

    good = np.isfinite(net_flux) & (net_flux > MIN_POSITIVE_FLUX)
    mag[good] = -2.5 * np.log10(net_flux[good])
    mag_err[good] = 1.0857 * flux_err[good] / net_flux[good]

    return net_flux, flux_err, mag, mag_err, bkg_mean

def compute_frame_quality(science_files, stars_df, aperture_radius):
    frame_rows = []

    for f in science_files:
        data, header = get_image_data_header(f)
        jd = extract_time_from_header(header)
        filt = safe_header_value(header, ["FILTER", "filter", "primary_optical_element"], "unknown")

        detected = detect_sources(data, max_sources=MAX_STARS)
        n_detected = len(detected)

        base_positions, position_mode = frame_positions_from_wcs_or_reference(header, stars_df)

        refined_positions = []
        shifts = []
        centroid_flags = []

        for pos in base_positions:
            new_pos, shift, ok = refine_position_safely(data, pos)
            refined_positions.append(new_pos)
            shifts.append(shift)
            centroid_flags.append(ok)

        flux, flux_err, mag, mag_err, bkg_mean = aperture_photometry_with_errors(data, refined_positions, aperture_radius)

        valid_mag = np.isfinite(mag)
        median_mag = float(np.nanmedian(mag[valid_mag])) if np.any(valid_mag) else np.nan
        median_bkg = float(np.nanmedian(bkg_mean)) if len(bkg_mean) else np.nan
        median_shift = float(np.nanmedian(shifts)) if len(shifts) else np.nan
        good_centroid_fraction = float(np.mean(centroid_flags)) if len(centroid_flags) else 0.0

        frame_rows.append({
            "file": os.path.basename(f),
            "jd": jd,
            "filter": filt,
            "n_detected_sources": n_detected,
            "median_background": median_bkg,
            "median_centroid_shift": median_shift,
            "good_centroid_fraction": good_centroid_fraction,
            "median_instrumental_mag": median_mag,
            "position_mode": position_mode,
        })

    frame_df = pd.DataFrame(frame_rows).sort_values("jd").reset_index(drop=True)

    global_bkg = np.nanmedian(frame_df["median_background"])
    global_zp = np.nanmedian(frame_df["median_instrumental_mag"])

    frame_df["q_enough_sources"] = frame_df["n_detected_sources"] >= MIN_DETECTED_STARS_PER_FRAME
    frame_df["q_background_ok"] = frame_df["median_background"] <= global_bkg * MAX_FRAME_BACKGROUND_FACTOR
    frame_df["q_centroid_shift_ok"] = frame_df["median_centroid_shift"] <= MAX_FRAME_MEDIAN_CENTROID_SHIFT
    frame_df["q_zeropoint_ok"] = np.abs(frame_df["median_instrumental_mag"] - global_zp) <= MAX_FRAME_ZEROPOINT_OFFSET_MAG
    frame_df["frame_quality_ok"] = frame_df[
        ["q_enough_sources", "q_background_ok", "q_centroid_shift_ok", "q_zeropoint_ok"]
    ].all(axis=1)

    print("\nFRAME QUALITY SUMMARY")
    display(frame_df)
    print("Good frames:", int(frame_df["frame_quality_ok"].sum()), "/", len(frame_df))

    frame_df.to_csv(OUTPUT_DIR / "frame_quality.csv", index=False)
    return frame_df

def quick_photometry_for_aperture(science_files, stars_df, aperture_radius, max_frames=8):
    files = science_files[:max_frames]
    rows = []

    for f in files:
        data, header = get_image_data_header(f)
        jd = extract_time_from_header(header)
        positions, _ = frame_positions_from_wcs_or_reference(header, stars_df)

        refined_positions = []
        centroid_flags = []
        for pos in positions:
            new_pos, shift, ok = refine_position_safely(data, pos)
            refined_positions.append(new_pos)
            centroid_flags.append(ok)

        flux, flux_err, mag, mag_err, _ = aperture_photometry_with_errors(data, refined_positions, aperture_radius)

        for star_id, m, ok in zip(stars_df["star_id"], mag, centroid_flags):
            rows.append({"jd": jd, "star_id": star_id, "mag": m, "ok": ok and np.isfinite(m)})

    df = pd.DataFrame(rows)
    summary = df[df["ok"]].groupby("star_id")["mag"].std().reset_index(name="std")
    return float(np.nanmedian(summary["std"])) if not summary.empty else np.inf


def optimize_aperture_radius(science_files, stars_df):
    results = []
    for r in APERTURE_RADII_TO_TEST:
        med_std = quick_photometry_for_aperture(science_files, stars_df, r)
        results.append({"aperture_radius": r, "median_star_scatter": med_std})

    result_df = pd.DataFrame(results).sort_values("median_star_scatter")
    best_radius = float(result_df.iloc[0]["aperture_radius"])

    print("\nAPERTURE OPTIMIZATION")
    display(result_df)
    print("Selected aperture radius:", best_radius)

    result_df.to_csv(OUTPUT_DIR / "aperture_optimization.csv", index=False)
    return best_radius, result_df

def build_all_star_photometry(science_files, stars_df, frame_df, aperture_radius):
    rows = []
    good_frame_files = set(frame_df[frame_df["frame_quality_ok"]]["file"].tolist())

    for f in science_files:
        basename = os.path.basename(f)
        data, header = get_image_data_header(f)
        jd = extract_time_from_header(header)
        filt = safe_header_value(header, ["FILTER", "filter", "primary_optical_element"], "unknown")
        exptime = safe_header_value(header, "EXPTIME", np.nan)
        frame_quality_ok = basename in good_frame_files

        if str(filt) != PREFERRED_FILTER:
            continue

        base_positions, position_mode = frame_positions_from_wcs_or_reference(header, stars_df)

        refined_positions = []
        shifts = []
        centroid_flags = []

        for pos in base_positions:
            new_pos, shift, ok = refine_position_safely(data, pos)
            refined_positions.append(new_pos)
            shifts.append(shift)
            centroid_flags.append(ok)

        flux, flux_err, mag, mag_err, bkg_mean = aperture_photometry_with_errors(data, refined_positions, aperture_radius)

        for star_id, pos, shift, centroid_ok, flx, ferr, m, merr, bkg in zip(
            stars_df["star_id"], refined_positions, shifts, centroid_flags, flux, flux_err, mag, mag_err, bkg_mean
        ):
            rows.append({
                "file": basename,
                "jd": jd,
                "filter": filt,
                "exptime": exptime,
                "star_id": star_id,
                "x": pos[0],
                "y": pos[1],
                "position_mode": position_mode,
                "centroid_shift": shift,
                "centroid_ok": centroid_ok,
                "flux": flx,
                "flux_err": ferr,
                "mag": m,
                "mag_err": merr,
                "background_mean": bkg,
                "flux_ok": np.isfinite(flx) and flx > MIN_POSITIVE_FLUX,
                "mag_ok": np.isfinite(m),
                "frame_quality_ok": frame_quality_ok,
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No photometry rows created.")

    df["quality_ok_raw"] = df["centroid_ok"] & df["flux_ok"] & df["mag_ok"] & df["frame_quality_ok"]
    return df

def apply_star_level_sigma_clipping(phot_df):
    df = phot_df.copy()
    df["sigma_clip_ok"] = False

    for star_id, group in df.groupby("star_id"):
        idx = group.index
        usable = group["quality_ok_raw"] & np.isfinite(group["mag"])

        if usable.sum() < MIN_VALID_POINTS_FOR_CANDIDATE:
            continue

        mags = group.loc[usable, "mag"].values
        clipped = sigma_clip(mags, sigma=SIGMA_CLIP_SIGMA, maxiters=SIGMA_CLIP_MAXITERS)
        good_mask = ~clipped.mask

        usable_idx = group.loc[usable].index
        df.loc[usable_idx[good_mask], "sigma_clip_ok"] = True

    df["quality_ok"] = df["quality_ok_raw"] & df["sigma_clip_ok"]
    return df


def summarize_star_quality(phot_df):
    good = phot_df.copy()

    summary = good.groupby("star_id").agg(
        n_obs=("file", "count"),
        n_good=("quality_ok", "sum"),
        median_flux=("flux", "median"),
        median_mag=("mag", "median"),
        mag_std=("mag", lambda x: np.nanstd(x)),
        mag_mad=("mag", lambda x: np.nanmedian(np.abs(x - np.nanmedian(x)))),
        mag_min=("mag", "min"),
        mag_max=("mag", "max"),
        median_mag_err=("mag_err", "median"),
        median_centroid_shift=("centroid_shift", "median"),
    ).reset_index()

    rows = []
    for star_id, group in good[good["quality_ok"]].groupby("star_id"):
        mags = group["mag"].values
        rows.append({
            "star_id": star_id,
            "good_mag_std": float(np.nanstd(mags)) if len(mags) else np.nan,
            "good_mag_mad": float(np.nanmedian(np.abs(mags - np.nanmedian(mags)))) if len(mags) else np.nan,
            "good_mag_min": float(np.nanmin(mags)) if len(mags) else np.nan,
            "good_mag_max": float(np.nanmax(mags)) if len(mags) else np.nan,
            "good_amplitude_raw": float(np.nanmax(mags) - np.nanmin(mags)) if len(mags) else np.nan,
        })

    good_stats = pd.DataFrame(rows)
    summary = summary.merge(good_stats, on="star_id", how="left")
    summary["good_fraction"] = summary["n_good"] / summary["n_obs"]

    return summary.sort_values(["n_good", "good_mag_std"], ascending=[False, True])


def is_stable_comparison_star(row):
    return (
        row["n_good"] >= STRICT_COMP_MIN_N_GOOD
        and row["good_fraction"] >= STRICT_COMP_GOOD_FRACTION_MIN
        and np.isfinite(row["good_mag_std"])
        and row["good_mag_std"] < STRICT_COMP_MAG_STD_MAX
        and np.isfinite(row["good_amplitude_raw"])
        and row["good_amplitude_raw"] < STRICT_COMP_AMP_MAX
    )


def choose_comparison_stars(phot_df, target_star_id):
    summary = summarize_star_quality(phot_df)
    summary["stable_comp_ok"] = summary.apply(is_stable_comparison_star, axis=1)

    candidates = summary[
        (summary["star_id"] != target_star_id)
        & (summary["stable_comp_ok"])
    ].copy()

    if candidates.empty:
        return [], summary

    candidates = candidates.sort_values(["good_mag_mad", "good_mag_std", "n_good"], ascending=[True, True, False])
    comp_ids = candidates.head(MAX_COMPARISON_STARS)["star_id"].tolist()
    return comp_ids, summary

def build_differential_lightcurve(phot_df, target_star_id, comp_star_ids):
    good = phot_df[phot_df["quality_ok"]].copy()

    target = good[good["star_id"] == target_star_id][["jd", "file", "mag", "mag_err"]]
    target = target.rename(columns={"mag": "target_mag", "mag_err": "target_mag_err"})

    comps = good[good["star_id"].isin(comp_star_ids)][["jd", "star_id", "mag", "mag_err"]]
    comp_pivot = comps.pivot_table(index="jd", columns="star_id", values="mag", aggfunc="median")
    comp_err_pivot = comps.pivot_table(index="jd", columns="star_id", values="mag_err", aggfunc="median")

    comp_pivot["n_comps_used"] = comp_pivot.notna().sum(axis=1)
    comp_pivot["comp_mag_median"] = comp_pivot.drop(columns=["n_comps_used"]).median(axis=1)
    comp_pivot["comp_mag_std"] = comp_pivot.drop(columns=["n_comps_used", "comp_mag_median"]).std(axis=1)

    comp_err_pivot["comp_mag_err_median"] = comp_err_pivot.median(axis=1)

    comp_summary = comp_pivot[["n_comps_used", "comp_mag_median", "comp_mag_std"]].join(
        comp_err_pivot[["comp_mag_err_median"]]
    ).reset_index()

    comp_summary = comp_summary[comp_summary["n_comps_used"] >= MIN_COMPARISON_STARS]

    lc = target.merge(comp_summary, on="jd", how="inner")
    lc["mag_diff"] = lc["target_mag"] - lc["comp_mag_median"]
    lc["mag_diff_err"] = np.sqrt(
        np.nan_to_num(lc["target_mag_err"], nan=0.0) ** 2
        + np.nan_to_num(lc["comp_mag_err_median"], nan=0.0) ** 2
    )

    lc = lc[np.isfinite(lc["mag_diff"])].sort_values("jd").reset_index(drop=True)
    return lc

def get_safe_period_range(jd, cadence_info):
    jd = np.array(jd, dtype=float)
    baseline = np.nanmax(jd) - np.nanmin(jd) if len(jd) > 1 else 0.0
    min_cadence = cadence_info.get("min_cadence_days", np.nan)

    min_period = MIN_PERIOD_DAYS
    if np.isfinite(min_cadence) and min_cadence > 0:
        min_period = max(MIN_PERIOD_DAYS, 2.0 * min_cadence)

    max_period = min(MAX_PERIOD_DAYS, baseline * MAX_PERIOD_FRACTION_OF_BASELINE)
    max_period = max(max_period, min_period * 2.0)

    return float(min_period), float(max_period)


def is_one_day_alias(period):
    if not np.isfinite(period) or period <= 0:
        return False

    aliases = [1.0, 0.5, 1.0 / 3.0, 2.0, 3.0]
    return any(abs(period - a) / a < ALIAS_TOLERANCE for a in aliases)


def lomb_scargle_period(jd, mag, mag_err, cadence_info):
    jd = np.array(jd, dtype=float)
    mag = np.array(mag, dtype=float)
    mag_err = np.array(mag_err, dtype=float)

    mask = np.isfinite(jd) & np.isfinite(mag)
    jd = jd[mask]
    mag = mag[mask]
    mag_err = mag_err[mask]

    if len(jd) < MIN_VALID_POINTS_FOR_CANDIDATE:
        return None

    min_period, max_period = get_safe_period_range(jd, cadence_info)
    y = mag - np.mean(mag)

    min_freq = 1.0 / max_period
    max_freq = 1.0 / min_period

    valid_err = np.isfinite(mag_err) & (mag_err > 0)
    if valid_err.sum() == len(mag_err):
        ls = LombScargle(jd, y, dy=mag_err)
    else:
        ls = LombScargle(jd, y)

    frequency, power = ls.autopower(
        minimum_frequency=min_freq,
        maximum_frequency=max_freq,
        samples_per_peak=20,
    )

    if len(frequency) == 0:
        return None

    order = np.argsort(power)[::-1]
    top = []

    for idx in order[:20]:
        p = 1.0 / frequency[idx]
        if all(abs(p - old["period_days"]) / old["period_days"] > 0.02 for old in top):
            top.append({
                "period_days": float(p),
                "power": float(power[idx]),
                "is_boundary_period": bool(p < min_period * MIN_PERIOD_BOUNDARY_FACTOR or p > max_period / MIN_PERIOD_BOUNDARY_FACTOR),
                "is_one_day_alias": bool(is_one_day_alias(p)),
            })
        if len(top) >= 5:
            break

    best_period = top[0]["period_days"]
    best_power = top[0]["power"]

    try:
        fap = float(ls.false_alarm_probability(best_power))
    except Exception:
        fap = np.nan

    return {
        "best_period_days": best_period,
        "best_power": best_power,
        "false_alarm_probability": fap,
        "frequency": frequency,
        "power": power,
        "min_period_searched": min_period,
        "max_period_searched": max_period,
        "top_periods": top,
        "best_is_boundary_period": top[0]["is_boundary_period"],
        "best_is_one_day_alias": top[0]["is_one_day_alias"],
    }

def data_quality_label(n_points, amplitude, fap, best_is_boundary, best_is_alias, n_comps):
    reasons = []

    if n_points < MIN_CLEAN_POINTS_FOR_CLASSIFICATION:
        reasons.append(f"only {n_points} clean observations; need at least {MIN_CLEAN_POINTS_FOR_CLASSIFICATION}")

    if n_comps < MIN_COMPARISON_STARS:
        reasons.append(f"only {n_comps} stable comparison stars; need at least {MIN_COMPARISON_STARS}")

    if amplitude > UNREALISTIC_AMPLITUDE_MAG:
        reasons.append(f"amplitude {amplitude:.2f} mag > {UNREALISTIC_AMPLITUDE_MAG:.1f} mag; likely bad photometry/wrong aperture/bad comparison stars")

    if np.isfinite(fap) and fap > 0.10:
        reasons.append(f"weak period evidence; FAP={fap:.3f} > 0.10")

    if best_is_boundary:
        reasons.append("best period is close to search boundary; likely alias/artifact")

    if best_is_alias:
        reasons.append("best period is close to common cadence/1-day alias")

    if reasons:
        return False, reasons

    return True, []


def classify_variable_general(period, amplitude, n_points, fap, best_is_boundary, best_is_alias, n_comps):
    quality_ok, reasons = data_quality_label(
        n_points=n_points,
        amplitude=amplitude,
        fap=fap,
        best_is_boundary=best_is_boundary,
        best_is_alias=best_is_alias,
        n_comps=n_comps,
    )

    if not quality_ok:
        return "Candidate found, but classification unreliable", "; ".join(reasons)

    if not np.isfinite(period) or not np.isfinite(amplitude):
        return "Candidate found, but classification unreliable", "period or amplitude is not finite"

    if 0.03 <= period < 0.20:
        if amplitude <= 0.7:
            return "Delta Scuti / SX Phe candidate", "short period and low/moderate amplitude"
        return "Candidate found, but classification unreliable", "short period but amplitude too large for typical Delta Scuti/SX Phe"

    if 0.20 <= period <= 1.00:
        if 0.10 <= amplitude <= 1.5:
            return "RR Lyrae-type candidate", "period and amplitude plausible for RR Lyrae-type pulsator"
        return "Candidate found, but classification unreliable", "RR Lyrae-like period but amplitude outside expected range"

    if 1.0 < period <= 70.0:
        if amplitude <= 2.0:
            return "Cepheid / eclipsing / rotational variable candidate", "period and amplitude plausible, morphology needed for separation"
        return "Candidate found, but classification unreliable", "longer period but amplitude too large for current photometry quality"

    if period > 70.0:
        if amplitude >= 0.5:
            return "Mira / semi-regular long-period variable candidate", "long period and high amplitude, but requires long baseline"
        return "Long-period low-amplitude candidate", "long period but low amplitude"

    return "Generic variable candidate", "passes basic quality checks but class is ambiguous"

def evaluate_candidate(phot_df, target_star_id, cadence_info):
    comp_ids, star_summary = choose_comparison_stars(phot_df, target_star_id)

    if len(comp_ids) < MIN_COMPARISON_STARS:
        return None

    lc = build_differential_lightcurve(phot_df, target_star_id, comp_ids)

    if len(lc) < MIN_VALID_POINTS_FOR_CANDIDATE:
        return None

    amplitude = float(lc["mag_diff"].max() - lc["mag_diff"].min())
    scatter = float(lc["mag_diff"].std())

    period_result = lomb_scargle_period(lc["jd"], lc["mag_diff"], lc["mag_diff_err"], cadence_info)
    if period_result is None:
        return None

    period = period_result["best_period_days"]
    fap = period_result["false_alarm_probability"]

    classification, classification_reason = classify_variable_general(
        period=period,
        amplitude=amplitude,
        n_points=len(lc),
        fap=fap,
        best_is_boundary=period_result["best_is_boundary_period"],
        best_is_alias=period_result["best_is_one_day_alias"],
        n_comps=len(comp_ids),
    )

    score = 0.0
    score += min(len(lc) / PREFERRED_CLEAN_POINTS_FOR_CLASSIFICATION, 1.0) * 2.0

    if np.isfinite(fap):
        score += max(0.0, min(-np.log10(max(fap, 1e-12)) / 3.0, 2.0))

    if MIN_AMPLITUDE_MAG <= amplitude <= UNREALISTIC_AMPLITUDE_MAG:
        score += min(amplitude / UNREALISTIC_AMPLITUDE_MAG, 1.0) * 2.0
    elif amplitude > UNREALISTIC_AMPLITUDE_MAG:
        score -= 2.0

    score += min(len(comp_ids) / MAX_COMPARISON_STARS, 1.0)

    if period_result["best_is_boundary_period"]:
        score -= 1.5
    if period_result["best_is_one_day_alias"]:
        score -= 1.0
    if np.isfinite(fap) and fap > 0.10:
        score -= 1.0
    if len(lc) < MIN_CLEAN_POINTS_FOR_CLASSIFICATION:
        score -= 1.5

    return {
        "star_id": target_star_id,
        "comparison_stars": comp_ids,
        "n_points": len(lc),
        "amplitude_mag": amplitude,
        "scatter_mag": scatter,
        "classification": classification,
        "classification_reason": classification_reason,
        "score": score,
        "lightcurve": lc,
        **period_result,
    }


def rank_variable_candidates(phot_df, cadence_info):
    star_summary = summarize_star_quality(phot_df)
    possible_ids = star_summary[
        (star_summary["n_good"] >= MIN_VALID_POINTS_FOR_CANDIDATE)
        & (star_summary["good_fraction"] >= MIN_GOOD_FRACTION)
    ]["star_id"].tolist()

    results = []
    for star_id in possible_ids:
        result = evaluate_candidate(phot_df, star_id, cadence_info)
        if result is not None:
            results.append(result)

    if not results:
        table = pd.DataFrame([{
            "status": "No reliable variable candidate found",
            "reason": "No candidates had enough valid photometry and stable comparison stars",
        }])
        return [], table, star_summary

    results = sorted(results, key=lambda r: r["score"], reverse=True)

    rows = []
    for i, r in enumerate(results):
        top_period_str = "; ".join([
            f"{p['period_days']:.5f}d(power={p['power']:.3f},boundary={p['is_boundary_period']},alias={p['is_one_day_alias']})"
            for p in r["top_periods"]
        ])

        rows.append({
            "rank": i + 1,
            "star_id": r["star_id"],
            "comparison_stars": ", ".join(r["comparison_stars"]),
            "n_points": r["n_points"],
            "best_period_days": r["best_period_days"],
            "amplitude_mag": r["amplitude_mag"],
            "best_power": r["best_power"],
            "false_alarm_probability": r["false_alarm_probability"],
            "best_is_boundary_period": r["best_is_boundary_period"],
            "best_is_one_day_alias": r["best_is_one_day_alias"],
            "classification": r["classification"],
            "classification_reason": r["classification_reason"],
            "score": r["score"],
            "top_5_periods": top_period_str,
        })

    table = pd.DataFrame(rows)
    return results, table, star_summary

def optional_catalog_crossmatch_placeholder(stars_df):
    """
    Placeholder for future Gaia/VSX/Simbad crossmatch.

    To implement later:
      - Install astroquery
      - Use stars_df['ra_deg'], stars_df['dec_deg']
      - Query Gaia for magnitudes/colors/parallax/proper motion
      - Query VSX/Simbad for known variable labels

    This function currently saves a table showing whether WCS coordinates exist.
    """
    catalog_df = stars_df[["star_id", "x", "y", "ra_deg", "dec_deg"]].copy()
    catalog_df["catalog_crossmatch_status"] = np.where(
        catalog_df["ra_deg"].notna() & catalog_df["dec_deg"].notna(),
        "WCS available; ready for Gaia/VSX/Simbad crossmatch",
        "No WCS coordinates available; catalog crossmatch not possible yet",
    )
    catalog_df.to_csv(OUTPUT_DIR / "catalog_crossmatch_placeholder.csv", index=False)
    return catalog_df

def save_or_show_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.show()


def plot_detected_stars(data, stars_df):
    plt.figure(figsize=(9, 9))
    plt.imshow(
        data,
        cmap="gray",
        origin="lower",
        vmin=np.nanpercentile(data, 5),
        vmax=np.nanpercentile(data, 99),
    )
    plt.scatter(stars_df["x"], stars_df["y"], s=70, facecolors="none", edgecolors="red")

    for _, row in stars_df.head(50).iterrows():
        plt.text(row["x"] + 5, row["y"] + 5, row["star_id"], color="yellow", fontsize=7)

    plt.title("Detected stars")
    plt.xlabel("X pixel")
    plt.ylabel("Y pixel")
    save_or_show_plot(PLOTS_DIR / "detected_stars.png")


def plot_frame_quality(frame_df):
    plt.figure(figsize=(10, 5))
    plt.scatter(frame_df["jd"], frame_df["median_background"], s=40, label="median background")
    bad = ~frame_df["frame_quality_ok"]
    if bad.any():
        plt.scatter(frame_df.loc[bad, "jd"], frame_df.loc[bad, "median_background"], s=80, marker="x", label="rejected frame")
    plt.xlabel("Julian Date")
    plt.ylabel("Median background")
    plt.title("Frame quality: background")
    plt.grid(True)
    plt.legend()
    save_or_show_plot(PLOTS_DIR / "frame_quality_background.png")

    plt.figure(figsize=(10, 5))
    plt.scatter(frame_df["jd"], frame_df["median_centroid_shift"], s=40, label="median centroid shift")
    if bad.any():
        plt.scatter(frame_df.loc[bad, "jd"], frame_df.loc[bad, "median_centroid_shift"], s=80, marker="x", label="rejected frame")
    plt.xlabel("Julian Date")
    plt.ylabel("Median centroid shift [px]")
    plt.title("Frame quality: centroid shifts")
    plt.grid(True)
    plt.legend()
    save_or_show_plot(PLOTS_DIR / "frame_quality_centroid_shift.png")


def plot_comparison_star_stability(star_summary):
    plt.figure(figsize=(10, 5))
    plt.scatter(star_summary["n_good"], star_summary["good_mag_std"], s=40)
    plt.axhline(STRICT_COMP_MAG_STD_MAX, linestyle="--", label="strict comp std threshold")
    plt.xlabel("Number of good observations")
    plt.ylabel("Good magnitude std")
    plt.title("Comparison-star stability diagnostic")
    plt.grid(True)
    plt.legend()
    save_or_show_plot(PLOTS_DIR / "comparison_star_stability.png")


def plot_candidate_on_image(data, stars_df, candidate):
    target_id = candidate["star_id"]
    comp_ids = candidate["comparison_stars"]

    target = stars_df[stars_df["star_id"] == target_id].iloc[0]
    comps = stars_df[stars_df["star_id"].isin(comp_ids)]

    plt.figure(figsize=(9, 9))
    plt.imshow(
        data,
        cmap="gray",
        origin="lower",
        vmin=np.nanpercentile(data, 5),
        vmax=np.nanpercentile(data, 99),
    )

    plt.scatter(target["x"], target["y"], s=180, facecolors="none", edgecolors="cyan", linewidths=2, label="candidate")
    plt.text(target["x"] + 8, target["y"] + 8, target_id, color="cyan")

    plt.scatter(comps["x"], comps["y"], s=120, facecolors="none", edgecolors="lime", linewidths=2, label="comparison stars")
    for _, row in comps.iterrows():
        plt.text(row["x"] + 8, row["y"] + 8, row["star_id"], color="lime", fontsize=8)

    plt.title("Selected candidate and comparison stars")
    plt.xlabel("X pixel")
    plt.ylabel("Y pixel")
    plt.legend()
    save_or_show_plot(PLOTS_DIR / "selected_candidate_and_comps.png")


def plot_lightcurve(candidate):
    lc = candidate["lightcurve"]
    plt.figure(figsize=(10, 5))
    plt.errorbar(lc["jd"], lc["mag_diff"], yerr=lc["mag_diff_err"], fmt="o", markersize=5, capsize=2)
    plt.gca().invert_yaxis()
    plt.xlabel("Julian Date")
    plt.ylabel("Differential magnitude")
    plt.title(f"Candidate light curve: {candidate['star_id']}")
    plt.grid(True)
    save_or_show_plot(PLOTS_DIR / "candidate_lightcurve.png")


def plot_periodogram(candidate):
    frequency = candidate["frequency"]
    power = candidate["power"]
    best_period = candidate["best_period_days"]

    period = 1.0 / frequency
    plt.figure(figsize=(10, 5))
    plt.plot(period, power)
    plt.axvline(best_period, linestyle="--", label=f"Best P = {best_period:.5f} d")
    for p in candidate["top_periods"]:
        plt.axvline(p["period_days"], alpha=0.25)
    plt.xlabel("Period [days]")
    plt.ylabel("Lomb-Scargle power")
    plt.title("Periodogram with top period candidates")
    plt.legend()
    plt.grid(True)
    save_or_show_plot(PLOTS_DIR / "periodogram.png")


def phase_fold(jd, mag, period):
    return ((np.array(jd) - np.min(jd)) / period) % 1.0


def plot_phase_folded(candidate):
    lc = candidate["lightcurve"]
    period = candidate["best_period_days"]
    phase = phase_fold(lc["jd"], lc["mag_diff"], period)

    plt.figure(figsize=(10, 5))
    plt.errorbar(phase, lc["mag_diff"], yerr=lc["mag_diff_err"], fmt="o", markersize=5, capsize=2)
    plt.errorbar(phase + 1.0, lc["mag_diff"], yerr=lc["mag_diff_err"], fmt="o", markersize=5, alpha=0.5, capsize=2)
    plt.gca().invert_yaxis()
    plt.xlabel("Phase")
    plt.ylabel("Differential magnitude")
    plt.title(f"Phase-folded light curve | P = {period:.5f} days")
    plt.grid(True)
    save_or_show_plot(PLOTS_DIR / "phase_folded_lightcurve.png")

def run_general_variable_star_pipeline_quality_first():
    selected_frames, calibration_mode = prepare_science_frames()
    science_files = list_fits(SCIENCE_PATTERN)

    cadence_info, frame_times = cadence_diagnostics(science_files)

    first_data, first_header = get_image_data_header(science_files[0])
    print("First science image shape:", first_data.shape)
    print("Calibration mode:", calibration_mode)

    stars_df = initialize_reference_stars(first_data, first_header)
    print(f"Detected {len(stars_df)} usable stars in reference frame.")
    display(stars_df.head(30))
    plot_detected_stars(first_data, stars_df)

    catalog_placeholder = optional_catalog_crossmatch_placeholder(stars_df)

    aperture_radius, aperture_results = optimize_aperture_radius(science_files, stars_df)

    frame_df = compute_frame_quality(science_files, stars_df, aperture_radius)
    plot_frame_quality(frame_df)

    phot_df_raw = build_all_star_photometry(science_files, stars_df, frame_df, aperture_radius)
    phot_df = apply_star_level_sigma_clipping(phot_df_raw)

    star_summary = summarize_star_quality(phot_df)
    stable_count = int(star_summary.apply(is_stable_comparison_star, axis=1).sum())

    print("\nSTAR QUALITY SUMMARY")
    print("Stable comparison-star candidates:", stable_count)
    display(star_summary.head(40))

    plot_comparison_star_stability(star_summary)

    phot_df.to_csv(OUTPUT_DIR / "all_star_photometry_long.csv", index=False)
    star_summary.to_csv(OUTPUT_DIR / "star_quality_summary.csv", index=False)

    results, candidate_table, star_summary = rank_variable_candidates(phot_df, cadence_info)

    if len(results) == 0:
        print("\nFINAL INTERPRETATION")
        print("No reliable variable candidate found.")
        print("Reason: no stable comparison-star ensemble available with the current data.")

        candidate_table.to_csv(OUTPUT_DIR / "variable_candidate_ranking.csv", index=False)

        summary = {
            "search_target_field": SEARCH_TARGET,
            "filter": PREFERRED_FILTER,
            "calibration_mode": calibration_mode,
            "classification": "No reliable variable candidate found",
            "reason": "No stable comparison-star ensemble available with the current data",
            "n_frames": cadence_info["n_frames"],
            "time_baseline_days": cadence_info["time_baseline_days"],
            "median_cadence_minutes": cadence_info["median_cadence_minutes"],
            "stable_comparison_star_candidates": stable_count,
        }

        pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "analysis_summary.csv", index=False)

        return {
            "photometry": phot_df,
            "star_summary": star_summary,
            "candidate_table": candidate_table,
            "results": [],
            "summary": summary,
            "frame_quality": frame_df,
            "cadence": cadence_info,
            "aperture_results": aperture_results,
            "catalog_placeholder": catalog_placeholder,
        }
    best = results[0]

    candidate_table.to_csv(OUTPUT_DIR / "variable_candidate_ranking.csv", index=False)
    best["lightcurve"].to_csv(OUTPUT_DIR / "best_candidate_lightcurve.csv", index=False)

    print("\nVARIABLE CANDIDATE RANKING")
    display(candidate_table.head(30))

    print("\nFINAL BEST CANDIDATE")
    print("Candidate detection status: Variable candidate detected")
    print("Star:", best["star_id"])
    print("Comparison stars:", best["comparison_stars"])
    print("Clean points:", best["n_points"])
    print("Best period [days]:", best["best_period_days"])
    print("Amplitude [mag]:", best["amplitude_mag"])
    print("False alarm probability:", best["false_alarm_probability"])
    print("Boundary period?:", best["best_is_boundary_period"])
    print("One-day/cadence alias?:", best["best_is_one_day_alias"])
    print("Classification:", best["classification"])
    print("Reason:", best["classification_reason"])

    if best["classification"] == "Candidate found, but classification unreliable":
        final_wording = (
            "Candidate found, but classification unreliable due to limited clean observations, "
            "unstable comparison stars, suspicious amplitude, weak period evidence, boundary-period effects, "
            "or aliasing. Acquire more frames and improve photometry before assigning a class."
        )
    else:
        final_wording = f"Candidate found and classified as: {best['classification']}"

    print("\nFINAL INTERPRETATION")
    print(final_wording)

    summary = {
        "search_target_field": SEARCH_TARGET,
        "filter": PREFERRED_FILTER,
        "calibration_mode": calibration_mode,
        "selected_star_id": best["star_id"],
        "comparison_stars": ", ".join(best["comparison_stars"]),
        "n_points": best["n_points"],
        "best_period_days": best["best_period_days"],
        "amplitude_mag": best["amplitude_mag"],
        "false_alarm_probability": best["false_alarm_probability"],
        "best_is_boundary_period": best["best_is_boundary_period"],
        "best_is_one_day_alias": best["best_is_one_day_alias"],
        "classification": best["classification"],
        "classification_reason": best["classification_reason"],
        "final_interpretation": final_wording,
        "n_frames": cadence_info["n_frames"],
        "time_baseline_days": cadence_info["time_baseline_days"],
        "median_cadence_minutes": cadence_info["median_cadence_minutes"],
        "aperture_radius": aperture_radius,
        "stable_comparison_star_candidates": stable_count,
    }

    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "analysis_summary.csv", index=False)

    plot_candidate_on_image(first_data, stars_df, best)
    plot_lightcurve(best)
    plot_periodogram(best)
    plot_phase_folded(best)

    print("\nSAVED OUTPUTS")
    print(OUTPUT_DIR / "cadence_diagnostics.csv")
    print(OUTPUT_DIR / "aperture_optimization.csv")
    print(OUTPUT_DIR / "frame_quality.csv")
    print(OUTPUT_DIR / "all_star_photometry_long.csv")
    print(OUTPUT_DIR / "star_quality_summary.csv")
    print(OUTPUT_DIR / "variable_candidate_ranking.csv")
    print(OUTPUT_DIR / "best_candidate_lightcurve.csv")
    print(OUTPUT_DIR / "analysis_summary.csv")
    print(OUTPUT_DIR / "catalog_crossmatch_placeholder.csv")
    print(PLOTS_DIR)

    return {
        "photometry": phot_df,
        "star_summary": star_summary,
        "candidate_table": candidate_table,
        "results": results,
        "best": best,
        "summary": summary,
        "frame_quality": frame_df,
        "cadence": cadence_info,
        "aperture_results": aperture_results,
        "catalog_placeholder": catalog_placeholder,
    }

pipeline_outputs = run_general_variable_star_pipeline_quality_first()
pipeline_outputs["summary"]

"""Next step: keep this LCO pipeline as your FITS-processing pipeline, but test the same variable-star analysis logic on ZTF / ASAS-SN / TESS data for reliable classification."""