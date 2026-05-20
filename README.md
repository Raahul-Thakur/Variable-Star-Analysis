# Variable Star Analysis

This project is a Python pipeline for detecting and evaluating variable star candidates from astronomical FITS images. It uses Las Cumbres Observatory (LCO) imaging data, performs aperture photometry across multiple frames, builds differential light curves, searches for periodicity, and applies conservative quality checks before assigning a classification.

The goal was not just to find a candidate, but to avoid overclaiming when the data quality or cadence was not strong enough for a reliable variable-star classification.

## What This Project Does

The main script, `variable_star_analysis.py`, runs a full quality-first variable star workflow:

1. Searches and downloads LCO frames for the `RR Lyrae` field.
2. Filters frames by common telescope, site, instrument, and the preferred `ip` filter.
3. Uses LCO reduced `e91` FITS frames as the calibrated science images.
4. Extracts observation times from FITS headers and computes cadence diagnostics.
5. Detects stars in a reference image with `DAOStarFinder`.
6. Uses WCS coordinates, when available, to match the same stars across frames.
7. Refines star centroids and performs aperture photometry with sky-annulus background subtraction.
8. Tests several aperture radii and selects the radius with the lowest median stellar scatter.
9. Applies frame-level quality checks for source count, background level, centroid shift, and instrumental zero-point consistency.
10. Applies star-level sigma clipping and summarizes photometric quality for every detected star.
11. Selects stable comparison stars for ensemble differential photometry.
12. Builds differential light curves for candidate stars.
13. Runs Lomb-Scargle period analysis with alias and boundary-period checks.
14. Ranks variable-star candidates and applies conservative classification rules.
15. Saves CSV diagnostics and plots for review.

## Current Dataset and Result

The included output files show a run on a sparse LCO dataset:

- Target field: `RR Lyrae`
- Filter: `ip`
- Calibration mode: `lco_reduced_e91`
- Frames analyzed: `16`
- Time baseline: about `29.03` days
- Median cadence: about `38.19` minutes
- Selected aperture radius: `8.0` pixels
- Stable comparison-star candidates: `48`

The top-ranked candidate was:

- Star ID: `star_069`
- Comparison stars: `star_020`, `star_023`, `star_040`, `star_058`, `star_070`, `star_004`, `star_051`, `star_010`
- Clean observations: `11`
- Best period: about `0.04049` days
- Amplitude: about `1.40` mag

Final interpretation:

> Candidate found, but classification unreliable.

This is intentional. The pipeline detected a possible variable candidate, but only 11 clean observations passed the quality filters. Because the script requires at least 20 clean observations for stronger classification confidence, it avoids assigning an overconfident class.

## Project Structure

```text
.
|-- variable_star_analysis.py
|-- requirements.txt
|-- README.md
|-- Linkedin and Script.txt
`-- Outputs/
    |-- all_star_photometry_long.csv
    |-- analysis_summary.csv
    |-- aperture_optimization.csv
    |-- best_candidate_lightcurve.csv
    |-- cadence_diagnostics.csv
    |-- catalog_crossmatch_placeholder.csv
    |-- frame_quality.csv
    |-- star_quality_summary.csv
    |-- variable_candidate_ranking.csv
    `-- Plots/
        |-- candidate_lightcurve.png
        |-- comparison_star_stability.png
        |-- detected_stars.png
        |-- frame_quality_background.png
        |-- frame_quality_centroid_shift.png
        |-- periodogram.png
        |-- phase_folded_lightcurve.png
        `-- selected_candidate_and_comps.png
```

## Key Outputs

- `Outputs/analysis_summary.csv`: final project-level result and interpretation.
- `Outputs/cadence_diagnostics.csv`: frame count, time baseline, and cadence statistics.
- `Outputs/aperture_optimization.csv`: tested aperture radii and scatter values.
- `Outputs/frame_quality.csv`: per-frame quality checks and rejection flags.
- `Outputs/all_star_photometry_long.csv`: long-format photometry table for all measured stars.
- `Outputs/star_quality_summary.csv`: per-star stability and photometric quality metrics.
- `Outputs/variable_candidate_ranking.csv`: ranked candidate variables with periods, amplitudes, scores, and warnings.
- `Outputs/best_candidate_lightcurve.csv`: differential light curve for the selected best candidate.
- `Outputs/Plots/`: diagnostic plots for detected stars, quality checks, period search, and light curves.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The script uses the LCO archive API. Set your LCO credentials before running if you want to download frames directly:

```bash
set LCO_USERNAME=your_username
set LCO_PASSWORD=your_password
```

On macOS/Linux, use:

```bash
export LCO_USERNAME=your_username
export LCO_PASSWORD=your_password
```

## Running the Pipeline

Run the main script:

```bash
python variable_star_analysis.py
```

The script is written in a notebook-style format and uses `display(...)` for some tables. If running outside a notebook, use IPython/Jupyter or replace those calls with `print(...)`.

By default, the pipeline creates:

- `data/science/` for downloaded FITS files
- `outputs/` for generated CSV files
- `outputs/plots/` for generated plots

On Windows, these correspond to the existing `Outputs/` folder because the filesystem is case-insensitive.

## Methods Used

- FITS image handling with Astropy
- WCS-based source matching
- DAO star detection
- Circular aperture photometry
- Sky-annulus background subtraction
- Photometric uncertainty estimation
- Frame-level quality control
- Sigma clipping
- Ensemble differential photometry
- Lomb-Scargle period search
- Alias and boundary-period checks
- Rule-based conservative variable-star classification

## Main Takeaway

The pipeline successfully turns FITS images into scientifically reviewable variable-star candidate results. The most important outcome is that it detects a promising candidate while clearly reporting that the classification is unreliable because the dataset has too few clean observations.

In other words: the code finds the signal, but the quality checks prevent a weak dataset from becoming an overconfident claim.
