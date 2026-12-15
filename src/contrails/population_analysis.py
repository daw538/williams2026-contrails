###############################
### Daniel A. Williams 2025 ###
###############################
#
# Non-interactive runner for the key computational steps of
# notebooks/williams2026_contrails/population_analysis.ipynb:
#   1. Open ERA5 analysis data plus the triplet of contrail locations,
#      contrail-extracted climate and stochastically-extracted climate files.
#   2. Bin a prescribed variable by value and count occurrences per bin.
#   3. Run the two-sample Cramér-von Mises test per pressure level.
#   4. Compute Bayes factors for flat and derived priors and write the
#      lookup tables (CSV + NetCDF) for each prior.
#   5. Run the threshold-based classification test, printing the confusion
#      matrix and classification metrics.
#
# All run options are supplied through a Fortran-style namelist file, e.g.:
#   pixi run population-analysis            # uses src/namelists/population_analysis.nml
#   python src/contrails/population_analysis.py my_run.nml
# See src/namelists/population_analysis.nml for an example. Relative
# paths in the namelist are resolved against the repository root.
#

import json
import os
from dataclasses import dataclass
from pathlib import Path
repo_root = Path(__file__).resolve().parents[2]
os.chdir(repo_root)

import typer
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from rich.console import Console
from rich.table import Table

from cds_tools import era5
from contrails.namelist import load_or_exit, print_config_table

app = typer.Typer(no_args_is_help=True)
console = Console()

#####################################################
# #%% NAMELIST CONFIGURATION
#####################################################

@dataclass
class PopulationAnalysisConfig:
    """All options for a population analysis run, read from a namelist file."""
    var_name: str = 'r'
    era5_path: Path | None = None            # required
    contrail_locations: Path | None = None   # required
    contrail_climate: Path | None = None     # required
    stochastic_climate: Path | None = None   # required
    output_dir: Path = Path('data/williams2026_contrails/bayes_factors')
    bin_start: float = 0.0
    bin_stop: float = 170.0
    bin_step: float = 5.0
    seed: int = 38
    threshold: float = 0.5
    press_hi: float = 300.0
    press_lo: float = 200.0


REQUIRED_PATHS = ('era5_path', 'contrail_locations', 'contrail_climate', 'stochastic_climate')


def load_config(namelist_file: Path) -> PopulationAnalysisConfig:
    """Parse and validate a namelist file into a PopulationAnalysisConfig (shared namelist helpers)."""
    return load_or_exit(PopulationAnalysisConfig, namelist_file,
                        required=REQUIRED_PATHS, path_keys=REQUIRED_PATHS)


#####################################################
# #%% INPUT FILE LOADING (format normalisation)
#####################################################

# Legacy location labels used throughout the analysis pipeline
LEGACY_LOCATIONS = ['outer', 'boundary', 'inner']

# New six-point extraction format (contrail_extraction.EXTRACTION_POINT_LABELS):
# points in path order along the extended great circle — o1,b1,i1 around end 1,
# then i2,b2,o2 around end 2 ('b' points are the contrail endpoints themselves).
# Maps each point label to (legacy location label, end index).
SIX_POINT_TO_LEGACY = {
    'o1': ('outer', 0), 'b1': ('boundary', 0), 'i1': ('inner', 0),
    'i2': ('inner', 1), 'b2': ('boundary', 1), 'o2': ('outer', 1),
}


def load_locations(path: Path) -> xr.Dataset:
    """Load contrail locations/points file; renames the 'point' dim to 'location' if needed."""
    ds = xr.open_dataset(path)
    if 'point' in ds.dims:
        ds = ds.rename(point='location')
    for coord in ['lat', 'lon']:
        if coord not in ds:
            console.print(f'[bold red]Error:[/] {path} has no {coord!r} variable.')
            raise typer.Exit(code=1)
    return ds


def load_contrail_climate(path: Path, var_name: str) -> xr.Dataset:
    """Load contrail-extracted climate, normalised to the legacy layout
    (instance, location in {outer, boundary, inner}, press).

    The new six-point format (instance=53474, location=[o1,b1,i1,i2,b2,o2]) is
    reshaped to the legacy endpoint layout (instance=2*N, location=[outer,
    boundary, inner]) by interleaving the two ends: even instances come from
    end 1 (o1,b1,i1), odd instances from end 2 (i2,b2,o2).
    """
    ds = xr.open_dataset(path)
    if var_name not in ds:
        console.print(f"[bold red]Error:[/] variable '{var_name}' not found in contrail climate file "
                      f"({path}). Available: {list(ds.data_vars)}")
        raise typer.Exit(code=1)
    if 'point' in ds.dims:
        ds = ds.rename(point='location')
    if 'location' not in ds.coords:
        console.print(f'[bold red]Error:[/] no location/point coordinate in {path}.')
        raise typer.Exit(code=1)
    locs = list(ds['location'].values)
    if set(locs) == set(LEGACY_LOCATIONS):
        return ds  # already legacy format
    if set(locs) == set(SIX_POINT_TO_LEGACY):
        arr = ds[var_name]
        n = ds.sizes['instance']
        out = np.empty((2 * n, len(LEGACY_LOCATIONS), arr.sizes['press']), dtype=np.float64)
        for li, legacy in enumerate(LEGACY_LOCATIONS):
            end0 = next(p for p, (l, e) in SIX_POINT_TO_LEGACY.items() if l == legacy and e == 0)
            end1 = next(p for p, (l, e) in SIX_POINT_TO_LEGACY.items() if l == legacy and e == 1)
            out[0::2, li, :] = arr.sel(location=end0).values
            out[1::2, li, :] = arr.sel(location=end1).values
        return xr.Dataset(
            {var_name: (['instance', 'location', 'press'], out)},
            coords={'instance': np.arange(2 * n), 'location': LEGACY_LOCATIONS,
                    'press': arr['press'].values},
        )
    console.print(f'[bold red]Error:[/] unrecognised location labels in {path}: {locs}. '
                  f'Expected {LEGACY_LOCATIONS} or {list(SIX_POINT_TO_LEGACY)}.')
    raise typer.Exit(code=1)


def load_stochastic_climate(path: Path, var_name: str) -> xr.Dataset:
    """Load stochastically-extracted climate; ensures an 'instance' coordinate exists."""
    ds = xr.open_dataset(path)
    if var_name not in ds:
        console.print(f"[bold red]Error:[/] variable '{var_name}' not found in stochastic climate file "
                      f"({path}). Available: {list(ds.data_vars)}")
        raise typer.Exit(code=1)
    if 'instance' not in ds.coords:
        ds = ds.assign_coords(instance=np.arange(ds.sizes['instance']))
    return ds


#####################################################
# #%% BINNING
#####################################################

def calculate_bin_counts(data: xr.Dataset, var_name: str, bin_bounds: np.ndarray) -> xr.Dataset:
    """Count non-NaN occurrences of `var_name` per value bin along the instance dim."""
    return data.groupby_bins(var_name, bins=bin_bounds).count(dim="instance").fillna(0)


#####################################################
# #%% STATISTICAL TESTS
#####################################################

def stats_test(sample_A, sample_B, test='ks', **kwargs):
    if test == 'ks':
        results = stats.ks_2samp(sample_A, sample_B,
                    alternative='two-sided',
                    method='auto', axis=0,
                    nan_policy='omit',
                    keepdims=False)
        return results.statistic, results.pvalue
    elif test == 'cvm':
        results =  stats.cramervonmises_2samp(sample_A, sample_B,
                    method='auto', axis=0,
                    nan_policy='omit',
                    keepdims=False)
        return results.statistic, results.pvalue
    else:
        raise ValueError("Unsupported test type. Use 'ks' for Kolomogorov-Smirnov or 'cvm' for Cramér-Von Mises test.")


def perform_statistical_test(sample_A, sample_B, test='ks', coord_dim='press'):
    results = xr.apply_ufunc(
        lambda a, b: stats_test(a, b, test),
        sample_A, sample_B,
        input_core_dims=[['instance'], ['instance']],
        output_core_dims=[[], []],
        vectorize=True,
        exclude_dims=set(('instance',)),  # Exclude the instance dimension since we're sampling along it
    )

    results_ds = xr.Dataset({
        'score': (coord_dim, results[0].data),
        'p_value': (coord_dim, results[1].data)
    }, coords={coord_dim: sample_A[coord_dim]})
    return results_ds.drop_vars('location')


#####################################################
# #%% BAYES FACTORS / LOOKUP TABLES
#####################################################

def calculate_bayes_factors(likelihood, prior, evidence):
    """
    Calculate Bayes factors for each bin.

    likelihood: DataFrame of likelihoods (contrail counts)
    prior: DataFrame of prior probabilities (background counts)
    evidence: Evidence value (normalization constant)
    """
    bayes_factors = (likelihood * prior) / evidence
    bayes_factors = bayes_factors.where(~np.isinf(bayes_factors), 0)
    return bayes_factors


def lookup_contrail_probability(
    lookup: xr.Dataset,
    pressure: xr.DataArray | np.ndarray | float,
    rh: xr.DataArray | np.ndarray | float,
    var_name: str = 'r'
) -> xr.DataArray:
    """
    Vectorised lookup of contrail probability using exact pressure match
    and nearest value bin, preserving input broadcasting.

    Parameters
    ----------
    lookup : xr.Dataset
        Dataset with:
        - var_name : probability values (dims: press, <var_name>_bins)
        - press : 1D pressure levels
        - <var_name>_bins : 1D array of bin midpoints
    pressure : float, array-like, or xr.DataArray
        Exact pressure(s) to look up.
    rh : float, array-like, or xr.DataArray
        Variable value(s) to look up (nearest bin midpoint).
    var_name : str
        Name of the binned variable in `lookup`.

    Returns
    -------
    xr.DataArray
        Probabilities with the same shape as the broadcasted inputs.
        NaN where the value is outside bin range or pressure not found.
    """
    bins_coord = f'{var_name}_bins'
    # Convert to DataArrays
    pressure = xr.DataArray(pressure)
    rh = xr.DataArray(rh)

    # Broadcast to common shape
    pressure_b, rh_b = xr.broadcast(pressure, rh)
    shape = pressure_b.shape
    coords = pressure_b.coords  # preserves broadcasted coords
    dims = pressure_b.dims[::-1]

    # Flatten for elementwise indexing
    pressure_flat = pressure_b.values.ravel()
    rh_flat = rh_b.values.ravel()

    press_vals = lookup.press.values
    r_bins_vals = lookup[bins_coord].values

    # Exact pressure lookup (works for decreasing arrays)
    press_indexer = pd.Index(press_vals).get_indexer(pressure_flat)

    # Nearest value bin
    rbin_idx_flat = np.abs(r_bins_vals[:, None] - rh_flat[None, :]).argmin(axis=0)

    # Valid mask: pressure found & value within range
    valid = (press_indexer != -1) & (rh_flat >= r_bins_vals.min()) & (rh_flat <= r_bins_vals.max())

    # Initialize output
    out_flat = np.full_like(pressure_flat, np.nan, dtype=float)

    if np.any(valid):
        out_flat[valid] = lookup[var_name].isel(
            press=xr.DataArray(press_indexer[valid]),
            **{bins_coord: xr.DataArray(rbin_idx_flat[valid])}
        ).values

    # Reshape back to broadcasted shape
    out = out_flat.reshape(shape)
    return xr.DataArray(out.T, coords=coords, dims=dims)


#####################################################
# #%% CLASSIFICATION
#####################################################

def thresholded_binarise(arr, alpha: float = 0.5):
    """
    Binarise an array-like or xarray.DataArray of values between 0 and 1 using a custom threshold.
    Passes through NaN values without modification.
    """
    # Handle xarray.DataArray (preserve coords and dims)
    if isinstance(arr, xr.DataArray):
        vals = arr.values
        binarised = np.where(np.isnan(vals), np.nan, (vals >= alpha))
        return xr.DataArray(binarised, coords=arr.coords, dims=arr.dims)

    # Fallback for numpy arrays / array-like
    arr_np = np.asarray(arr)
    return np.where(np.isnan(arr_np), np.nan, (arr_np >= alpha))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Compute the confusion matrix for two binary arrays.

    Returns
    -------
    np.ndarray
        2x2 array [[TN, FP], [FN, TP]].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Calculate TP, FP, FN, TN using vectorised operations
    TP = np.sum((y_pred == 1) & (y_true == 1))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))

    return np.array([[TN, FP], [FN, TP]])


def fbeta_score(precision, recall, beta=1.0):
    """
    Calculate the F-beta score given precision, recall, and beta.
    F1 score is a special case where beta=1.
    """
    if (precision + recall) == 0:
        return 0.0
    return (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall)


def classification_metrics(cm, f_beta = None):
    """
    Calculate precision, recall, specificity, accuracy and NPV from a confusion
    matrix of the form [[TN, FP], [FN, TP]]. All divisions are safe (return
    NaN when the denominator is zero).
    """
    tn, fp, fn, tp = cm.ravel()
    # Precision / Positive Predictive Value (PPV)
    positive_predictive_value = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    # Negative Predictive Value (NPV)
    negative_predictive_value = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    # Recall / Sensitivity (SEN) / True Positive Rate (TPR)
    true_positive_rate = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    # Specificity (SPC) / True Negative Rate (TNR)
    true_negative_rate = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    # Accuracy (ACC)
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else np.nan

    stats_dict = {
          'tp': tp,
          'fp': fp,
          'fn': fn,
          'tn': tn,
          'ppv': positive_predictive_value,
          'npv': negative_predictive_value,
          'tpr': true_positive_rate,
          'tnr': true_negative_rate,
          'acc': accuracy,
           }

    if f_beta is not None:
        fbeta = fbeta_score(positive_predictive_value, true_positive_rate, beta=f_beta)
        stats_dict['fbeta'] = fbeta

    return stats_dict


#####################################################
# #%% RICH OUTPUT HELPERS
#####################################################

def print_bounds_table(ds_era5, ds_extraction_locations, ds_random_profiles):
    table = Table(title="Dataset spatial bounds")
    for col in ['Dataset', 'Min Lat', 'Max Lat', 'Min Lon', 'Max Lon']:
        table.add_column(col, justify='right' if col != 'Dataset' else 'left')
    rows = [
        ('ERA5 Data', ds_era5.lat.min().item(), ds_era5.lat.max().item(), ds_era5.lon.min().item(), ds_era5.lon.max().item()),
        ('Contrail Extractions', ds_extraction_locations.lat.values.flatten().min().item(),
         ds_extraction_locations.lat.values.flatten().max().item(),
         ds_extraction_locations.lon.values.flatten().min().item(),
         ds_extraction_locations.lon.values.flatten().max().item()),
        ('Random Profiles', ds_random_profiles.lat.values.flatten().min().item(),
         ds_random_profiles.lat.values.flatten().max().item(),
         ds_random_profiles.lon.values.flatten().min().item(),
         ds_random_profiles.lon.values.flatten().max().item()),
    ]
    for name, min_lat, max_lat, min_lon, max_lon in rows:
        table.add_row(name, f'{min_lat:.6f}', f'{max_lat:.6f}', f'{min_lon:.6f}', f'{max_lon:.6f}')
    console.print(table)


def print_statistical_test_table(test_results_cvm):
    table = Table(title="Cramér-von Mises two-sample test: contrail boundary vs stochastic samples (per pressure level)")
    for col in ['press (hPa)', 'CvM score', 'CvM p-value']:
        table.add_column(col, justify='right')
    press = test_results_cvm.press.values
    for i, p in enumerate(press):
        table.add_row(
            f'{p:g}',
            f'{test_results_cvm.score.values[i]:.6g}',
            f'{test_results_cvm.p_value.values[i]:.6g}',
        )
    console.print(table)


def print_section(title: str) -> None:
    """Print a blank line followed by a section rule, separating output sections."""
    console.print()
    console.rule(title)


def print_confusion_matrix(cm, title='Confusion Matrix'):
    tn, fp, fn, tp = cm.ravel()
    table = Table(title=title)
    table.add_column('', style='bold')
    table.add_column('Predicted Positive', justify='right')
    table.add_column('Predicted Negative', justify='right')
    table.add_row('Actual Positive', f'{tp:,}', f'{fn:,}')
    table.add_row('Actual Negative', f'{fp:,}', f'{tn:,}')
    console.print(table)


def print_metrics_table(metrics, roc_auc, pr_auc):
    table = Table(title="Classification metrics")
    table.add_column('Metric')
    table.add_column('Value', justify='right')
    table.add_row('TP', f"{metrics['tp']:,}")
    table.add_row('FP', f"{metrics['fp']:,}")
    table.add_row('FN', f"{metrics['fn']:,}")
    table.add_row('TN', f"{metrics['tn']:,}")
    table.add_row('Precision (PPV)', f"{metrics['ppv']:.3f}")
    table.add_row('Neg. Pred. Val. (NPV)', f"{metrics['npv']:.3f}")
    table.add_row('Recall (TPR)', f"{metrics['tpr']:.3f}")
    table.add_row('Specificity (TNR)', f"{metrics['tnr']:.3f}")
    table.add_row('Accuracy (ACC)', f"{metrics['acc']:.3f}")
    table.add_row('F1 Score', f"{metrics['fbeta']:.3f}")
    table.add_row('ROC AUC', f'{roc_auc:.4f}')
    table.add_row('PR AUC', f'{pr_auc:.4f}')
    console.print(table)


#####################################################
# #%% MAIN COMMAND
#####################################################

@app.command()
def run_population_analysis(
    namelist_file: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False,
                                         help='Fortran-style namelist file holding all run options '
                                              '(see src/namelists/population_analysis.nml).'),
    dry_run: bool = typer.Option(False, '--dry-run',
                                 help='Parse and validate the namelist, print the resolved '
                                      'configuration, and exit without running the analysis.'),
    metrics_json: Path | None = typer.Option(None, '--metrics-json',
                                             help='Write the confusion-matrix counts and classification '
                                                  'metrics to this JSON file (used by run_pipeline.py).'),
) -> None:
    """
    Run the key computational steps of population_analysis.ipynb non-interactively:
    binning, two-sample statistical tests, Bayes-factor lookup tables (flat and
    derived priors), and threshold-based classification metrics.

    All options come from the NAMELIST_FILE argument.
    """
    config = load_config(namelist_file)
    print_config_table(config, namelist_file)
    if dry_run:
        console.print('[bold]Dry run:[/] configuration OK, exiting without running.')
        return

    # Unpack config for the pipeline below
    var_name = config.var_name
    era5_path = config.era5_path
    contrail_locations = config.contrail_locations
    contrail_climate = config.contrail_climate
    stochastic_climate = config.stochastic_climate
    output_dir = config.output_dir
    bin_start = config.bin_start
    bin_stop = config.bin_stop
    bin_step = config.bin_step
    seed = config.seed
    threshold = config.threshold
    press_hi = config.press_hi
    press_lo = config.press_lo

    # ---- 1. Open data -------------------------------------------------------
    print_section('[bold]1. Opening data')
    if era5_path.suffix == '.zarr' or era5_path.is_dir():
        ds_era5 = xr.open_zarr(era5_path, decode_timedelta=True)
    else:
        ds_era5 = xr.open_dataset(era5_path, decode_timedelta=True)
    ds_era5 = era5.import_preprocess(ds_era5)

    ds_extraction_3pt = load_contrail_climate(contrail_climate, var_name)
    ds_extraction_locations = load_locations(contrail_locations)
    ds_random_profiles = load_stochastic_climate(stochastic_climate, var_name)

    for name, ds, path in [('contrail climate', ds_extraction_3pt, contrail_climate),
                           ('stochastic climate', ds_random_profiles, stochastic_climate)]:
        if 'boundary' not in ds.location.values:
            console.print(f"[bold red]Error:[/] location 'boundary' not found in {name} file "
                          f"({path}). Available: {list(ds.location.values)}")
            raise typer.Exit(code=1)
    for loc in ['inner', 'outer']:
        if loc not in ds_extraction_3pt.location.values:
            console.print(f"[bold red]Error:[/] location '{loc}' not found in contrail climate file "
                          f"({contrail_climate}). Available: {list(ds_extraction_3pt.location.values)}")
            raise typer.Exit(code=1)

    N_samples = ds_extraction_3pt.instance.size
    console.print(f'Number of contrail endpoints extracted: {N_samples}')
    print_bounds_table(ds_era5, ds_extraction_locations, ds_random_profiles)

    # ---- 2. Binning ---------------------------------------------------------
    print_section('[bold]2. Binning')
    bin_bounds = np.arange(bin_start, bin_stop + 1, bin_step)
    binned_rh_counts_from_extractions = calculate_bin_counts(ds_extraction_3pt, var_name, bin_bounds)
    binned_rh_counts_from_random_prof = calculate_bin_counts(ds_random_profiles, var_name, bin_bounds)
    console.print(f'Bins: {bin_bounds[0]:g} to {bin_bounds[-1]:g} in steps of {bin_step:g} '
                  f'({len(bin_bounds) - 1} bins)')

    # ---- 3. Statistical test -------------------------------------------------
    print_section('[bold]3. Cramér-von Mises two-sample test (contrail boundary vs stochastic)')
    np.random.seed(seed)
    idx_rand = np.random.choice(N_samples, size=N_samples, replace=False)
    sample_A = ds_extraction_3pt.sel(location='boundary')[var_name].sel(instance=idx_rand)
    sample_B = ds_random_profiles.sel(location='boundary')[var_name].sel(instance=idx_rand)

    test_results_cvm = perform_statistical_test(sample_A, sample_B, test='cvm', coord_dim='press')
    print_statistical_test_table(test_results_cvm)

    # ---- 4. Bayes factors + lookup tables -----------------------------------
    print_section('[bold]4. Bayes factors and lookup tables')
    # Normalise binned counts to empirical distributions:
    # likelihood = P(r_bin | contrail boundary), evidence = P(r_bin) from random profiles
    binned_counts_from_extractions_norm = (binned_rh_counts_from_extractions / N_samples)
    binned_counts_from_random_prof_norm = (binned_rh_counts_from_random_prof / N_samples)

    # Priors for contrail occurrence, P(contrail):
    # Flat prior: uniform 1/N_press across pressure levels and bins
    pressure_normalisation_factor = len(ds_era5.press)
    flat_prior = 1.0 / pressure_normalisation_factor
    ds_flat_prior = xr.full_like(binned_counts_from_random_prof_norm, flat_prior)
    # Derived prior using per-pressure-level Cramér-von Mises statistic, normalised to sum to 1
    normalised_score = test_results_cvm.score / test_results_cvm.score.sum()
    ds_contrail_prior = normalised_score + xr.zeros_like(ds_flat_prior)
    ds_priors = {'flat': ds_flat_prior, 'derived': ds_contrail_prior}

    # Bayes factors for each prior variant: BF = P(r_bin | contrail) * P(contrail) / P(r_bin)
    ds_results = {}
    for prior_name, ds_prior in ds_priors.items():
        ds_results[prior_name] = calculate_bayes_factors(
            binned_counts_from_extractions_norm, ds_prior, binned_counts_from_random_prof_norm)

    output_dir.mkdir(parents=True, exist_ok=True)
    name_prefix = f'bayes_factors_{var_name}_'
    ds_lookup_tables = {}
    for prior_name, ds_results_prior in ds_results.items():
        # Reallocate the bin midpoints to the r_bins coordinate for easier lookup
        ds_lookup = ds_results_prior.sel(location='boundary')
        intervals = pd.IntervalIndex(ds_lookup[f'{var_name}_bins'].values)
        ds_lookup[f'{var_name}_bins'] = (intervals.left.values + intervals.right.values) * 0.5
        ds_lookup_tables[prior_name] = ds_lookup
        df_bayes = ds_lookup[var_name].to_pandas().T
        csv_path = output_dir / f'{name_prefix}{prior_name}.csv'
        nc_path = output_dir / f'{name_prefix}{prior_name}.nc'
        df_bayes.to_csv(csv_path, index=True)
        ds_lookup.drop_vars('location')[var_name].to_netcdf(nc_path)
        console.print(f"Wrote lookup table for prior '{prior_name}': [green]{csv_path}[/] and [green]{nc_path}[/]")

    # Default (derived-prior) lookup, as used by the classification step
    ds_contrail_probability_lookup = ds_lookup_tables['derived']

    # ---- 5. Classification ---------------------------------------------------
    print_section('[bold]5. Classification test')
    rh_sel = ds_extraction_3pt.sel(press=slice(press_hi, press_lo))
    # Use lookup table to convert variable values to contrail probabilities for all instances
    probability = lookup_contrail_probability(
        ds_contrail_probability_lookup, rh_sel.press, rh_sel[var_name],
        var_name=var_name).dropna(dim='instance', how='any')
    binarised_probs = thresholded_binarise(probability, alpha=threshold)

    y_true = binarised_probs.sel(location='inner').values
    y_probs = probability.sel(location='outer').values

    assert y_true.shape == y_probs.shape
    y_true = y_true.ravel()
    y_probs = y_probs.ravel()

    # Filter NaN values so the confusion matrix is well defined
    valid = np.isfinite(y_true) & np.isfinite(y_probs)
    y_true = y_true[valid]
    y_probs = y_probs[valid]
    y_pred = (y_probs >= threshold).astype(int)

    console.print(f'Classification slice: press {press_hi:g} to {press_lo:g} hPa, '
                  f'threshold = {threshold}, {y_true.size:,} valid samples '
                  f'(locations: true = inner, scores = outer)')

    # Confusion matrix and metrics at the chosen threshold
    cm = confusion_matrix(y_true, y_pred)
    print_confusion_matrix(cm, title=f'Confusion Matrix (threshold = {threshold})')
    metrics = classification_metrics(cm, f_beta=1.0)

    # Metrics over all unique probability thresholds (ROC/PR sweep)
    thresholds = np.sort(np.unique(y_probs))[::-1]
    roc_thresholds = np.concatenate(([np.inf], thresholds))
    tab_metrics = []
    for t in roc_thresholds:
        y_pred_i = np.asarray(thresholded_binarise(y_probs, alpha=t))
        cm_i = confusion_matrix(y_true, y_pred_i)
        stats_i = ({'bin_thresh': t} | classification_metrics(cm_i, f_beta=1.0)).values()
        tab_metrics.append(stats_i)
    df_stats = pd.DataFrame(tab_metrics, columns=['bin_thresh', 'tp', 'fp', 'fn', 'tn',
                                                  'ppv', 'npv', 'tpr', 'tnr', 'acc', 'fbeta'])
    finite = np.isfinite(df_stats['ppv'].values) & np.isfinite(df_stats['tpr'].values) & np.isfinite(df_stats['tnr'].values)
    # ROC AUC: trapezoid over (FPR, TPR) — the correct convention for a ROC curve
    roc_auc_homebrew = float(np.trapezoid(df_stats['tpr'].values[finite], (1 - df_stats['tnr'].values)[finite]))
    # PR AUC: average precision, i.e. the step-function integral sum(dR * P) over
    # points sorted by recall. A PR curve is a step function, so the trapezoid
    # (the ROC convention) under-counts the high-precision low-recall corner.
    d = df_stats[finite].sort_values('tpr')
    recall = d['tpr'].to_numpy()
    precision = d['ppv'].to_numpy()
    pr_auc_homebrew = float(np.sum((recall - np.concatenate(([0.0], recall[:-1]))) * precision))

    console.print()
    print_metrics_table(metrics, roc_auc_homebrew, pr_auc_homebrew)

    if metrics_json is not None:
        metrics_out = {
            'counts': {k: int(metrics[k]) for k in ('tp', 'fp', 'fn', 'tn')},
            'metrics': {
                'ppv': float(metrics['ppv']), 'npv': float(metrics['npv']),
                'tpr': float(metrics['tpr']), 'tnr': float(metrics['tnr']),
                'acc': float(metrics['acc']), 'f1': float(metrics['fbeta']),
                'roc_auc': float(roc_auc_homebrew), 'pr_auc': float(pr_auc_homebrew),
            },
            'n_samples': int(y_true.size),
            'threshold': float(threshold),
            'var_name': var_name,
        }
        metrics_json.parent.mkdir(parents=True, exist_ok=True)
        metrics_json.write_text(json.dumps(metrics_out, indent=2))
        console.print(f'Metrics written to [green]{metrics_json.resolve()}[/]')

    print_section('[bold]Done')
    console.print(f'Lookup tables written to [green]{output_dir.resolve()}[/]')


def main():
    app()


if __name__ == "__main__":
    main()
