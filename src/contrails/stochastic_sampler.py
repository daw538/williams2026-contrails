###############################
### Daniel A. Williams 2025 ###
###############################
#
# Performs stochastic sampling of vertical profiles in ERA5 dataset.
#

import os, sys
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
repo_root = Path(__file__).resolve().parents[2]
os.chdir(repo_root)

import typer
import numpy as np
import xarray as xr
from typing import Optional
from dask.diagnostics.progress import ProgressBar

from cds_tools import era5
from contrails.namelist import load_or_exit, print_config_table

app = typer.Typer(no_args_is_help=True)

#####################################################
# #%% FUNCTIONS FOR PERFORMING STOCHASTIC SAMPLING
#####################################################

def sample_vertical_profiles(ds: xr.Dataset, var_name: str, N: int, seed: Optional[int] = None,
                             lat_bounds: tuple = (20.0, 55.0), lon_bounds: tuple = (-127.5, -52.5)) -> xr.Dataset:
	"""
	Randomly sample vertical profiles from a 3D variable in an xarray dataset.

	Parameters
	----------
	ds : xr.Dataset
	Dataset containing the variable of interest.
	var_name : str
	Name of the variable to sample (e.g., 'r').
	N : int
	Number of vertical profiles to sample.
	seed : int, optional
	Random seed for reproducibility.
	lat_bounds, lon_bounds : tuple
	Spatial box (min, max) to sample within. The legacy 2025-06-30 sample
	(oc_stochastic_samples_20250630.nc) used lat_bounds=(22.5, 52.5),
	lon_bounds=(-127.5, -57.5); the box size feeds the rng draws, so changing
	it changes the sampled points even with the same seed.

	Returns
	-------
	profiles : xr.DataArray
	A DataArray of shape (sample, level) containing N randomly selected vertical profiles.
	"""
	rng = np.random.default_rng(seed) # Initialise random seed
	ds_open_contrails = ds.sel(lat=slice(*lat_bounds), lon=slice(*lon_bounds))

	time_idx = rng.integers(0, len(ds_open_contrails['time']), size=N)
	lat_idx = rng.integers(0, len(ds_open_contrails['lat']), size=N)
	lon_idx = rng.integers(0, len(ds_open_contrails['lon']), size=N)

	# Sampled coordinates are exact grid points, so integer indexing (isel) is equivalent
	# to sel(method='nearest') — but gathers all N samples in a single dask graph, so each
	# zarr chunk is read at most once instead of once per sample. Missing values stay NaN.
	profiles = ds_open_contrails[var_name].isel(
		time=xr.DataArray(time_idx, dims='sample'),
		lat=xr.DataArray(lat_idx, dims='sample'),
		lon=xr.DataArray(lon_idx, dims='sample'),
	)
	with ProgressBar():
		profiles = profiles.compute()
	profiles = profiles.rename(sample='instance').expand_dims(location=['boundary']).transpose('instance', 'location', ...)
	return xr.Dataset({var_name: profiles})



#####################################################
# #%% NAMELIST CONFIGURATION
#####################################################

@dataclass
class StochasticSamplerConfig:
    """All options for a stochastic sampling run.

    Precedence: built-in defaults < namelist values < explicit CLI options.
    zarr_path is required (from CLI or namelist). Note the sampling box feeds
    the rng draws, so the box bounds must match the ones used to generate the
    reference sample (lat 22.5-52.5, lon -127.5 to -57.5 for the 2025-06-30
    manuscript sample) to reproduce the same points with the same seed.
    """
    zarr_path: str | None = None   # required
    var_name: str = 'r'
    n: int = 10  # namelist keys are case-insensitive, so the field is lowercase 'n' (CLI: --N)
    seed: int = 38
    lat_bounds: list[float] = field(default_factory=lambda: [20.0, 55.0])
    lon_bounds: list[float] = field(default_factory=lambda: [-127.5, -52.5])
    output_file: str | None = None


@app.command()
def run_stochastic_sampler(namelist_file: Optional[Path] = typer.Option(None, '--namelist', '-f', exists=True, file_okay=True, dir_okay=False,
                                                                        help='Optional Fortran-style namelist file with run options '
                                                                             '(see src/namelists/stochastic_sampler.nml). CLI options override it.'),
                           dry_run: bool = typer.Option(False, '--dry-run', help='Print the resolved configuration and exit without running.'),
                           zarr_path: Optional[str] = typer.Argument(None, help="ERA5 zarr store to sample from"),
                           var_name: Optional[str] = typer.Option(None, '--var-name', help="Variable key to sample"),
                           N: Optional[int] = typer.Option(None, '--N', help="Number of samples"),
                           seed: Optional[int] = typer.Option(None, '--seed', help="Random seed"),
                           lat_min: Optional[float] = typer.Option(None, help="Southern bound of the sampling box (deg N)"),
                           lat_max: Optional[float] = typer.Option(None, help="Northern bound of the sampling box (deg N)"),
                           lon_min: Optional[float] = typer.Option(None, help="Western bound of the sampling box (deg E)"),
                           lon_max: Optional[float] = typer.Option(None, help="Eastern bound of the sampling box (deg E)"),
                           output_file: Optional[str] = typer.Option(None,
                                                          help="Output NetCDF path (default: data/williams2026_contrails/oc_stochastic_climate_<var>_<date>.nc)")) -> None:
    """
    Sample vertical profiles from a dataset and save to a NetCDF file.
    """
    cli = {
        'zarr_path': zarr_path, 'var_name': var_name, 'n': N, 'seed': seed,
        'lat_bounds': [lat_min, lat_max] if lat_min is not None and lat_max is not None else None,
        'lon_bounds': [lon_min, lon_max] if lon_min is not None and lon_max is not None else None,
        'output_file': output_file,
    }
    config = load_or_exit(StochasticSamplerConfig, namelist_file, cli,
                          required=('zarr_path',), path_keys=('zarr_path',))
    # Scalar bound overrides apply even when only one side is given on the CLI
    if lat_min is not None:
        config.lat_bounds[0] = lat_min
    if lat_max is not None:
        config.lat_bounds[1] = lat_max
    if lon_min is not None:
        config.lon_bounds[0] = lon_min
    if lon_max is not None:
        config.lon_bounds[1] = lon_max
    print_config_table(config, namelist_file if namelist_file else 'CLI')
    if dry_run:
        typer.echo('Dry run: configuration OK, exiting without running.')
        return

    ds = xr.open_zarr(config.zarr_path, decode_timedelta=True)
    ds = era5.import_preprocess(ds)
    if config.var_name not in ds:
        raise ValueError(f"Variable '{config.var_name}' not found in {config.zarr_path}. Available: {list(ds.data_vars)}")
    print('Imported ERA5 Dataset')

    ds_random_profiles = sample_vertical_profiles(ds, config.var_name, config.n, config.seed,
                                                   lat_bounds=tuple(config.lat_bounds),
                                                   lon_bounds=tuple(config.lon_bounds))
    output_file = config.output_file
    if output_file is None:
        date_str = datetime.now().strftime('%Y%m%d')
        output_file = f'data/williams2026_contrails/oc_stochastic_climate_{config.var_name}_{date_str}.nc'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with ProgressBar():
        ds_random_profiles.to_netcdf(output_file, compute=True)
    print(f'Saved sampled profiles to {output_file}')
    return


#####################################################
# #%% Main script
#####################################################

if __name__ == "__main__":
    app()
