###############################
### Daniel A. Williams 2025 ###
###############################
#
# Extracts ERA5 variables at saved contrail extraction points. Reads a locations
# NetCDF written by contrail_sampler.py (six labelled extraction points + image
# time per contrail) and interpolates any variable from any ERA5 zarr store onto
# those points, so new fields can be pulled without re-running contrail tagging.
#

import os, sys
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
repo_root = Path(__file__).resolve().parents[2]
os.chdir(repo_root)

import typer
from typing import Optional
import numpy as np
import xarray as xr
from dask.diagnostics.progress import ProgressBar

from cds_tools import era5
from contrails.namelist import load_or_exit, print_config_table

app = typer.Typer(no_args_is_help=True)

#####################################################
# #%% FUNCTIONS FOR DEFERRED CLIMATE EXTRACTION
#####################################################

def extract_variables_at_points(locations_ds: xr.Dataset, zarr_paths: list, var_names: Optional[list] = None) -> xr.Dataset:
	"""
	Interpolate ERA5 variables from each zarr store at all saved contrail extraction points.

	All (instance, location) pairs are flattened onto a single flat dimension and each
	variable is extracted with one vectorised xarray interpolation, so within a single
	dask graph each zarr chunk is read at most once — unlike per-image/per-feature
	interpolation, which re-read the same chunks many times.

	Handles both pressure-level (3D: time x press x lat x lon) and single-level
	(2D: time x lat x lon) variables. Output variables use the dim order
	(instance, location, press) for 3D and (instance, location) for 2D, matching the
	older sample files and the analysis notebooks.
	"""
	# Older points files used 'point' as the dim name; accept and rename for consistency
	if 'location' not in locations_ds and 'point' in locations_ds:
		locations_ds = locations_ds.rename(point='location')
	for coord in ['lat', 'lon', 'time', 'instance', 'location']:
		if coord not in locations_ds:
			raise ValueError(f"Locations dataset must contain '{coord}'. Expected output of contrail_sampler.py.")
	for var in ['lat', 'lon']:
		if locations_ds[var].dims != ('instance', 'location'):
			raise ValueError(f"'{var}' must have dims ('instance', 'location'), got {locations_ds[var].dims}.")
	n_inst = locations_ds.sizes['instance']
	n_loc = locations_ds.sizes['location']
	if n_inst == 0 or n_loc == 0:
		raise ValueError('Locations dataset contains no instances/locations.')
	loc_labels = locations_ds['location'].values

	# Flatten (instance, location) pairs into one flat dim, instance-major order
	lat_da = xr.DataArray(locations_ds['lat'].values.reshape(-1), dims='flat')
	lon_da = xr.DataArray(locations_ds['lon'].values.reshape(-1), dims='flat')
	time_da = xr.DataArray(np.repeat(locations_ds['time'].values, n_loc), dims='flat')
	inst_flat = np.repeat(locations_ds['instance'].values, n_loc)

	ds_out = None
	for zarr_path in zarr_paths:
		ds = era5.import_preprocess(xr.open_zarr(zarr_path, decode_timedelta=True))
		vars_to_extract = var_names if var_names else list(ds.data_vars)
		for var in vars_to_extract:
			if var not in ds:
				raise ValueError(f"Variable '{var}' not found in {zarr_path}. Available: {list(ds.data_vars)}")
			if ds_out is not None and var in ds_out:
				raise ValueError(f"Variable '{var}' appears in more than one zarr store; extract them separately.")
			# Single vectorised interpolation over all points: linear in time (hourly data,
			# image times fall within the hour), then linear in lat/lon at each point.
			ext = ds[var].interp(time=time_da, lat=lat_da, lon=lon_da, method='linear')
			with ProgressBar():
				ext = ext.compute()
			# Source zarrs are float32; interpolation can upcast, so enforce float32 output
			ext = ext.astype(np.float32)
			# Restore the (instance, location) structure; the flat order is instance-major
			# with all n_loc locations per instance, so unstacking introduces no gaps.
			ext = ext.assign_coords(instance=('flat', inst_flat),
									 location_label=('flat', np.tile(loc_labels, n_inst)))
			ext = ext.set_index(flat=['instance', 'location_label']).unstack('flat')
			# unstack sorts the location labels alphabetically; restore path order
			ext = ext.sel(location_label=list(loc_labels)).rename(location_label='location')
			# Consistent dim order with the older sample files: (instance, location, press)
			ext = ext.transpose('instance', 'location', ...)
			if ds_out is None:
				ds_out = xr.Dataset({var: ext})
			else:
				ds_out[var] = ext
			print(f"Extracted {var!r} at {n_inst} contrails x {n_loc} locations")
	return ds_out


#####################################################
# #%% NAMELIST CONFIGURATION
#####################################################

@dataclass
class ClimateExtractorConfig:
    """All options for a climate extraction run.

    Precedence: built-in defaults < namelist values < explicit CLI options.
    locations_file and zarr_paths are required (from CLI or namelist).
    """
    locations_file: str | None = None                 # required
    zarr_paths: list[str] = field(default_factory=list)  # required (non-empty)
    variables: list[str] | None = None
    output_file: str | None = None


@app.command()
def extract_climate_at_points(namelist_file: Optional[Path] = typer.Option(None, '--namelist', '-f', exists=True, file_okay=True, dir_okay=False,
															   help='Optional Fortran-style namelist file with run options '
																	'(see src/namelists/climate_extractor.nml). CLI options override it.'),
							  dry_run: bool = typer.Option(False, '--dry-run', help='Print the resolved configuration and exit without running.'),
							  locations_file: Optional[str] = typer.Argument(None, help="NetCDF of contrail extraction points, as written by contrail_sampler.py"),
							  zarr_paths: Optional[list[str]] = typer.Argument(None, help="One or more ERA5 zarr stores to extract from"),
							  variables: Optional[list[str]] = typer.Option(None, '--variable', '-v', help="Variables to extract (default: all data variables in each zarr)"),
							  output_file: Optional[str] = typer.Option(None, help="Output NetCDF path (default: data/williams2026_contrails/oc_contrail_climate_<variables>_<date>.nc)")) -> None:
	"""
	Extract ERA5 variables at saved contrail extraction points and save to a NetCDF file.
	"""
	cli = {'locations_file': locations_file, 'zarr_paths': zarr_paths,
		   'variables': variables, 'output_file': output_file}
	config = load_or_exit(ClimateExtractorConfig, namelist_file, cli,
						  required=('locations_file',), path_keys=('locations_file', 'zarr_paths'))
	if not config.zarr_paths:
		typer.echo('Error: zarr_paths is required (CLI argument or namelist key).')
		raise typer.Exit(code=1)
	print_config_table(config, namelist_file if namelist_file else 'CLI')
	if dry_run:
		typer.echo('Dry run: configuration OK, exiting without running.')
		return

	locations_ds = xr.open_dataset(config.locations_file)
	ds_out = extract_variables_at_points(locations_ds, config.zarr_paths, config.variables)
	output_file = config.output_file
	if output_file is None:
		date_str = datetime.now().strftime('%Y%m%d')
		var_str = '_'.join(ds_out.data_vars)
		output_file = f'data/williams2026_contrails/oc_contrail_climate_{var_str}_{date_str}.nc'
	Path(output_file).parent.mkdir(parents=True, exist_ok=True)
	ds_out.to_netcdf(output_file, compute=True)
	typer.echo(f'Saved extracted variables to {output_file}')
	return


#####################################################
# #%% Main script
#####################################################

if __name__ == "__main__":
    app()
