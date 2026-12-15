import os, sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[2]
os.chdir(repo_root)

from tqdm.notebook import tqdm
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from dask.diagnostics import ProgressBar

from cds_tools import era5



#data_dir = 'data/era5_static_surface_quantities/'
#ds_bath = xr.open_dataset(data_dir+'era5_global_bathymetry.grib', **era5.kwargs_era5)
#ds_bath = ds_bath.drop_vars(['number', 'time', 'step', 'valid_time', 'meanSea'])
#ds_bath.to_netcdf(data_dir+'era5_global_bathymetry.nc')

#ds_lsm = xr.open_dataset(data_dir+'era5_global_land_mask.grib', **era5.kwargs_era5)
#ds_sdoro = xr.open_dataset(data_dir+'era5_global_stdev_geopot.grib', **era5.kwargs_era5)
#ds_oro = xr.open_dataset(data_dir+'era5_global_geopotential.grib', **era5.kwargs_era5)
#ds = xr.merge([ds_oro, ds_sdoro, ds_lsm], compat='override')
#ds = ds.drop_vars(['number', 'time', 'step', 'valid_time', 'surface'])
#ds.to_netcdf(data_dir+'era5_global_orography.nc')



def combine_time_coords(ds):
	"""
	Combine time and step dimensions into a single time dimension.

	Parameters:
	-----------
	ds : xarray.Dataset
	Input dataset with dimensions (time, step, ...)

	Returns:
	--------
	xarray.Dataset
	Dataset with combined time dimension
	"""
	ds_input = ds.copy()
	ds_input = ds_input.rename({'time': 'reference_time'})
	time_grid, step_grid = np.meshgrid(ds_input.reference_time, ds_input.step, indexing='ij')
	combined_time = time_grid.ravel() + step_grid.ravel()

	ds_output = xr.Dataset()

	for var_name, var_data in ds_input.data_vars.items():
		if ('reference_time' in var_data.dims) and ('step' in var_data.dims):
			var_stacked = var_data.stack(time=['reference_time', 'step'])
			var_stacked = var_stacked.drop_vars(['reference_time', 'step', 'surface', 'number'], errors='ignore')
			var_stacked = var_stacked.assign_coords(time=combined_time)
			if 'time' in var_stacked.dims:
				other_dims = [dim for dim in var_stacked.dims if dim != 'time']
				var_stacked = var_stacked.transpose('time', *other_dims)
			ds_output[var_name] = var_stacked
		else:
			ds_output[var_name] = var_data

	# Add the combined time coordinate to the output dataset
	ds_output.coords['time'] = combined_time
	ds_output.coords['time'].attrs = ds_input.coords['reference_time'].attrs.copy()
	ds_output.attrs = ds_input.attrs
	#ds_output.dropna(dim='time', how='any')
	# Select only data within the month of interest
	middle_date = ds.time[len(ds.time) // 2].values
	middle_month = pd.to_datetime(middle_date).month
	middle_year = pd.to_datetime(middle_date).year
	ds_output = ds_output.sel(time=ds_output.time.dt.month == middle_month)
	ds_output = ds_output.sel(time=ds_output.time.dt.year == middle_year)

	return ds_output



#data_dir = 'data/era5_open_contrails_20250624_single'
data_dir = 'data/new_era5_press_data'
single_layer_chunks = {'time': -1, 'latitude': 40, 'longitude': 40}



#variable = 'mtdwswrf'
variable= 'r'
ds_toa_sw_dn = xr.open_mfdataset(f'{data_dir}/oc_usa_20260918_levels_*_{variable}.grib',
				chunks=single_layer_chunks, preprocess=combine_time_coords, **era5.kwargs_era5)
ds_toa_sw_dn_trim = ds_toa_sw_dn.sel(time=slice('2019-03', '2020-04')).chunk(single_layer_chunks)
filename = f'ERA5_{variable}_opencontrails_201903_to_202004_mm_20260918.zarr'
print(f'Saving file: {filename}')
with ProgressBar():
	ds_toa_sw_dn_trim.to_zarr(f'{data_dir}/{filename}', mode='w',
						   consolidated=True, zarr_format=2)



#variable = 'mtnswrf'
variable= 't'
ds_toa_sw_nt = xr.open_mfdataset(f'{data_dir}/oc_usa_20260918_levels_*_{variable}.grib',
				chunks=single_layer_chunks, preprocess=combine_time_coords, **era5.kwargs_era5)
ds_toa_sw_nt_trim = ds_toa_sw_nt.sel(time=slice('2019-03', '2020-04')).chunk(single_layer_chunks)
filename = f'ERA5_{variable}_opencontrails_201903_to_202004_mm_20260918.zarr'
print(f'Saving file: {filename}')
with ProgressBar():
	ds_toa_sw_nt_trim.to_zarr(f'{data_dir}/{filename}', mode='w',
						   consolidated=True, zarr_format=2)



#variable = 'mtnlwrf'
variable= 'z'
ds_toa_lw_nt = xr.open_mfdataset(f'{data_dir}/oc_usa_20260918_levels_*_{variable}.grib',
					chunks=single_layer_chunks, preprocess=combine_time_coords, **era5.kwargs_era5)
ds_toa_lw_nt_trim = ds_toa_lw_nt.sel(time=slice('2019-03', '2020-04')).chunk(single_layer_chunks)
filename = f'ERA5_{variable}_opencontrails_201903_to_202004_mm_20260918.zarr'
print(f'Saving file: {filename}')
with ProgressBar():
	ds_toa_lw_nt_trim.to_zarr(f'{data_dir}/{filename}', mode='w',
						   consolidated=True, zarr_format=2)
