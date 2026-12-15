import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd
import pyproj
import xarray as xr


import os, sys, json, datetime
#repo_root = Path(__file__).resolve().parents[2]
#os.chdir(repo_root)
#sys.path.insert(0, 'scripts/')
from cds_tools import era5


def geolocate(image, verbose=False, to_xarray=False):
	"""
    Convert image pixel coordinates from a projected coordinate system to geographic (latitude/longitude) coordinates.

    This function takes an image with associated geospatial metadata and transforms the pixel grid from a projected
    coordinate system (e.g., UTM) to geographic coordinates (latitude and longitude) using the WGS84 datum.

    Parameters
    ----------
    image : dict
        A dictionary containing the image data and geospatial metadata. Required keys include:
        - 'col_min': Top-left Easting (meters).
        - 'col_size': Pixel width (meters).
        - 'row_min': Top-left Northing (meters).
        - 'row_size': Pixel height (meters, negative indicates top-down orientation).
        - 'projection_wkt': Well-Known Text (WKT) string defining the source coordinate reference system (CRS).
        - 'human_pixel_masks': A 3D array where the first two dimensions define the grid shape.

    verbose : bool, optional
        If True, print additional information about the source and target EPSG codes and the corner coordinates
        of the latitude/longitude grid. Default is False.

    Returns
    -------
    lat_lon_grid : numpy.ndarray
        A 3D array of shape (rows, cols, 2) containing the latitude and longitude coordinates for each pixel in the grid.
        The last dimension contains the latitude and longitude values, respectively.

    Notes
    -----
    This function uses the `pyproj` library to handle coordinate transformations. Ensure `pyproj` is installed in your
    environment.

    Examples
    --------
    >>> image = {
    ...     'col_min': 500000,
    ...     'col_size': 30,
    ...     'row_min': 4000000,
    ...     'row_size': -30,
    ...     'projection_wkt': b'PROJCS[...]',
    ...     'human_pixel_masks': np.zeros((256, 256, 1))
    ... }
    >>> lat_lon_grid = image_latlon(image, verbose=True)
    """
	timestamp = pd.to_datetime(image['timestamp'], unit='s')
	crs_col_min = image['col_min']   # Top-left Easting (meters)
	crs_col_size = image['col_size'] # Pixel width (meters)
	crs_row_min = image['row_min']   # Top-left Northing (meters)
	crs_row_size = image['row_size'] # Pixel height (meters, negative = top-down)
	crs_attribs = image['projection_wkt'].decode('utf-8')

	# Define the CRS from PROJCS string
	source_crs = pyproj.CRS(crs_attribs)    # Extracts EPSG:32618
	target_crs = pyproj.CRS.from_epsg(4326) # WGS84 Lat/Lon (EPSG:4326)
	if verbose:
		print("Source EPSG Code:", source_crs.to_epsg())  # Should return 32618
		print("Target EPSG Code:", target_crs.to_epsg())  # Should return 4326

	# Generate grid indices (i=row, j=col)
	grid_shape = image['human_pixel_masks'][:,:,0].shape
	rows, cols = np.meshgrid(np.arange(grid_shape[0]), np.arange(grid_shape[1]), indexing="ij")
	
	# Compute Easting and Northing for each pixel
	easting_grid = crs_col_min + (cols * crs_col_size)
	northing_grid = crs_row_min + (rows * crs_row_size)

	# Convert UTM -> Lat/Lon using vectorized transformation
	transformer = pyproj.Transformer.from_crs(source_crs, target_crs, always_xy=True)
	lon_grid, lat_grid = transformer.transform(easting_grid, northing_grid)
	# Stack into a gridded-array (lat-lon)
	lat_lon_grid = np.dstack([lat_grid, lon_grid])

	if verbose:
		print(f"Timestamp: {timestamp}")
		print(f"Bounding corners (Lat, Lon):")
		print(f"    {lat_lon_grid[0, 0]}  {lat_lon_grid[0, -1]}")
		print(f"    {lat_lon_grid[-1, -1]}  {lat_lon_grid[-1, 0]}")

	geolocation = {'time': timestamp,
				   'grid': lat_lon_grid,
				   'lat': lat_lon_grid[...,0],
				   'lon': lat_lon_grid[...,1],
				   'centre_lat': lat_lon_grid[...,0].mean(),
				   'centre_lon': lat_lon_grid[...,1].mean(),
				   'latb': (lat_lon_grid[...,0].min(), lat_lon_grid[...,0].max()),
				   'lonb': (lat_lon_grid[...,1].min(), lat_lon_grid[...,1].max())
				   }

	if to_xarray:
		return to_xarray_dataset(geolocation)
	else:
		return geolocation



def parse_dataset_to_filename(geodata):
	"""
	Construct a filename identifier from geodata information.

	This function generates a formatted string identifier based on geographic
	coordinates and timestamp information extracted from the input geodata.

	Parameters
	----------
	geodata : dict
	A dictionary containing geographic and temporal data with the following keys:
		- 'centre_lat' : float
			Latitude of the center point in decimal degrees.
		- 'centre_lon' : float
			Longitude of the center point in decimal degrees.
		- 'time' : str or datetime-like
			Timestamp information to be converted into a formatted string.

	Returns
	-------
	str
		A formatted string identifier combining timestamp and geographic coordinates.
		The format is 'YYYYMMdd_HHMM_LAT_LON' with positive/negative values indicated
		by cardinal co-ordinates.

	Examples
	--------
	>>> geodata = {'centre_lat': 34.5, 'centre_lon': -118.2, 'time': '2023-10-05 14:30'}
	>>> parse_dataset_to_filename(geodata)
	'20231005_1430_34.5N_118.2W'
	"""
	centre_lat_str = f'{abs(geodata['centre_lat']):.1f}' + ('N' if geodata['centre_lat'] >= 0 else 'S')
	centre_lon_str = f'{abs(geodata['centre_lon']):.1f}' + ('E' if geodata['centre_lon'] >= 0 else 'W')
	timestamp = pd.to_datetime(geodata['time']).strftime('%Y%m%d_%H%M')
	identifier = f'{timestamp}_{centre_lat_str}_{centre_lon_str}'
	return identifier



def adjust_to_interval(value, interval, method='round'):
	"""
	Adjust a value to the nearest interval using the specified method.

	This function adjusts the input value to the nearest interval based on the
	specified method. The methods available are 'round', 'ceil', and 'floor'.

	Parameters
	----------
	value : float
		The value to adjust.
	interval : float
		The interval to adjust to. Must be a positive value.
	method : str, optional
		The method to use for adjustment. Options are 'round', 'ceil', or 'floor'.
	Default is 'round'.

	Returns
	-------
	float
		The adjusted value.

	Raises
	------
	ValueError
		If the interval is not positive or if an invalid method is provided.

	Examples
	--------
	>>> adjust_to_interval(1.68, 0.5, method='round')
	1.5

	>>> adjust_to_interval(1.68, 0.5, method='ceil')
	2.0

	>>> adjust_to_interval(1.68, 0.5, method='floor')
	1.5
	"""
	if interval <= 0:
		raise ValueError("Interval must be a positive value.")

	if method == 'round':
		return float(np.round(value / interval) * interval)
	elif method == 'ceil':
		return float(np.ceil(value / interval) * interval)
	elif method == 'floor':
		return float(np.floor(value / interval) * interval)
	else:
		raise ValueError("Invalid method. Choose 'round', 'ceil', or 'floor'.")



def find_nearest_obs_hour(timestamp, bounded=True):
	"""
	Find the nearest hour(s) to a given timestamp.

	This function calculates the nearest hour(s) based on the input
	timestamp. If `bounded` is True, it returns the current and next hour.
	Otherwise, it rounds to the nearest hour based on the minute value.

	Parameters
	----------
	timestamp : str or datetime-like
		The input timestamp to process. Can be a string or any datetime-like object
		that `pandas.to_datetime` can parse.
	bounded : bool, optional
		If True, returns both the current and next hour. If False, rounds to the
		nearest hour based on the minute value (default is True).

	Returns
	-------
	list of str
		A list containing formatted hour strings. If `bounded` is True, the current
		hour and next hour are returned. If `bounded` is False, nearest hour is returned.

	Examples
	--------
	>>> find_nearest_obs_hour('2023-10-05 14:30', bounded=True)
	['14:00', '15:00']

	>>> find_nearest_obs_hour('2023-10-05 14:30', bounded=False)
	['15:00']
	"""
	api_dt = pd.to_datetime(timestamp)
	if bounded:
		current_hour = api_dt.replace(minute=0, second=0, microsecond=0)
		next_hour = current_hour + datetime.timedelta(hours=1)
		api_dt = [current_hour.strftime('%H:%M') , next_hour.strftime('%H:%M')]
	else:
		if api_dt.minute >= 30:
			nearest_hour = (api_dt + datetime.timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
		else:
			nearest_hour = api_dt.replace(minute=0, second=0, microsecond=0)
		api_dt = [nearest_hour.strftime('%H:%M')]

	return api_dt



def retrieve_era5_from_geolocated_image(geodata, data_dir=None, filename=None, overwrite=False, aggregate_vars=True, grid_interval=1.0, file_fmt='nc'):
	"""
	Retrieve ERA5 reanalysis using CDS API tool and geolocation metadata.

	Function constructs an API request derived from geotagged image metadata.
	Latitude-longitude boundaries are offset outside of image boundaries, where
	the amount of padding is adjustable.

	Parameters
	----------
	geodata : dict
		A dictionary containing geographic and temporal data with the following keys:
		- 'grid' : ndarray
			A 2D array where the first column represents latitudes and the second column
			represents longitudes.
		- 'time' : str or datetime-like
			Timestamp information to be converted into a formatted string.
	data_dir : str, optional
		The directory where the retrieved data will be saved. Must be provided.
	filename : str, optional
		The name of the file to save the retrieved data. Must be provided.
	overwrite : bool, optional
		If True, overwrite existing files with the same name (default is False).
	aggregate_vars : bool, optional
		If True, aggregate variables in the retrieved data (default is True),
		otherwise a separate file will be produced for each desired variable.
	grid_interval : float, optional
		The interval for adjusting latitude and longitude to the nearest grid point (default is 1.0).
	file_fmt : str, optional
		The file format for the retrieved data ('nc' for NetCDF or 'grib' for GRIB).

	Returns
	-------
	None

	Raises
	------
	ValueError
		If `data_dir` or `filename` is not provided.

	Examples
	--------
	>>> geodata = {
	...     'grid': np.array([[34.5, -118.2], [36.1, -119.3]]),
	...     'time': '2023-10-05 14:30'
	... }
	>>> retrieve_era5_from_geolocated_image(geodata, data_dir='./data', filename='era5_data')
	"""
	with open("examples/api_calls/reanalysis-era5-pressure-levels-full.json", "r") as f:
		base_api = json.load(f)

	if data_dir is None:
		raise ValueError("The 'data_dir' argument must be provided and cannot be None.")
	if filename is None:
		raise ValueError("The 'filename' argument must be provided and cannot be None.")

	new_api = base_api.copy()

	api_lat_min = adjust_to_interval(geodata['grid'][...,0].min(), interval=grid_interval, method='floor')
	api_lat_max = adjust_to_interval(geodata['grid'][...,0].max(), interval=grid_interval, method='ceil')
	api_lon_min = adjust_to_interval(geodata['grid'][...,1].min(), interval=grid_interval, method='floor')
	api_lon_max = adjust_to_interval(geodata['grid'][...,1].max(), interval=grid_interval, method='ceil')

	api_dt = pd.to_datetime(geodata['time'])
	new_api['year'] = [api_dt.strftime('%Y')]
	new_api['month'] = [api_dt.strftime('%m')]
	new_api['day'] = [api_dt.strftime('%d')]
	new_api['time'] = find_nearest_obs_hour(geodata['time'], bounded=True)
	new_api['area'] = [api_lat_max, api_lon_min, api_lat_min, api_lon_max]
	new_api['grid'] = [grid_interval, grid_interval]

	api_dict = era5.retrieve_data(new_api, 
								  data_dir=data_dir, 
								  filename='era5_'+filename, 
								  overwrite=overwrite,
								  aggregate_vars=aggregate_vars,
								  file_fmt=file_fmt)
	
	return #print(f'Downloaded corresponding ERA5 dataset for image: era5_{filename}.{file_fmt}')



def match_era5_to_obs(ds, geodata):
	"""
	Perform temporal interpolation of xarray dataset to specified time.

	Provided a suitable pandas datetime-like timestamp, interpolate
	the xarray dataset between the boundary time slices to produce
	a new dataset at the desired time.

    Parameters
    ----------
    ds : xarray.Dataset
        The input dataset containing ERA5 reanalysis data. This dataset should
        include a time dimension that can be interpolated.
    geodata : dict
        A dictionary containing observation data with the following key:
        - 'time' : str or datetime-like
            The timestamp(s) to which the dataset should be interpolated.

    Returns
    -------
    xarray.Dataset
        The dataset interpolated to the specified observation times.

    Examples
    --------
    >>> geodata['time'] = '2023-10-05 14:30'
    >>> matched_ds = match_era5_to_obs(ds, geodata)
    """
	matched_ds = ds.interp(time=geodata['time'])
	display(matched_ds)
	#if 'number' in matched_ds.coords:
	#	matched_ds = matched_ds.drop_vars('number')
	#if 'step' in matched_ds.coords:
	#	matched_ds = matched_ds.drop_vars('step')
	#matched_ds = matched_ds.transpose('time', 'press', 'lat', 'lon')
	return matched_ds

