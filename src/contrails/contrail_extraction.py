from tqdm.auto import tqdm
import numpy as np
import pandas as pd
import xarray as xr
from pandas.tseries.offsets import MonthEnd
import datetime
from scipy.interpolate import RegularGridInterpolator
from skimage import morphology
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from numba import njit

import geodata as gd



def check_if_contrails_present(image_data):
	if image_data['human_pixel_masks'].sum() == 0:
		return False
	else:
		return True



def data_filtering(image_data, start_date=None, end_date=None, lat_lims=None, lon_lims=None, verbose=False, index=0):
	image_passes_check = True

	if check_if_contrails_present(image_data) == False:
		if verbose:
			print(f'Image {index+1} skipped: no contrails in dataset image')
		return False

	# Skip images outside of area of interest
	geotagged_data = dict(image_data, **gd.geolocate(image_data))
	if sel_image_within_region(geotagged_data, lon_lims=lon_lims, lat_lims=lat_lims) == False:
		if verbose:
			print(f'Image {index+1} skipped: outside region of interest')
		return False

	# Skip images beyond timeframe of interest
	if sel_image_within_time(geotagged_data, start_date, end_date) == False:
		if verbose:
			print(f'Image {index+1} skipped: outside timeframe of interest')
		return False
	
	else:
		return geotagged_data



def parse_date(date, is_end=False):
	"""Parse a date string or datetime. If is_end and date is YYYY-MM, extend to end of month."""
	if date is None:
		return None

	date = pd.to_datetime(date, errors='coerce')
	if pd.isnull(date):
		raise ValueError("Invalid date format.")
	# Might be a YYYY-MM; extend to end of that month
	if is_end and date.day == 1 and date.hour == 0 and date.minute == 0 and date.second == 0:
		return date + MonthEnd(0)

	return date



def sel_image_within_region(ds, lon_lims=None, lat_lims=None):
	"""
	Check whether ds['centre_lat'] and ds['centre_lon'] fall within specified bounds.
	Bounds must be (min, max) pairs with min <= max. Use None to skip checking a bound.

	Parameters:
	- ds: dict-like with keys 'centre_lat' and 'centre_lon'
	- lon_lims: tuple or list (min_lon, max_lon) or None
	- lat_lims: tuple or list (min_lat, max_lat) or None

	Returns:
	- bool
	"""
    
	def _validate_lims(lims, name):
		if lims is None:
			return
		if (not isinstance(lims, (tuple, list)) or 
			len(lims) != 2 or 
			not all(isinstance(x, (int, float)) for x in lims)):
				raise ValueError(f"{name} must be a tuple/list of two numbers or None.")
		if lims[0] > lims[1]:
			raise ValueError(f"{name} lower bound must be less than or equal to upper bound.")

	_validate_lims(lat_lims, 'lat_lims')
	_validate_lims(lon_lims, 'lon_lims')

	lat = ds['centre_lat']
	lon = ds['centre_lon']

	in_lat = True if lat_lims is None else lat_lims[0] <= lat <= lat_lims[1]
	in_lon = True if lon_lims is None else lon_lims[0] <= lon <= lon_lims[1]
	in_region = in_lat and in_lon

	return bool(in_region)



def sel_image_within_time(ds, start_date, end_date):
	"""
	Check whether ds['time'] lies within [start_date, end_date].
	Supports 'YYYY-MM-DD' and 'YYYY-MM' strings.
	If end_date is 'YYYY-MM', it is interpreted as the last day of the month.
	"""
	date = ds['time']
	start = parse_date(start_date)
	end = parse_date(end_date, is_end=True)

	if start is not None and end is not None and start > end:
		raise ValueError("start_date must be earlier than or equal to end_date.")

	if start is not None and date < start:
		return False # If before start date then reject
	if end is not None and date > end:
		return False # If after end date then reject
	# Else all criteria are satisfied since start <= date <= end
	return True 



def convert_to_geofeatures(latlon_grid, features):
    n_lat, n_lon, _ = latlon_grid.shape
    lat_i = np.arange(n_lat)
    lon_i = np.arange(n_lon)
    interp_latlon = RegularGridInterpolator((lat_i, lon_i), 
                        latlon_grid,
                        bounds_error=False,
                        fill_value=np.nan)
    # Flatten grid to interpolate
    flattened_features = features.reshape(-1, 2)
    latlon_indices = flattened_features[:, [1, 0]] # Flip to y,x order (native for interp)
    latlon_vals = interp_latlon(latlon_indices)
    #geocoords = latlon_vals[:, [1, 0]] # Flip to x,y order
    # Reshape back to input form
    latlon_paths = None
    if features.ndim == 4:
        latlon_paths = latlon_vals.reshape(features.shape[0], features.shape[1], 2, 2)
    elif features.ndim == 3:
        latlon_paths = latlon_vals.reshape(features.shape[0], 2, 2)
    if latlon_paths is None:
        raise ValueError("Input features dimension is not supported. Expected ndim of 3 or 4.")
        
    return latlon_paths
    


def principal_axis(coords):
	# Center the data
	coords_centered = coords - coords.mean(axis=0)
	# Covariance matrix
	cov = np.cov(coords_centered, rowvar=False)
	# Eigen decomposition
	eigvals, eigvecs = np.linalg.eigh(cov)
	# Return the principal direction (largest eigenvalue)
	return eigvecs[:, np.argmax(eigvals)]



@njit
def get_extremities(coords, direction):
	# Project all coordinates onto the direction vector
	coords = np.ascontiguousarray(coords)
	direction = np.ascontiguousarray(direction)
	projections = coords @ direction
	idx_min = np.argmin(projections)
	idx_max = np.argmax(projections)
	return coords[idx_min], coords[idx_max]



def extract_contrail_endpoints(image, min_length=10.0, compiled=False):
	# Binarise image (if not already), disregarding images with too
	# few annotated pixesl
	binary = image > 0.5
	null_vector = np.full([2,2], np.nan)
	if np.count_nonzero(binary) < 10:
		return null_vector
	# Skeletonise the feature
	skeleton = morphology.skeletonize(binary)
	coords = np.column_stack(np.where(skeleton)).astype(np.float64)
	# Remove instances which do not form a line
	if coords.shape[0] < 2:
		return null_vector

	direction = principal_axis(coords).astype(np.float64)
	if compiled:
		pt_start, pt_end = get_extremities(coords, direction)
	else:
		projections = coords @ direction
		pt_start = coords[np.argmin(projections)]
		pt_end = coords[np.argmax(projections)]
	# Converts output to x-y format
	pt_start = pt_start[::-1]
	pt_end = pt_end[::-1]

	# Don't include features that are too short
	if np.linalg.norm(np.array(pt_start) - np.array(pt_end)) < min_length:
		return null_vector

	endpoints = np.array([pt_start, pt_end])
	# Sort endpoints by their x-coordinate
	return endpoints[np.argsort(endpoints[:, 0])]



def cluster_contrails(lines, eps=0.5, min_samples=2):

	"""
	Cluster contrail lines using DBSCAN algorithm.

	Parameters
	----------
	lines : np.ndarray
		Array of contrail lines with shape (n, 2, 2) where n is the number of lines.
	eps : float
		The maximum distance between two samples for one to be considered as in the neighborhood of the other.
	min_samples : int
		The number of samples in a neighborhood for a point to be considered as a core point.

	Returns
	-------
	clustered_lines : list of np.ndarray
		List of clustered contrail lines.
	"""
	# Step 1: Reshape to (n*c*2, 2) where each row is a single point (origin or destination)
	n, c, _, _ = lines.shape
	origin_dest_pairs = lines.reshape(n * c, 2, 2)  # shape: (n*c, 2, 2)
	# Step 2: Remove NaNs (any origin or destination with NaN)
	valid_mask = ~np.isnan(origin_dest_pairs).any(axis=(1, 2))
	valid_pairs = origin_dest_pairs[valid_mask]  # shape: (valid_count, 2, 2)
	# Step 3: Flatten origin+destination into a 4D vector for clustering
	flat_pairs = valid_pairs.reshape(-1, 4)  # shape: (valid_count, 4)
	# Step 4: Scale features for clustering
	scaler = StandardScaler()
	flat_pairs_scaled = scaler.fit_transform(flat_pairs)
	# Step 5: DBSCAN clustering (tune eps depending on your spatial scale)
	clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(flat_pairs_scaled)
	labels = clustering.labels_
	# Step 6: Aggregate cluster-wise means
	unique_labels = set(labels)
	avg_origins = []
	avg_destinations = []
	for label in unique_labels:
		if label == -1:
			continue  # Ignore noise

		cluster_pairs = valid_pairs[labels == label]  # shape: (num_points_in_cluster, 2, 2)
		avg_origin = cluster_pairs[:, 0, :].mean(axis=0)
		avg_origins.append(avg_origin)
		avg_destination = cluster_pairs[:, 1, :].mean(axis=0)
		avg_destinations.append(avg_destination)

	avg_origins = np.array(avg_origins)
	avg_destinations = np.array(avg_destinations)
	cluster_vectors = np.asarray(list(zip(avg_origins, avg_destinations)))
	return cluster_vectors



def tag_contrails(features, do_clustering=False, min_members=2, eps_initial=0.35, eps_max=4.0, verbose=False, counter=0, min_length=10.0):
    contrail_masks = features['human_individual_instance_masks']
    contrail_masks = np.where(contrail_masks == -1, 0, contrail_masks)	

    n_instances = contrail_masks.shape[0]
    n_markers = contrail_masks.shape[-1]

    # Find the contrail instances
    line_vectors = []
    for M in range(n_markers):
        for N in range(n_instances):
            line_vector = extract_contrail_endpoints(contrail_masks[N,...,0,M], min_length=min_length, compiled=True)
            line_vectors.append(line_vector)
    # Should I flip around the order of the loop? Also effects the reshape command below
    line_vectors = np.asarray(line_vectors)
    line_vectors = line_vectors.reshape(n_markers, n_instances, 2, 2)

    if np.all(np.isnan(line_vectors)):
        if verbose:
            print(f'Image {counter+1}: No contrails found satisfying minimum length of {min_length} pixels.')
        return None

    features['human_individual_instance_masks'] = contrail_masks
    features['individual_instance_lines'] = line_vectors
    features['individual_instance_lines_latlon'] = convert_to_geofeatures(features['grid'], line_vectors)

    if do_clustering: # Optional clustering of contrail lines
        eps = eps_initial
        cluster_vectors = cluster_contrails(line_vectors, eps=eps_initial, min_samples=min_members)
        if len(cluster_vectors) == 0:
            if verbose: print(f'Image {counter+1}: failed initial clustering, trying looser matching threshold...')
            found_cluster = False
            eps = 0.5
            while eps < eps_max:
                cluster_vectors = cluster_contrails(line_vectors, eps=eps, min_samples=min_members)
                if len(cluster_vectors) > 0:
                    found_cluster = True
                    if verbose: print(f'Image {counter+1}: found {len(cluster_vectors)} clustered contrail features at eps = {eps}')
                    break
                eps += 0.5

            if not found_cluster:
                if verbose: tqdm.write(f'No clusters found within eps={eps_max}')
                return None # Skip to next image if no clusters found
            
        else:
            if verbose: print(f'Image {counter+1}: found {len(cluster_vectors)} clustered contrail features')

        features['instance_lines'] = cluster_vectors
        features['instance_lines_latlon'] = convert_to_geofeatures(features['grid'], cluster_vectors)

    return features



def define_slice_spatial_bounds(features):
	lat_slice_min = features['centre_lat']-5
	lat_slice_max = features['centre_lat']+5
	lon_slice_min = features['centre_lon']-5
	lon_slice_max = features['centre_lon']+5
	return (lat_slice_min, lat_slice_max), (lon_slice_min, lon_slice_max)



def define_slice_temporal_bounds(features):
	timedate = features['time']
	previous_hour = timedate.replace(minute=0, second=0, microsecond=0)
	next_hour = previous_hour + datetime.timedelta(hours=1)
	return (previous_hour, next_hour)#



def extract_and_interpolate_climate_data(geotagged_data, climate_ds):
	lat_slice_bounds, lon_slice_bounds = define_slice_spatial_bounds(geotagged_data)
	time_slice_bounds = define_slice_temporal_bounds(geotagged_data)
	# Interpolating in N-dimensions is computationally expensive, so we extract a limited
	# portion relevant to only the spatial domain of the geotagged data.
	extracted_climate_ds = (
		climate_ds.sel(lat=slice(lat_slice_bounds[0], lat_slice_bounds[1]))
					.sel(lon=slice(lon_slice_bounds[0], lon_slice_bounds[1]))
					.sel(time=slice(time_slice_bounds[0], time_slice_bounds[1]))
	)
	# Use linear interpolation in time to match climate field to geotagged data.
	matched_climate_ds = extracted_climate_ds.interp(time=geotagged_data['time'], method='linear')
	return matched_climate_ds
	


def boundary_contrail_analysis(extraction_points, matched_climate_ds):
	path_idx = xr.DataArray(range(6), dims="points", name="points")
	path_lat = xr.DataArray(extraction_points[:,0], dims="points", coords={"points": path_idx})
	path_lon = xr.DataArray(extraction_points[:,1], dims="points", coords={"points": path_idx})
	extracted_climate = matched_climate_ds.interp(lat=path_lat, lon=path_lon, method='linear')
	extracted_climate = extracted_climate.set_index(points=['points'])
	return extracted_climate



def projected_contrail_analysis(extraction_points, matched_climate_ds, contrail_limits):
	extended_contrail_gc = pd.DataFrame(extraction_points, columns=['lat', 'lon'])
	extended_contrail_gc['dist'] = 6371*np.deg2rad(gd.haversine_angle(extended_contrail_gc['lat'],
														extended_contrail_gc['lon'],
														extended_contrail_gc['lat'][0],
														extended_contrail_gc['lon'][0]))

	lon_i = contrail_limits[0,1]
	idx_i = np.abs(extended_contrail_gc['lon'] - lon_i).idxmin()
	lat_i = extended_contrail_gc.loc[idx_i, 'lat']
	dst_i = extended_contrail_gc.loc[idx_i, 'dist']

	lon_f = contrail_limits[1,1]
	idx_f = np.abs(extended_contrail_gc['lon'] - lon_f).idxmin()
	lat_f = extended_contrail_gc.loc[idx_f, 'lat']
	dst_f = extended_contrail_gc.loc[idx_f, 'dist']

	extended_contrail_gc['rlon'] = extended_contrail_gc['lon'] - lon_i
	contrail_dist_bounds = np.sort(np.asarray([dst_i, dst_f]))

	path_dist = xr.DataArray(extended_contrail_gc['dist'], dims="distance", name="distance")
	path_lat = xr.DataArray(extended_contrail_gc['lat'], dims="distance", coords={"distance": path_dist})
	path_lon = xr.DataArray(extended_contrail_gc['lon'], dims="distance", coords={"distance": path_dist})
	extracted_climate = matched_climate_ds.interp(lat=path_lat, lon=path_lon, method='linear')
	extracted_climate = extracted_climate.set_index(distance=['distance'])

	return extracted_climate, contrail_dist_bounds

	#atmos_start_of_contrail = extracted_climate.sel(distance=contrail_dist_bounds[0])
	#atmos_end_of_contrail = extracted_climate.sel(distance=contrail_dist_bounds[1])
	#info_for_contrail_plot = (contrail_dist_bounds, atmos_start_of_contrail, atmos_end_of_contrail)
	
	#table_rh.append([atmos_start_of_contrail.r.values, atmos_end_of_contrail.r.values])
	#return extracted_climate, info_for_contrail_plot



def reshape_table(arr, mode=None):
	if mode is None:
		raise ValueError("Mode must be specified as 'append' or 'interleave'.")
	if arr.shape[1] == 2:
		new_array = arr.reshape(-1, 1, arr.shape[-1])
		return new_array
	elif arr.shape[1] == 6:
		table_length = arr.shape[0]
		column_pairs = [(0, 5), (1, 4), (2, 3)]
		new_array = np.empty((table_length*2, arr.shape[1]//2, arr.shape[-1]))#, dtype=arr.dtype)
		for idx, (i, j) in enumerate(column_pairs):
			if mode == 'append':
				# Appended merge
				new_array[:table_length, idx, :] = arr[:, i, :]
				new_array[table_length:, idx, :] = arr[:, j, :]
			elif mode == 'interleave':
				new_array[0::2, idx, :] = arr[:, i, :]
				new_array[1::2, idx, :] = arr[:, j, :]
		return new_array
	else:
		raise ValueError



def records_to_dataset(record_logs, plevs=None, extraction='boundary'):
	if plevs is None:
		plevs = np.arange(record_logs.shape[-1])
	location_names = None
	if extraction not in ['boundary', 'projection']:
		raise ValueError("Extraction method must be 'boundary' or 'projection'.")
	elif extraction == 'boundary':
		# Check if there are 3 locations for boundary extraction
		if record_logs.shape[1] != 3:
			raise ValueError("Record logs for boundary extraction must have 3 locations.")
		# For boundary extraction there are 3 locations: outer, boundary, inner
		location_names = ["outer", "boundary", "inner"]
	elif extraction == 'projection':
		if record_logs.shape[1] != 1:
			raise ValueError("Record logs for boundary extraction must have 1 locations.")
		# For projection extraction there is only 1 location: boundary
		location_names = ["boundary"]

	ds = xr.Dataset(
		{
			"r": (["instance", "location", "press"], record_logs),
		},
		coords={
			"instance": np.arange(record_logs.shape[0]),  # Coordinates for the record dimension
			"location": location_names,  # Coordinates for the sample type dimension
			"press": plevs,  # Coordinates for the pressure level dimension
		},
	)

	# Add attributes to the dimensions
	ds["instance"].attrs["description"] = "Individual records"
	ds["location"].attrs["description"] = "Type of sample, e.g.: outer, boundary, inner"
	ds["press"].attrs["description"] = "Discrete pressure levels"

	# Add attributes to the variable
	ds["r"].attrs["units"] = "arbitrary units"
	ds["r"].attrs["description"] = "Example climatological data"

	return ds.fillna(0)


def locations_to_dataset(record_logs):
	"""
	Convert contrail endpoints to an xarray Dataset.
	"""

	ds = xr.Dataset(
		{
			"lat": (["instance", "location"], record_logs[:, :, 0]),
			"lon": (["instance", "location"], record_logs[:, :, 1]),
		},
		coords={
			"instance": np.arange(record_logs.shape[0]),  # Coordinates for the record dimension
			"location": ["start", "end"],  # Coordinates for the sample type dimension
		},
	)
	# Add attributes to the dimensions
	ds["instance"].attrs["description"] = "Individual records"
	ds["location"].attrs["description"] = "Location of sample"
	# Add attributes to the variable
	ds["lat"].attrs["units"] = "degrees_north"
	ds["lat"].attrs["description"] = "Latitude of contrail endpoint"
	ds["lon"].attrs["units"] = "degrees_east"
	ds["lon"].attrs["description"] = "Longitude of contrail endpoint"

	return ds.fillna(0)


# Labels for the six extraction points of a contrail, in path order along the
# extended great circle: outer/boundary/inner around end 1, then inner/boundary/outer
# around end 2. 'b' points are the contrail endpoints themselves.
EXTRACTION_POINT_LABELS = ['o1', 'b1', 'i1', 'i2', 'b2', 'o2']


def extraction_points_to_dataset(record_points, record_times, point_labels=None):
	"""
	Convert contrail extraction points to an xarray Dataset.

	Parameters
	----------
	record_points : np.ndarray, shape (n_instances, 6, 2)
		(lat, lon) of each extraction point, in path order (o1, b1, i1, i2, b2, o2).
	record_times : np.ndarray, shape (n_instances,)
		Timestamp of the source image for each contrail instance.
	"""
	if point_labels is None:
		point_labels = EXTRACTION_POINT_LABELS
	record_points = np.asarray(record_points)
	record_times = np.asarray(record_times)
	if record_points.ndim != 3 or record_points.shape[2] != 2:
		raise ValueError(f"record_points must have shape (n_instances, n_points, 2), got {record_points.shape}.")
	if record_points.shape[1] != len(point_labels):
		raise ValueError(f"Expected {len(point_labels)} extraction points per instance, got {record_points.shape[1]}.")
	if record_times.shape[0] != record_points.shape[0]:
		raise ValueError("record_times must have one timestamp per instance.")

	ds = xr.Dataset(
		{
			"lat": (["instance", "location"], record_points[:, :, 0]),
			"lon": (["instance", "location"], record_points[:, :, 1]),
			"time": (["instance"], record_times),
		},
		coords={
			"instance": np.arange(record_points.shape[0]),  # Coordinates for the record dimension
			"location": point_labels,  # Coordinates for the extraction point dimension
		},
	)
	# Add attributes to the dimensions
	ds["instance"].attrs["description"] = "Individual contrail records"
	ds["location"].attrs["description"] = "Extraction point type and contrail end, in path order: o=outer, b=boundary (contrail endpoint), i=inner; 1=end 1, 2=end 2"
	# Add attributes to the variables
	ds["lat"].attrs["units"] = "degrees_north"
	ds["lat"].attrs["description"] = "Latitude of extraction point"
	ds["lon"].attrs["units"] = "degrees_east"
	ds["lon"].attrs["description"] = "Longitude of extraction point"
	ds["time"].attrs["description"] = "Timestamp of the source image"

	return ds




