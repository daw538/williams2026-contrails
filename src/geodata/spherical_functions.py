import numpy as np
import pandas as pd
import warnings



class ModuleWarning(UserWarning):
    """Warnings for custom modules."""
    pass



def latlon_to_cartesian(lat, lon):
    """
    Convert latitude and longitude from spherical coordinates to Cartesian coordinates.

    Parameters
    ----------
    lat : float or array-like
        Latitude in degrees.
    lon : float or array-like
        Longitude in degrees.

    Returns
    -------
    np.ndarray
        A NumPy array containing the Cartesian coordinates [x, y, z].
    """
    lat, lon = np.radians(lat), np.radians(lon)
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    return np.array([x, y, z])





def cartesian_to_latlon(cartesian):
    """
    Convert Cartesian coordinates to latitude and longitude in spherical coordinates.

    Parameters
    ----------
    cartesian : array-like
        A sequence or array containing the Cartesian coordinates [x, y, z].

    Returns
    -------
    tuple of float
        A tuple containing the latitude and longitude in degrees (lat, lon).
    """
    x, y, z = cartesian
    lat = np.degrees(np.arcsin(z))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon



def haversine_angle(lat1, lon1, lat2, lon2):
    """
    Calculate the angular Haversine distance between two points specified in decimal degrees.

    Parameters
    ----------
    lat1 : float
        Latitude of the first point in degrees.
    lon1 : float
        Longitude of the first point in degrees.
    lat2 : float
        Latitude of the second point in degrees.
    lon2 : float
        Longitude of the second point in degrees.

    Returns
    -------
    float
        Angular separation between the two points in degrees.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    #c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)) # An alternative formula?

    return np.degrees(c)



def surface_bearing(lat1, lon1, lat2, lon2):
    """
    Compute the great-circle bearing from (lat1, lon1) to (lat2, lon2).
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)

    return (np.degrees(np.arctan2(x, y)) + 360) % 360  # Normalize to [0,360]



def project_bearing(lat, lon, bearing, distance):
    """
    Compute the destination point from (lat, lon) after moving `distance` degrees along `bearing`.
    """
    #R = 6371  # Earth radius in km (optional for distance in km)
    lat, lon, bearing = map(np.radians, [lat, lon, bearing])

    lat2 = np.arcsin(np.sin(lat) * np.cos(np.radians(distance)) +
                     np.cos(lat) * np.sin(np.radians(distance)) * np.cos(bearing))
    lon2 = lon + np.arctan2(np.sin(bearing) * np.sin(np.radians(distance)) * np.cos(lat),
                            np.cos(np.radians(distance)) - np.sin(lat) * np.sin(lat2))

    return np.degrees(lat2), np.degrees(lon2)



def check_latlon_input(latlon):
    """
    Validate and convert latlon to a flat list with two numeric elements.
    Handles inputs from lists, tuples, and pandas Series.

    Parameters
    ----------
    latlon : list, tuple, or pandas.Series
        The input latlon, which may contain nested arrays or pandas Series.

    Returns
    -------
    list
        A flat list containing two numeric elements.

    Raises
    ------
    ValueError
        If the input is not a list or tuple of length 2 with numeric elements.
    """
    def extract_value(item):
        if isinstance(item, (pd.Series, np.ndarray)):
            return item.item()
        elif isinstance(item, (int, float)):
            return item
        else:
            raise ValueError("Element must be a numeric value, pandas Series, or NumPy array.")

    if isinstance(latlon, (list, tuple)) and len(latlon) == 2:
        converted = [extract_value(item) for item in latlon]
        if all(isinstance(x, (int, float)) for x in converted):
            return converted
        else:
            raise ValueError("Both elements must be numeric.")
    else:
        raise ValueError("Input must be a list or tuple of length 2.")



def great_circle_points(start_latlon, finish_latlon, N):
    """
    Compute N points along a great circle path between two latitude/longitude coordinates.

    Parameters
    ----------
    start_latlon : tuple or list
        Start latitude and longitude in degrees (lat, lon).
    finish_latlon : tuple or list
        Finish latitude and longitude in degrees (lat, lon).
    N : int
        Number of intermediate points.

    Returns
    -------
    np.ndarray
        Array of shape (N+2, 2), where each row contains a (latitude, longitude) pair in degrees.

    Raises
    ------
    ValueError
        If N is negative.
    """
    if N < 0:
        raise ValueError("N must be at least 0 (for no intermediate points)")
    
    start_latlon = check_latlon_input(start_latlon)
    finish_latlon = check_latlon_input(finish_latlon)
    
    start = latlon_to_cartesian(start_latlon[0], start_latlon[1])
    finish = latlon_to_cartesian(finish_latlon[0], finish_latlon[1])
    # Find bearing between points and project forwards
    omega = np.arccos(np.clip(np.dot(start, finish),-1,1))
    sin_omega = np.sin(omega)
    
    points = []
    for t in np.linspace(0, 1, N+2):
        if sin_omega == 0:
            interp = start
        else:
            interp = (np.sin((1-t)*omega)*start + np.sin(t*omega)*finish) / sin_omega
        points.append(cartesian_to_latlon(interp))
    
    return np.asarray(points)



def check_empty_array(arr):
    """Convert list to numpy array with shape (0, 2) if empty."""
    arr = np.array(arr)
    if arr.size == 0:
        warnings.warn("Feature has not been projected in both directions. Feature may extend beyond available data", ModuleWarning)
        return np.empty((0, 2))
    return arr


# def geofeature_projection # new name?
def great_circle_to_bbox(coords, lat_bounds=None, lon_bounds=None, step=0.1,
                         extend_with_distance=None,
                         extend_proportionally=None):
    """
    Extrapolates a great circle path forward and backward until it intersects a bounding box.

    Parameters:
    - coords: array-like, shape (2,2), [[lat1, lon1], [lat2, lon2]]
    - lat_bounds: tuple, (min_lat, max_lat)
    - lon_bounds: tuple, (min_lon, max_lon)
    - step: float, step size in degrees for extrapolation (smaller for more accuracy)

    Returns:
    - np.ndarray of shape (N, 2) containing (lat, lon) points along the extended great circle.
    """
    (lat1, lon1), (lat2, lon2) = coords

    # Step 1: Compute initial great circle path
    N = 50  # Initial number of points along the segment
    great_circle_path = great_circle_points((lat1, lon1), (lat2, lon2), N)
    # Define the great-circle azimuth (bearing)
    bearing_fore = surface_bearing(lat1, lon1, lat2, lon2)
    bearing_aft = (bearing_fore + 180) % 360
    distance = haversine_angle(lat1, lon1, lat2, lon2)

    if extend_with_distance is not None:
        extended_distance = extend_with_distance # needs to be in degrees currently, not a distance
    elif extend_proportionally is not None:
        extended_distance = distance * extend_proportionally
    else:
        extended_distance = None

    if extended_distance is not None:
        outside_initial = project_bearing(lat1, lon1, bearing_aft, extended_distance)
        inside_initial = project_bearing(lat1, lon1, bearing_fore, extended_distance)
        inside_final = project_bearing(lat2, lon2, bearing_aft, extended_distance)
        outside_final = project_bearing(lat2, lon2, bearing_fore, extended_distance)

        extraction_locs = np.asarray([outside_initial, (lat1, lon1), inside_initial,
                                         inside_final, (lat2, lon2), outside_final])
        dlon = np.diff(extraction_locs[:,1])
        if not (np.all(dlon >= 0) or np.all(dlon <= 0)):
            print(extraction_locs[:,1])
            print(np.diff(extraction_locs[:,1]))
            print(extraction_locs)
            raise ValueError("Longitude values are non-monotonic since projected points overlap.")
       # backward_extension = np.array([outside_initial])
        #forward_extension = np.array([outside_final])
        #extended_path = np.vstack([backward_extension, great_circle_path, forward_extension])
        return extraction_locs
    

    else:
        if lat_bounds is None:
            raise ValueError("Latitude bounds must be provided if not projecting according to feature size")
        if lon_bounds is None:
            raise ValueError("Longitude bounds must be provided if not projecting according to feature size")

        #if not isinstance(lat_bounds, (list, tuple, np.ndarray)) or len(lat_bounds) != 2:
        #    raise ValueError("Latitude bounds must be a list, tuple, or array of length 2.")
        #if not isinstance(lon_bounds, (list, tuple, np.ndarray)) or len(lon_bounds) != 2:
        #    raise ValueError("Longitude bounds must be a list, tuple, or array of length 2.")


        # Step 2: Extend forward and backward beyond the given segment
        forward_extension = []
        backward_extension = []

        # Extend forward
        lat_f, lon_f = lat2, lon2
        while lat_bounds[0] <= lat_f <= lat_bounds[1] and lon_bounds[0] <= lon_f <= lon_bounds[1]:
            lat_f, lon_f = project_bearing(lat_f, lon_f, bearing_fore, step)
            forward_extension.append((lat_f, lon_f))
        forward_extension = check_empty_array(forward_extension)

        # Extend backward
        #bearing_backward = (bearing + 180) % 360  # Reverse direction
        lat_b, lon_b = lat1, lon1
        while lat_bounds[0] <= lat_b <= lat_bounds[1] and lon_bounds[0] <= lon_b <= lon_bounds[1]:
            lat_b, lon_b = project_bearing(lat_b, lon_b, bearing_aft, step)
            backward_extension.insert(0, (lat_b, lon_b))  # Insert at the start
        backward_extension = check_empty_array(backward_extension)
        
        # Combine backward, original, and forward points
        extended_path = np.vstack([backward_extension, great_circle_path, forward_extension])

        return extended_path