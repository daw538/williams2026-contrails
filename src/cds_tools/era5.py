
import typer, os, sys, glob, time
from typing import Dict, List, Union, Optional
from rich.console import Console
from rich.table import Table

import numpy as np
import xarray as xr
from datetime import datetime
from dateutil.relativedelta import relativedelta
from calendar import monthrange
from tqdm.auto import tqdm
from tqdm.rich import tqdm as tqdm_rich
import numcodecs.blosc as blosc
from dask.diagnostics.progress import ProgressBar


"""
A collection of tools for downloading an preprocessing ERA5 data from the Climate Data Store (CDS) API.
"""


app = typer.Typer(no_args_is_help=True)


def get_grid_bounds_from_user():
    # CDS specifies grid in (N, W, S, E) limits
    limit_N = input("Enter northern limit for grid: ")
    limit_W = input("Enter western limit for grid: ")
    limit_S = input("Enter southern limit for grid: ")
    limit_E = input("Enter eastern limit for grid: ")
    grid_bounds = [
                float(limit_N),
                float(limit_W),
                float(limit_S),
                float(limit_E)
    ]
    return grid_bounds


def get_time_bounds_from_user():
    start_date = input("Enter initial period for data (e.g. YYYY-MM): ")
    end_date = input("Enter final period for data (e.g. YYYY-MM): ")
    return start_date, end_date


def calculate_grid_size(grid_bounds, grid_spacing):
    lat_size = int(np.abs(grid_bounds[0] - grid_bounds[2]) / grid_spacing[0]) + 1
    lon_size = int(np.abs(grid_bounds[1] - grid_bounds[3]) / grid_spacing[1]) + 1
    return lat_size, lon_size


def hours_between(start_date: str, end_date: str) -> int:
    """
    Calculate the number of days inclusive between two dates.

    Parameters:
    - start_date: Start date as a string in the format 'yyyy-mm-dd' or 'yyyy-mm'
    - end_date: End date as a string in the format 'yyyy-mm-dd' or 'yyyy-mm'

    Returns:
    - The number of days inclusive between the two dates.
    """
    def parse_date(date_str: str):
        """Parse date string in 'yyyy-mm-dd' or 'yyyy-mm' format."""
        try:
            return datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            # If parsing fails, try parsing as 'yyyy-mm'
            year, month = map(int, date_str.split('-'))
            # Assume the first day of the month for start date
            # and the last day of the month for end date
            if date_str == start_date:
                day = 1
            else:
                day = monthrange(year, month)[1]  # Last day of the month
            return datetime(year, month, day)

    start_time = parse_date(start_date)
    end_time = parse_date(end_date)
    delta = end_time - start_time
    days = delta.days + 1 # Days inclusive
    return days*24


def list_months(start: str, end: str) -> list[str]:
	start_date = datetime.strptime(start, "%Y-%m")
	end_date = datetime.strptime(end, "%Y-%m")
	n_months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
	list_of_datecodes = [
		(start_date + relativedelta(months=i)).strftime("%Y-%m") for i in range(n_months + 1)
	]
	return list_of_datecodes


@app.command()
def retrieve_era5_data(
    api_json: str = typer.Argument(None, help="Path to the required JSON file for the API request."),
    data_dir: str = typer.Option('data/', help="Directory to save the data."),
    filename: str = typer.Option('download', help="Base filename for output."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing files."),
    aggregate_vars: bool = typer.Option(False, "--agg-vars", help="Aggregate variables into a single file."),
    aggregate_time: bool = typer.Option(False, "--agg-time", help="Aggregate months into a single file (for large requests)."),
    file_fmt: str = typer.Option('grib', "--fmt", help="Output file format (e.g., 'grib', 'nc')."),
    interactive: bool = typer.Option(False, "--interactive", "-i", help="Interactively modify the API request."),
    ):
    """
    Retrieve data from the CDS API using a JSON request file.

    Parameters
    ----------
    api_request : Union[str, dict]
        Path to the required JSON file containing the API request, or a dictionary with the API request.
    data_dir : str, optional
        Directory to save the downloaded data. Default is 'data/'.
    filename : str, optional
        Base filename for the output files. Default is 'download'.
    overwrite : bool, optional
        Whether to overwrite existing files. Default is False.
    aggregate_vars : bool, optional
        If True, aggregate all variables into a single file. If False, save each variable as a separate file. Default is False.
    aggregate_time : bool, optional
        If True, aggregate all months into a single file. If False, save each month as a separate file (useful for large downloads). Default is False.
    file_fmt : str, optional
        Output file format (e.g., 'grib', 'nc'). Default is 'grib'.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `api_request` is neither a string (file path) nor a dictionary.

    Notes
    -----
    This function uses the CDS API to retrieve data based on the provided request. It supports progress reporting via tqdm and can handle both single and multiple variable downloads.
    """
    import cdsapi
    import json

    if not os.path.exists(data_dir):
        typer.echo(f"Specified directory does not exist. Creating directory {data_dir}")
        os.makedirs(data_dir, exist_ok=True)
    
    #if api_json is not None:
    #    with open(api_request, 'r') as f:
    #        api_request_data = json.load(f)
    #    typer.echo(f"Loaded API request from JSON file: {os.path.basename(api_json)}")
    #elif api_variable is not None:
    #    api_request_data = api_variable
    #else:
    #    raise ValueError("Either api_json or api_variable must be provided.")

    # Load API request from JSON file or use dict directly
    if isinstance(api_json, str):
        with open(api_json, 'r') as f:
            api_request_data = json.load(f)
    #elif isinstance(api_request, dict):
    #    api_request_data = api_request
    else:
        raise ValueError("api_request must be a path to a JSON file.")
    
    grid_bounds = api_request_data['area']
    grid_spacing = api_request_data['grid']
    start_date = f'{api_request_data['year'][0]}-{api_request_data['month'][0]}-{api_request_data['day'][0]}'
    final_date = f'{api_request_data['year'][-1]}-{api_request_data['month'][-1]}-{api_request_data['day'][-1]}'
    time_size = hours_between(start_date, final_date)
    press_size = len(api_request_data['pressure_level'])
    grid_size = calculate_grid_size(grid_bounds, grid_spacing)

    if interactive:
        typer.echo("Interactive mode enabled. You can modify the spatial domain of the API request before downloading.\n")
        console = Console()
        table = Table(title="Current Grid Settings")
        table.add_column("Parameter", style="cyan", no_wrap=True)
        table.add_column("Value", style="magenta")
        table.add_row("N Bound", str(grid_bounds[0]))
        table.add_row("S Bound", str(grid_bounds[2]))
        table.add_row("E Bound", str(grid_bounds[3]))
        table.add_row("W Bound", str(grid_bounds[1]))
        table.add_row("Lat Spacing", str(grid_spacing[0]))
        table.add_row("Lon Spacing", str(grid_spacing[1]))
        console.print(table)

        typer.echo(f"Current estimated grid size is (Time: {time_size}, Pressure: {press_size}, Lat: {grid_size[0]}, Lon: {grid_size[1]})")
        if typer.confirm("Would you like to change the current grid settings?", default=False):
            api_request_data['area'] = get_grid_bounds_from_user()
            grid_size = calculate_grid_size(api_request_data['area'], grid_spacing)

    # If looping over months, build date range
    if not aggregate_time:# or (interactive and typer.confirm("Download each month separately?", default=False)):
        #if not start_date or not end_date:
        #start_date, end_date = get_time_bounds_from_user()
        #date_range = list_months(start_date, end_date)
        date_range = list_months('2019-03', '2020-04')
        time_size = hours_between(date_range[0], date_range[-1])
    else:
        date_range = [None]  # Single request

    

    typer.echo(f"Estimated grid size is (Time: {time_size}, Pressure: {press_size}, Lat: {grid_size[0]}, Lon: {grid_size[1]})")

    if not typer.confirm("Proceed with the specified download?", default=True):
        typer.echo("Download aborted.")
        raise typer.Exit()

    print('\n  Initialising CDS API client...\n')
    # Initialise the CDS API client (if not already initialised)
    #try:
    #    client.status
    #    print("API client is initialised")
    #except (NameError, AttributeError):
    client = cdsapi.Client(quiet=False, debug=False, timeout=300, sleep_max=15)
    print('\n')

    if aggregate_vars:
        n_files = len(date_range)
    else:
        n_files = len(date_range) * len(api_request_data['variable'])



    with tqdm(total=n_files, desc='Downloading: ', leave=True, position=0) as pbar:
        for yymm in date_range:
            # Extract the components of the API request
            dataset = api_request_data['dataset']
            request = {key: api_request_data[key] for key in list(api_request_data.keys())[1:]}
            #request = {key: api_request_data[key] for key in api_request_data if key != 'dataset'}
            if yymm:
                #request['year'] = f'{yymm[:4]}'
                #request['month'] = f'{yymm[4:]}'
                yyyy, mm = yymm.split('-')
                request['year'] = yyyy
                request['month'] = mm
            if yymm:
                output_filename = f"{filename}_{yymm.replace('-', '')}"
            else:
                output_filename = filename

            if aggregate_vars:
                request['variable'] = list(request['variable'].values())
                target = os.path.join(data_dir, f'{output_filename}.{file_fmt}')
                if not overwrite and os.path.exists(target):
                        print(f"File {os.path.basename(target)} already exists. Skipping retrieval.");
                        pbar.update(1)
                        continue
                elif overwrite and os.path.exists(target):
                    print(f"File {os.path.basename(target)} will be overwritten.")
                    os.remove(target)

                client.retrieve(dataset, request, target);
                pbar.update(1)
            else:
                for var_key, var_name in request['variable'].items():
                    request['variable'] = [var_name]
                    target = os.path.join(data_dir, f'{output_filename}_{var_key}.{file_fmt}')
                    if not overwrite and os.path.exists(target):
                            tqdm.write(f"File {os.path.basename(target)} already exists. Skipping retrieval.")
                            pbar.update(1)
                            continue
                    elif overwrite and os.path.exists(target):
                        tqdm.write(f"File {os.path.basename(target)} will be overwritten.")
                        os.remove(target)

                    client.retrieve(dataset, request, target)
                    pbar.update(1)


def parse_filename(filename: str) -> Optional[tuple]:
    """
    Parse the filename to extract month and variable.
    Returns a tuple of (month, variable) or None if parsing fails.
    """
    try:
        basename = os.path.basename(filename)
        # Split on '_' and filter out empty strings
        parts = [p for p in basename.split('_') if p]

        # Minimum expected format: oc_usa_region_20250624_YYYYMM_var.grib
        if len(parts) < 4:
            return None

        # Locate the YYYYMM month token; the variable is everything after it,
        # rejoined with '_' so shortNames like 'avg_tdswrf' parse correctly
        month_idx = next((i for i, p in enumerate(parts) if len(p) == 6 and p.isdigit()), None)
        if month_idx is None or month_idx == len(parts) - 1:
            return None

        month = parts[month_idx]
        var = '_'.join(parts[month_idx + 1:]).split('.')[0]  # Remove file extension if present

        return (month, var)
    except Exception as e:
        print(f"Error parsing filename {filename}: {str(e)}")
        return None


def open_grib_file(file: str) -> xr.Dataset:
    """
    Open a GRIB file with proper chunking configuration
    """
    return xr.open_dataset(file,
                         engine='cfgrib',
                         chunks={'time': 24, 'latitude': 40, 'longitude': 40},
                         decode_timedelta=False,
                         backend_kwargs={'indexpath': ''})


def flatten_time_step(ds: xr.Dataset, month: Optional[str] = None) -> xr.Dataset:
    """
    Flatten forecast-mean fields from a (time, step) grid onto a single hourly
    valid-time axis.

    Time-mean radiation fields (avg_tdswrf, avg_tnlwrf, avg_tnswrf) are delivered
    as one-hour means from the 06/18 UTC ERA5 forecast runs, which cfgrib exposes
    as a (base time, step) grid. Each message's averaging window is
    [time + start step, time + end step), and following the CDS convention for
    accumulated fields the value is stamped at the END of the window
    (valid_time = time + end step). This matches the hourly valid times of the
    instantaneous analysis fields (t, r, z) exactly.

    cfgrib pads the (base, step) combinations missing from the file with NaN data
    at valid times outside the requested month, so trimming to `month` (YYYYMM,
    as parsed from the filename) removes the padding.

    Datasets without a 'step' dimension (analysis fields) are returned unchanged.
    """
    if 'step' not in ds.dims:
        return ds
    if 'valid_time' not in ds.coords:
        raise ValueError("Cannot flatten (time, step) grid without a 'valid_time' coordinate.")
    ds = (
        ds.rename({'time': 'base_time', 'step': 'step_hour'})
        .rename({'valid_time': 'time'})
        .drop_vars(['base_time', 'step_hour'])
        .stack(t=('base_time', 'step_hour'), create_index=False)
        .swap_dims({'t': 'time'})
        .sortby('time')
    )
    if month is not None:
        t0 = datetime.strptime(month, '%Y%m')
        t1 = t0 + relativedelta(months=1)
        in_month = (ds['time'] >= np.datetime64(t0.strftime('%Y-%m-%dT%H:%M:%S'))) & \
                   (ds['time'] < np.datetime64(t1.strftime('%Y-%m-%dT%H:%M:%S')))
        ds = ds.sel(time=in_month)
    # Put time first (matching the analysis-field datasets) and re-chunk the
    # stacked time axis back to per-hour chunks; after stacking, dask chunks span
    # whole forecast runs, which do not align with the Zarr chunk encoding.
    ds = ds.transpose('time', ...)
    ds = ds.chunk({'time': 24, 'latitude': 40, 'longitude': 40})
    return ds


@app.command()
def process_grib_to_zarr(
    input_dir: str = typer.Argument(..., help="Directory containing GRIB files"),
    #output_dir: str = typer.Argument(..., help="Directory to store output"),
    variable: Optional[str] = typer.Option(None, help="Variable to process (e.g., 't', 'r')"),
    start_month: Optional[str] = typer.Option(None, help="Start month in YYYY-MM format"),
    end_month: Optional[str] = typer.Option(None, help="End month in YYYY-MM format"),
    simulate_processing: bool = typer.Option(False, help="Simulate processing with delay"),
    compression_level: int = typer.Option(0, help="Compression level (0-9, 0=none, 1=fastest, 9=best)"),
    use_shuffle: bool = typer.Option(False, help="Apply shuffle filter to improve compression"),
    chunk_time: int = typer.Option(24, help="Time dimension chunk size"),
    chunk_press: int = typer.Option(27, help="Pressure level chunk size"),
    chunk_lat: int = typer.Option(40, help="Latitude chunk size"),
    chunk_lon: int = typer.Option(40, help="Longitude chunk size")
    ):
    """
    Convert GRIB files to Zarr format with optional filtering.
    """
    # Create output directory if it doesn't exist
    os.makedirs(input_dir, exist_ok=True)

    # Determine file pattern based on whether a variable was specified
    file_pattern = 'oc_usa_20250704_levels_*.grib'
    if variable:
        file_pattern = f'oc_usa_20250704_levels_*_{variable}.grib'

    # Find all matching files in the directory
    all_files = sorted(glob.glob(os.path.join(input_dir, file_pattern)))

    if not all_files:
        print(f"Error: No files found matching pattern '{file_pattern}' in directory '{input_dir}'")
        return

    # Extract all unique months and variables from available files
    all_months = set()
    all_vars = set()
    valid_files = []

    # First pass: collect metadata and validate files
    print("\nValidating files and collecting metadata...")
    for file in all_files:
        result = parse_filename(file)
        if result:
            month, var = result
            all_months.add(month)
            all_vars.add(var)
            valid_files.append(file)
        else:
            print(f"Warning: Skipping file with unexpected format: {os.path.basename(file)}")

    # If we didn't find any valid files, exit
    if not valid_files:
        print("Error: No valid files found matching the expected format")
        return

    # If no month specified, use the full range from the files
    if not start_month or not end_month:
        if all_months:
            # Convert month strings (YYYYMM) to datetime objects for sorting
            month_dates = [datetime.strptime(m, "%Y%m") for m in all_months]
            month_dates.sort()
            sorted_months = [m.strftime("%Y%m") for m in month_dates]

            # Use the earliest and latest months found
            start_month = datetime.strptime(sorted_months[0], "%Y%m").strftime("%Y-%m")
            end_month = datetime.strptime(sorted_months[-1], "%Y%m").strftime("%Y-%m")
            print(f"Date range not specified. Will process all available months from {start_month} to {end_month}")
        else:
            print("Error: No months found in available files")
            return

    # If no variable specified, inform user
    if not variable and all_vars:
        print(f"No variable specified. Will process all available variables: {', '.join(sorted(all_vars))}")

    # If we still don't have dates after auto-detection
    if not start_month or not end_month:
        if all_months:
            # Find min and max months again (in case the previous sorting didn't work)
            all_months_sorted = sorted([datetime.strptime(m, "%Y%m") for m in all_months])
            start_month = all_months_sorted[0].strftime("%Y-%m")
            end_month = all_months_sorted[-1].strftime("%Y-%m")
        else:
            print("Error: No months found in available files")
            return

    # Get the list of months to process
    try:
        processed_months = list_months(start_month, end_month)
        processed_months = [mmyy.replace('-', '') for mmyy in processed_months]
        month_set = set(processed_months)
    except Exception as e:
        print(f"Error in date parsing: {str(e)}")
        return

    # Second pass: filter files based on month and variable
    files_to_process = []
    for file in valid_files:
        result = parse_filename(file)
        if result:
            file_month, file_var = result
            month_match = file_month in month_set
            var_match = not variable or file_var == variable

            if month_match and var_match:
                files_to_process.append(file)

    n_files = len(files_to_process)
    # If no files match our criteria, inform the user
    if not files_to_process:
        print(f"Error: No files found matching criteria in directory '{input_dir}'")
        return

    # Display what we're about to process
    print("\nThe following files will be processed:")
    for file in sorted(files_to_process):
        print(f" - {os.path.basename(file)}")

    # Create output filename based on parameters
    if variable:
        output_path = os.path.join(input_dir, f'oc_usa_20250704_levels_{variable}_months_{start_month.replace("-", "")}_to_{end_month.replace("-", "")}.zarr')
    else:
        output_path = os.path.join(input_dir, f'oc_usa_20250704_levels_months_{start_month.replace("-", "")}_to_{end_month.replace("-", "")}.zarr')

    print(f"\nOutput will be saved to: {output_path}")

    if not simulate_processing and not typer.confirm("\nProceed with processing these files?", default=False):
        print("Operation cancelled.")
        return


    # Create the compressor configuration as a dictionary
    compressor_config = None
    if compression_level > 0:
        compressor_config = {
            'id': 'blosc',
            'cname': 'zstd',
            'clevel': compression_level,
            'shuffle': blosc.SHUFFLE if use_shuffle else blosc.NOSHUFFLE
        }

    def create_encoding(ds, variable=None):
        encoding = {}
        vars_to_encode = [variable] if variable else ds.data_vars.keys()
        for var in vars_to_encode:
            if var in ds.data_vars:
                dims = ds[var].dims
                chunks = {}
                if 'time' in dims:
                    chunks['time'] = chunk_time
                if 'isobaricInhPa' in dims:
                    chunks['isobaricInhPa'] = chunk_press
                if 'latitude' in dims:
                    chunks['latitude'] = chunk_lat
                if 'longitude' in dims:
                    chunks['longitude'] = chunk_lon

                actual_chunk_sizes = {}
                for dim, size in chunks.items():
                    if dim in ds[var].dims:
                        actual_chunk_sizes[dim] = size

                encoding_config = {}
                if actual_chunk_sizes:
                    encoding_config['chunks'] = tuple(actual_chunk_sizes.get(dim, -1) for dim in ds[var].dims)
                if compression_level > 0:
                    encoding_config['compressor'] = compressor_config

                if encoding_config:  # Only add if we have configuration
                    encoding[var] = encoding_config

        return encoding


    try:
        if simulate_processing:
            print("\nSimulating dry run of processing:")
            processed_count = 0
            with tqdm(files_to_process, desc="Simulating processing") as pbar:
                for file in pbar:
                    pbar.set_description(f"Processing {os.path.basename(file)}")
                    time.sleep(0.2)
                    processed_count += 1
            print(f"Processed {processed_count} files.")
        else:
            if variable:
                print(f"\nProcessing variable '{variable}' for months {start_month} to {end_month}")

                # Open first file to get structure and initialize Zarr store
                if not files_to_process:
                    print("No files found to process")
                    return

                with open_grib_file(files_to_process[0]) as ds:
                    ds = flatten_time_step(ds, parse_filename(files_to_process[0])[0])
                    if variable not in ds.data_vars:
                        print(f"Error: Variable '{variable}' not found in file {files_to_process[0]}")
                        return

                    # Get the encoding configuration
                    encoding = create_encoding(ds, variable=variable)

                    # Initialize the Zarr store
                    print(f"Creating Zarr store at {output_path}")
                    with ProgressBar():
                        ds[[variable]].to_zarr(output_path, mode='w', encoding=encoding, consolidated=True, zarr_format=2)

                    # Process remaining files with progress bar
                    print("\nProcessing files:")
                    with tqdm(files_to_process[1:], desc="Processing files", total=n_files, initial=1) as pbar:
                        for file in pbar:
                            pbar.set_description(f"Processing {os.path.basename(file)}")
                            with open_grib_file(file) as ds:
                                if variable in ds.data_vars:
                                    ds = flatten_time_step(ds, parse_filename(file)[0])
                                    with ProgressBar():
                                        ds[[variable]].to_zarr(output_path, mode='a', append_dim='time', consolidated=True, zarr_format=2)

                    print(f"\nProcessing complete. Zarr store saved to {output_path}")

            else:
                print(f"\nProcessing all variables for months {start_month} to {end_month}")

                # Get all unique variables from the files
                unique_vars = set()
                for file in files_to_process[:10]:  # Check first 10 files to get variable names
                    with open_grib_file(file) as ds:
                        unique_vars.update(ds.data_vars.keys())

                if not unique_vars:
                    print("Error: No variables found in available files")
                    return

                # Create an empty dataset with the correct structure
                with open_grib_file(files_to_process[0]) as ds:
                    # Create an empty dataset with all variables but no data
                    combined_ds = xr.Dataset()

                    # Get the encoding configuration
                    encoding = create_encoding(ds)

                    # Write empty structure to Zarr
                    print(f"Creating Zarr store at {output_path}")
                    # Create a dummy dataset with the structure
                    for var in unique_vars:
                        if var in ds.data_vars:
                            dims = ds[var].dims
                            coords = {dim: ds[dim] for dim in dims if dim in ds.coords}
                            if 'time' in coords:
                                coords['time'] = xr.DataArray([], dims=['time'])  # Empty time dimension

                            # Create an empty variable with the same structure
                            empty_var = xr.DataArray(
                                data=[],
                                dims=dims,
                                coords=coords,
                                attrs=ds[var].attrs
                            )
                            combined_ds[var] = empty_var

                    # Initialize the Zarr store with this structure
                    with ProgressBar():
                        combined_ds.to_zarr(output_path, mode='w', encoding=encoding, consolidated=True, zarr_format=2)

                    # Process all files and append to the Zarr store
                    print("\nProcessing files:")
                    with tqdm(files_to_process, desc="Processing files", total=n_files, initial=1) as pbar:
                        for file in pbar:
                            pbar.set_description(f"Processing {os.path.basename(file)}")
                            with open_grib_file(file) as ds:
                                for var in unique_vars:
                                    if var in ds.data_vars:
                                        # Append each variable to the Zarr store
                                        var_ds = ds[[var]].expand_dims({'time': ds.time})
                                        with ProgressBar():
                                            var_ds.to_zarr(output_path, mode='a', append_dim='time', consolidated=True, zarr_format=2)


                    print(f"\nProcessing complete. Zarr store saved to {output_path}")

    except Exception as e:
        print(f"Error occurred during processing: {str(e)}")
        if not simulate_processing and os.path.exists(output_path):
            import shutil
            print(f"Removing incomplete output at {output_path}")
            shutil.rmtree(output_path)
        raise


def import_preprocess(dataset):
    """
    Preprocess an xarray.Dataset by dropping and renaming variables whilst ensuring a 
    consistent order of dimensions.

    This function:
      - Renames 'isobaricInhPa' to 'press', 'latitude' to 'lat', and 'longitude' to 'lon'.
      - Drops the variables 'number', 'step', and 'valid_time' if present.
      - Reorders the latitude and longitude coordinates to be increasing if necessary.

    Parameters
    ----------
    dataset : xarray.Dataset
        The input dataset to preprocess.

    Returns
    -------
    xarray.Dataset
        The preprocessed dataset with renamed dimensions, dropped variables and sorted coordinates.
    """
    rename_vars = {
        "isobaricInhPa": "press",
        "latitude": "lat",
        "longitude": "lon"
    }
    # Single-level (2D) variables have no isobaricInhPa dimension; only rename what exists
    rename_vars = {old: new for old, new in rename_vars.items() if old in dataset.variables}

    dropped_vars = ['number', 'step', 'valid_time']
    existing_dropped = [var for var in dropped_vars if var in dataset.variables]
    if existing_dropped:
        print(f"Dropping variables: {', '.join(existing_dropped)}")
    dataset = dataset.drop_vars(dropped_vars, errors='ignore')
    dataset = dataset.rename(rename_vars)

    if (dataset['lat'][0] > dataset['lat'][-1]):
        print("Dataset flipped to reorder latitude co-ordinate.")
        dataset = dataset.isel(lat=slice(None, None, -1))
    if (dataset['lon'][0] > dataset['lon'][-1]):
        print("Dataset flipped to reorder longitude co-ordinate.")
        dataset = dataset.isel(lon=slice(None, None, -1))
    return dataset



kwargs_era5 = dict(engine="cfgrib", decode_timedelta=True, backend_kwargs={'indexpath':''})



def main():
    app()

if __name__ == "__main__":
    main()
