###############################
### Daniel A. Williams 2025 ###
###############################
#
# Identifies contrails in the Open Contrails dataset and saves their extraction
# points (lat/lon of all six boundary points + image timestamp) to NetCDF.
# Climate variables at these points are extracted later by climate_extractor.py.
#

import os, sys
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
from typing import Optional
repo_root = Path(__file__).resolve().parents[2]
os.chdir(repo_root)

import typer
from tqdm.auto import tqdm
import numpy as np
import xarray as xr
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from contrails import open_contrails
from contrails import contrail_extraction
from contrails.namelist import load_or_exit, print_config_table
import geodata as gd

app = typer.Typer(no_args_is_help=True)

#####################################################
# #%% FUNCTIONS FOR PERFORMING CONTRAIL SAMPLING
#####################################################

def extract_contrails(lat_lims: tuple = (22.5,52.5),	# Latitude bounds
					  lon_lims: tuple = (-127.5,-57.5),	# Longitude bounds
					  start_date: str = '2019-04',
					  end_date: str = '2020-04',
					  do_clustering: bool = True,
					  min_members: int = 2,
					  eps_initial: float = 0.35,
					  eps_max: float = 4.0,
					  min_length: float = 20.0,
					  extend_proportionally: float = 0.3,
					  verbose: bool = False,
					  output_dir: str = 'data/williams2026_contrails',
					  dataset_dir: str = 'data/opencontrails_ng2024_dataset/20250305/tfrecords',
					  output_file: str | None = None,
					  skip_if_exists: bool = False) -> xr.Dataset | Path | None:
	# Resolve the output path; optionally skip the (slow) extraction entirely
	if output_file is None:
		date_str = datetime.now().strftime('%Y%m%d')
		output_file = f'{output_dir}/oc_contrail_points_{date_str}.nc'
	out_path = Path(output_file)
	if skip_if_exists and out_path.exists():
		print(f'Output file {out_path} already exists and skip_if_exists=true: skipping extraction.')
		return out_path

	# Import Open Contrails dataset
	# buffer_size = 1073741824  # 1 GB
	df_tfrecord_length = pd.read_csv(os.path.join(dataset_dir,'tfrecord_sizes.csv'))
	tfrecord_pattern = os.path.join(dataset_dir, 'train.tfrecords-000*')
	tfrecord_paths = sorted(tf.io.gfile.glob(tfrecord_pattern))
	tf_dataset = tf.data.TFRecordDataset(tfrecord_paths, num_parallel_reads=tf.data.AUTOTUNE)#, buffer_size=buffer_size)
	tf_dataset = tf_dataset.map(open_contrails.parse_example, num_parallel_calls=tf.data.AUTOTUNE)

	tf_filenames = [os.path.basename(f) for f in tfrecord_paths]
	tf_length =df_tfrecord_length.query('filename == @tf_filenames')['length'].sum()
	print(f'Images present in dataset: {tf_length}')


	# Start counters for contrail extraction
	idx = 0
	images_with_contrails = 0
	total_features = 0

	all_contrail_points = []
	all_contrail_times = []

	with tqdm(desc='Processing images',
			total=tf_length,
			bar_format='{desc}: {percentage:6.1f}%|{bar}{r_bar}'
			) as pbar:
		for idx, features in enumerate(tf_dataset.as_numpy_iterator()):
			# Filter images in dataset. Images that contain no manually tagged features nor ones that
			# fall within a timeframe and spatial domain of interest are disregarded from analysis.
			image_data = contrail_extraction.data_filtering(features,
												   start_date=start_date,
												   end_date=end_date,
												   lat_lims=lat_lims,
												   lon_lims=lon_lims,
												   verbose=verbose,
												   index=idx)
			if image_data == False:
				pbar.update(1)
				continue

			# Use tagging algorithm to locate contrails in images. If no contrails are found initially,
			# increase matching threshold up to a certain value. If none still found then skip image.
			geotagged_data = contrail_extraction.tag_contrails(image_data,
													  do_clustering=do_clustering,
													  min_members=min_members,
													  eps_initial=eps_initial,
													  eps_max=eps_max,
													  verbose=verbose,
													  counter=idx,
													  min_length=min_length)
			if geotagged_data is None:
				if verbose:
					tqdm.write(f'Image {idx+1} skipped: no contrails were tagged')
				pbar.update(1)
				continue

			if verbose:
				tqdm.write(f'Contrail features found in image {idx}: {len(geotagged_data['instance_lines_latlon'])}')

			# Compute the six extraction points for every contrail in the image. Points follow the
			# extended great circle in path order: o1, b1, i1, i2, b2, o2 (see extraction_points_to_dataset).
			contrail_limits = geotagged_data['instance_lines_latlon']
			n_features = len(contrail_limits)
			image_points = np.asarray([
				gd.great_circle_to_bbox(limits,
										geotagged_data['latb'],
										geotagged_data['lonb'],
										extend_proportionally=extend_proportionally)
				for limits in contrail_limits
			])
			all_contrail_points.append(image_points)
			all_contrail_times.append(np.full(n_features, geotagged_data['time']))

			images_with_contrails += 1
			percent_with_contrails = images_with_contrails/(idx+1)
			total_features += n_features

			pbar.set_postfix({'Img with Contrails': f'{images_with_contrails}/{(idx+1)} ({percent_with_contrails:4.2f})', 'Contrails': total_features})
			pbar.update(1)


	all_contrail_points = np.vstack(all_contrail_points)
	all_contrail_times = np.concatenate(all_contrail_times)
	print(f'Dataset extraction complete. Total images processed: {idx+1}. Total contrails identified: {total_features}')

	ds_points = contrail_extraction.extraction_points_to_dataset(all_contrail_points, all_contrail_times)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	ds_points.to_netcdf(out_path)
	print(f'Saved contrail extraction points to {out_path}')

	return ds_points


#####################################################
# #%% NAMELIST CONFIGURATION + CLI
#####################################################

@dataclass
class ContrailSamplerConfig:
    """All options for a contrail extraction run.

    Precedence: built-in defaults < namelist values < explicit CLI options.
    Set skip_if_exists = .true. to reuse an existing output_file instead of
    re-running the (slow) tfrecord extraction; set output_file to a fixed path
    to chain this stage's output into climate_extractor.
    """
    dataset_dir: str = 'data/opencontrails_ng2024_dataset/20250305/tfrecords'
    lat_bounds: list[float] = field(default_factory=lambda: [22.5, 52.5])
    lon_bounds: list[float] = field(default_factory=lambda: [-127.5, -57.5])
    start_date: str = '2019-04'
    end_date: str = '2020-04'
    do_clustering: bool = True
    min_members: int = 2
    eps_initial: float = 0.35
    eps_max: float = 4.0
    min_length: float = 20.0
    extend_proportionally: float = 0.3
    verbose: bool = False
    output_dir: str = 'data/williams2026_contrails'
    output_file: Path | None = None
    skip_if_exists: bool = False


@app.command()
def run_contrail_sampler(
    namelist_file: Optional[Path] = typer.Option(None, '--namelist', '-f', exists=True, file_okay=True, dir_okay=False,
                                                 help='Optional Fortran-style namelist file with run options '
                                                      '(see src/namelists/contrail_sampler.nml). CLI options override it.'),
    dry_run: bool = typer.Option(False, '--dry-run', help='Print the resolved configuration and exit without running.'),
    dataset_dir: Optional[str] = typer.Option(None, '--dataset-dir', help='Open Contrails tfrecords directory.'),
    lat_min: Optional[float] = typer.Option(None, '--lat-min', help='Southern latitude bound (deg N).'),
    lat_max: Optional[float] = typer.Option(None, '--lat-max', help='Northern latitude bound (deg N).'),
    lon_min: Optional[float] = typer.Option(None, '--lon-min', help='Western longitude bound (deg E).'),
    lon_max: Optional[float] = typer.Option(None, '--lon-max', help='Eastern longitude bound (deg E).'),
    start_date: Optional[str] = typer.Option(None, '--start-date', help="Start of analysis period, e.g. '2019-04'."),
    end_date: Optional[str] = typer.Option(None, '--end-date', help="End of analysis period, e.g. '2020-04'."),
    do_clustering: Optional[bool] = typer.Option(None, '--do-clustering/--no-clustering', help='Cluster tagged features.'),
    min_members: Optional[int] = typer.Option(None, '--min-members', help='DBSCAN min cluster members.'),
    eps_initial: Optional[float] = typer.Option(None, '--eps-initial', help='Initial DBSCAN epsilon.'),
    eps_max: Optional[float] = typer.Option(None, '--eps-max', help='Maximum DBSCAN epsilon.'),
    min_length: Optional[float] = typer.Option(None, '--min-length', help='Minimum contrail length (km).'),
    extend_proportionally: Optional[float] = typer.Option(None, '--extend-proportionally', help='Fractional extension beyond endpoints for o/i points.'),
    verbose: Optional[bool] = typer.Option(None, '--verbose/--quiet', help='Per-image logging.'),
    output_dir: Optional[str] = typer.Option(None, '--output-dir', help='Directory for the default date-stamped output file.'),
    output_file: Optional[Path] = typer.Option(None, '--output-file', help='Fixed output NetCDF path (chains into climate_extractor).'),
    skip_if_exists: Optional[bool] = typer.Option(None, '--skip-if-exists/--no-skip-if-exists',
                                                  help='Reuse output_file if it exists instead of re-running extraction.'),
) -> None:
    """
    Identify contrails in the Open Contrails dataset and save their extraction
    points (lat/lon of all six boundary points + image timestamp) to NetCDF.
    """
    cli = {
        'dataset_dir': dataset_dir,
        'lat_bounds': [lat_min, lat_max] if lat_min is not None and lat_max is not None else None,
        'lon_bounds': [lon_min, lon_max] if lon_min is not None and lon_max is not None else None,
        'start_date': start_date, 'end_date': end_date,
        'do_clustering': do_clustering, 'min_members': min_members,
        'eps_initial': eps_initial, 'eps_max': eps_max, 'min_length': min_length,
        'extend_proportionally': extend_proportionally, 'verbose': verbose,
        'output_dir': output_dir, 'output_file': output_file, 'skip_if_exists': skip_if_exists,
    }
    config = load_or_exit(ContrailSamplerConfig, namelist_file, cli, path_keys=('dataset_dir',))
    # Scalar bound overrides apply even when only one side is given on the CLI
    if lat_min is not None:
        config.lat_bounds[0] = lat_min
    if lat_max is not None:
        config.lat_bounds[1] = lat_max
    if lon_min is not None:
        config.lon_bounds[0] = lon_min
    if lon_max is not None:
        config.lon_bounds[1] = lon_max
    print_config_table(config, namelist_file if namelist_file else 'CLI defaults')
    if dry_run:
        typer.echo('Dry run: configuration OK, exiting without running.')
        return
    extract_contrails(
        lat_lims=tuple(config.lat_bounds), lon_lims=tuple(config.lon_bounds),
        start_date=config.start_date, end_date=config.end_date,
        do_clustering=config.do_clustering, min_members=config.min_members,
        eps_initial=config.eps_initial, eps_max=config.eps_max,
        min_length=config.min_length, extend_proportionally=config.extend_proportionally,
        verbose=config.verbose, output_dir=config.output_dir,
        dataset_dir=config.dataset_dir,
        output_file=str(config.output_file) if config.output_file else None,
        skip_if_exists=config.skip_if_exists,
    )


#####################################################
# #%% Main script
#####################################################

if __name__ == '__main__':
    app()
