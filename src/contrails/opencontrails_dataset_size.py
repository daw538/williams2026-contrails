###############################
### Daniel A. Williams 2025 ###
###############################
#
# Script to calculate the size of TRECORD files in the Open Contrails dataset
#

import os, sys, glob
from pathlib import Path
repo_root = Path(__file__).resolve().parents[2]
os.chdir(repo_root)

import typer
import tensorflow as tf
from tqdm.auto import tqdm
import concurrent.futures
import pandas as pd

app = typer.Typer(no_args_is_help=True)


#####################################################
# #%% FUNCTIONS FOR CALCULATING LENGTH OF TFRECORDS
#####################################################
def tfrecord_length(dataset: tf.data.TFRecordDataset) -> int:
    """
    Returns the number of records in a TFRecord dataset.
    """
    return dataset.reduce(tf.constant(0), lambda x, _: x + 1).numpy()


def load_tfrecord_dataset(path: str) -> tf.data.TFRecordDataset:
    """
    Load a TFRecord file into a TensorFlow dataset.
    """
    return tf.data.TFRecordDataset(path)


def total_tfrecord_length(tfrecord_paths: list) -> list:
    lengths = []

    # Use ThreadPoolExecutor to parallelize the computation
    with concurrent.futures.ThreadPoolExecutor() as executor:
        # Submit all tasks to the executor
        future_to_path = {executor.submit(tfrecord_length, load_tfrecord_dataset(path)): path for path in tfrecord_paths}

        # As each future completes, retrieve the result
        for future in tqdm(concurrent.futures.as_completed(future_to_path), 
                           desc='Calculating lengths', 
                           total=len(tfrecord_paths), 
                           dynamic_ncols=True):
            path = future_to_path[future]
            try:
                length = future.result()
                filename = os.path.basename(path)
                lengths.append((filename, length))
                tqdm.write(f"{filename}: {length}")
            except Exception as e:
                tqdm.write(f"Error processing {path}: {e}")

    return lengths


@app.command()
def calculate_tfrecord_sizes(
        base_dir: str = typer.Argument(..., help="Base directory containing TFRecord files"),
        pattern: str = typer.Option('train.tfrecords-000*', help="Pattern to match TFRecord files"),
        output_csv: str = typer.Option('tfrecord_sizes.csv', help="Output CSV file to save TFRecord sizes")
    ) -> None:
    """
    Calculate the size of TFRecord files in the specified directory.
    """

    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"The directory {base_dir} does not exist.")
    
    file_string = os.path.join(base_dir, pattern)
    file_list = sorted(tf.io.gfile.glob(file_string))
    
    if not file_list:
        raise FileNotFoundError(f"No TFRecord files found matching the pattern {file_string}.")
    
    tfrecord_paths = pd.DataFrame(total_tfrecord_length(file_list), columns=['filename', 'length'])

    #display(tfrecord_paths)
    
    # Append results to a CSV file
    csv_file = os.path.join(base_dir, output_csv)
    with open(csv_file, 'w') as f:
        tfrecord_paths.to_csv(f, header=False, index=False)
    
    # Re-import CSV file to ensure it is sorted and reset index, then save again
    df_records = pd.read_csv(csv_file, names=['filename', 'length']).sort_values('filename', ascending=True).reset_index(drop=True)
    df_records.to_csv(csv_file, index=False, header=True, mode='w')
    return


#####################################################
# Main script to calculate the size of TFRecord files
#####################################################
if __name__ == "__main__":
    app()
# Run the Typer app
