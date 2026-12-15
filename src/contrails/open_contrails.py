import numpy as np
import tensorflow as tf

def parse_example(serialized_example: bytes) -> dict[str, tf.Tensor]:
    # GOES-16 ABI band 8 - 16
    goes_bands = ('upper_vapor', 'mid_vapor', 'low_vapor', 'cloud_top', 'ozone',
                'data_10um', 'data_11um', 'data_12um', 'co2')
    feature_spec = {band: tf.io.FixedLenFeature([], tf.string) for band in goes_bands}
    feature_spec.update({
        'brightness_temperature_difference':  tf.io.FixedLenFeature([], tf.string),  # data_11um - data_12um
        'human_pixel_masks': tf.io.FixedLenFeature([], tf.string),
        'human_individual_masks': tf.io.FixedLenFeature([], tf.string),
        'human_individual_instance_masks': tf.io.FixedLenFeature([], tf.string),
        'n_times_before': tf.io.FixedLenFeature([], tf.int64),
        'n_times_after': tf.io.FixedLenFeature([], tf.int64),
        # Projection params
        'projection_wkt': tf.io.FixedLenFeature([], tf.string),
        'col_min': tf.io.FixedLenFeature([], tf.float32),
        'row_min': tf.io.FixedLenFeature([], tf.float32),
        'col_size': tf.io.FixedLenFeature([], tf.float32),
        'row_size': tf.io.FixedLenFeature([], tf.float32),
        # Timestamp
        'timestamp': tf.io.FixedLenFeature([], tf.int64),  # approximate timestamp
        'satellite_scan_starts': tf.io.VarLenFeature(tf.int64),  # timestamp from original file
    })
    features = tf.io.parse_single_example(serialized_example, feature_spec)
    for key in [*goes_bands, 'brightness_temperature_difference']:
        features[key] = tf.io.parse_tensor(features[key], tf.double)
    features['human_pixel_masks'] = tf.io.parse_tensor(features['human_pixel_masks'], tf.int32)
    features['human_individual_masks'] = tf.io.parse_tensor(features['human_individual_masks'], tf.int32)
    features['human_individual_instance_masks'] = tf.io.parse_tensor(features['human_individual_instance_masks'], tf.int32)

    return features



_T11_BOUNDS = (243, 303)
_CLOUD_TOP_TDIFF_BOUNDS = (-4, 5)
_TDIFF_BOUNDS = (-4, 2)



def normalize_range(data, bounds):
	"""Maps data to the range [0, 1]."""
	return (data - bounds[0]) / (bounds[1] - bounds[0])



def false_color_image(brightness_temperatures, stack=True):
	"""Generates ash false color image from GOES brightness temperatures."""
	r = normalize_range(brightness_temperatures['data_12um'] - brightness_temperatures['data_11um'], _TDIFF_BOUNDS)
	g = normalize_range(brightness_temperatures['data_11um'] - brightness_temperatures['cloud_top'], _CLOUD_TOP_TDIFF_BOUNDS)
	b = normalize_range(brightness_temperatures['data_11um'], _T11_BOUNDS)
	return np.clip(np.stack([r, g, b], axis=-1), 0, 1)



def tfrecord_length(dataset):
    """
    Returns the number of records in a TFRecord dataset.
    """
    return dataset.reduce(
        tf.constant(0), lambda x, _: x + 1
    ).numpy()
