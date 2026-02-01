import numpy as np
import scipy.ndimage as ndimage
import importlib

import src.constants as c

importlib.reload(c)


# region create_grain_batch
def create_batch(
    grain_batch,
    num_grains: int,
    grain_size_distributions,
    scale_factors,
    preset,
    bucket=None,
):

    # Initialize array
    grain_batch["grains"] = np.zeros(
        shape=(num_grains, 7),
        dtype=np.float32,
    )

    # First we need to figure out how we want to divide up the grains per
    # layer. Each layer will have a third of the total grains; 80% of each
    # layer will be a jittered grid, the remaining 20% will be randomly placed.
    # Placement will be along the height from 0 to 1, and along the width from
    # 0 to 1. Because the final result is not square, we need to take into
    # account scaling for the jittered grid.
    aspect_ratio = preset["width"] / preset["height"]

    # We will use a generator so we can specify the datatype (float32) of outputs
    rng = np.random.default_rng()

    if num_grains < 100:
        rand_x = rng.random(num_grains, dtype=np.float32)
        rand_y = rng.random(num_grains, dtype=np.float32)
        # Append the random points to our jittered grid:
        grain_batch["grains"][:, 0] = rand_x
        grain_batch["grains"][:, 1] = rand_y
    else:
        # Let's determine the required rows and columns to get the target number of grains:
        # x * target_num_grains == rows * cols, where cols == rows * aspect_ratio
        # aspect_ratio * rows**2 == x * target_num_grains
        # rows**2 == x * target_num_grains / aspect_ratio
        x = c.ORDERED_AMOUNT
        rows = np.sqrt(x * num_grains / aspect_ratio)
        cols = rows * aspect_ratio
        # We want integers, so:
        rows = int(rows)
        cols = int(cols)
        remaining_grains = int(num_grains - (rows * cols))

        # First let's generate those random grains:
        rand_x = rng.random(remaining_grains, dtype=np.float32)
        rand_y = rng.random(remaining_grains, dtype=np.float32)

        # Now we can create the jittered grid!
        # Starting with the size of each grid cell:
        row_width = 1.0 / rows
        col_width = 1.0 / cols

        # Then we initialize all the points:
        x_coords = np.linspace(0, 1 - col_width, cols, dtype=np.float32)
        y_coords = np.linspace(0, 1 - row_width, rows, dtype=np.float32)

        initial_x, initial_y = np.meshgrid(x_coords, y_coords)

        # Generate random jitter for each cell
        # np.random.rand generates values in [0, 1)
        jitter_x = rng.random(size=(rows, cols), dtype=np.float32) * col_width
        jitter_y = rng.random(size=(rows, cols), dtype=np.float32) * row_width

        # Add jitter to the base grid
        final_x = initial_x + jitter_x
        final_y = initial_y + jitter_y

        # Append the random points to our jittered grid:
        grain_batch["grains"][:, 0] = np.concatenate(
            (final_x.flatten(), rand_x), axis=0
        )
        grain_batch["grains"][:, 1] = np.concatenate(
            (final_y.flatten(), rand_y), axis=0
        )

    if bucket is not None:
        grain_size_distributon = grain_size_distributions[bucket]
        scale_factor = scale_factors[bucket]
    else:
        grain_size_distributon = np.array(grain_size_distributions).flatten()
        num_buckets = len(scale_factors)
        grain_size_distributon = grain_size_distributon[::num_buckets]
        scale_factor = 1

    uniform_samples = rng.integers(
        low=0, high=256, size=num_grains, dtype=np.uint8
    )

    grain_sizes = grain_size_distributon[uniform_samples]

    grain_batch["scale_factor"] = scale_factor

    grain_batch["grains"][:, 2] = grain_sizes

    # That grain size will then factor into the sensitivity of each
    # individual grain:
    sensitivity = np.array(
        0.5 * (preset["grain_size_mean"] ** 0.5) / (grain_sizes**0.5),
        dtype=np.float32,
    )

    grain_batch["grains"][:, 3] = sensitivity

    # Adding a placeholders:
    # light will be index 4
    noise_scale = c.ACTIVATION_NOISE
    grain_batch["grains"][:, 5] = (
        rng.standard_normal(size=num_grains, dtype=np.float32) * noise_scale
    )  # noise

    # print(
    #     f"Grain array is {grain_batch["grains"].nbytes / 1024**2} MB ({grain_batch["grains"].dtype})"
    # )


# region expose_batch
def expose_batch(
    light_map,
    grain_batch,
    color,
    preset,
    exposure_adjustment=0,
    exposure_calibration=None,
):

    color_to_channel = {
        "red": 0,
        "green": 1,
        "blue": 2,
    }

    pixel_height, pixel_width, _ = light_map.shape

    grains = grain_batch["grains"]

    light_map_channel = light_map[:, :, color_to_channel[color]]

    grains_x = (
        grains[:, 0] * pixel_width
    )  # Convert from (0-1) to px coordinates
    grains_y = (
        grains[:, 1] * pixel_height
    )  # Convert from (0-1) to px coordinates

    light_values = ndimage.map_coordinates(
        light_map_channel,
        [grains_y, grains_x],
        order=1,
        mode="reflect",  # try reflect and nearest and other modes
    )
    light_values = np.clip(light_values, 0, 1).astype(np.float32)

    grain_batch["grains"][:, 4] = light_values

    exposure_mult = (
        2**exposure_adjustment
    )  # Used as global exposure adjustment
    average_light_target = np.mean(light_values) * exposure_mult

    threshold = grains[:, 3]
    noise = grains[:, 5]

    if exposure_calibration:
        # If exposure_calibration was provided:
        activated = exposure_calibration * (light_values + noise) > threshold
        grain_batch["grains"][:, 6] = activated
        return exposure_calibration
    # else, do the following to determine the exposure_calibration

    # ## Adjust exposure to hopefully match the exposure of the original image
    tolerance = 1e-3

    # Define search bounds
    low = 0.0
    high = 4.0
    exposure_calibration = (low + high) / 2
    average_light = 0
    # Maximum iterations to prevent infinite loops
    max_iterations = 100
    for i in range(max_iterations):
        # Apply the current exposure_calibration

        # Calculate activation
        activated = exposure_calibration * (light_values + noise) > threshold

        grain_batch["grains"][:, 6] = activated

        # Calculate current average_light
        average_light = np.mean(activated)

        # Check if we are within the desired tolerance
        if abs(average_light - average_light_target) <= tolerance:
            print(f"Converged in {i+1} iterations.")
            break

        # Adjust search bounds
        if average_light < average_light_target:
            low = exposure_calibration
        else:
            high = exposure_calibration

        exposure_calibration = (low + high) / 2

    print(
        f"Layer: {color}. Adjustment: {exposure_calibration:.4f}x. Average Light: {average_light:.4f}"
    )

    # We modified grain_map, no need to return anything.
    return exposure_calibration


# region develop_batch
def develop_batch(
    grain_map,
    preset,
    ppi,  # scan resolution pixels per inch
):
    # Instead of creating a blur around each individual grain, we will bucket
    # them into sizes then for each bucket plot them and apply a different
    # amount of blur. We can then stack these for the final product, but may
    # need to apply some clamping to prevent values over one.

    # 1 inch = 25,400 microns.
    # If we scan at a certain PPI (Pixels Per Inch):
    pixels_per_micron = ppi / 25400.0

    # Initialize some variables
    # preset height and width are in mm, we want to use pixels
    height = int(pixels_per_micron * preset["height"] * 1000)  # px
    width = int(np.rint(height * (preset["width"] / preset["height"])))  # px
    print(f"Resolution: {height}x{width} at {ppi}ppi")

    grain_layer = grain_map["grains"]

    active_grains = grain_layer[:, 6] == 1

    active_x = np.clip(
        grain_layer[active_grains, 0] * width, 0, width - 0.1
    ).astype(
        np.uint16
    )  # px
    active_y = np.clip(
        grain_layer[active_grains, 1] * height, 0, height - 0.1
    ).astype(
        np.uint16
    )  # px

    # 3. Rasterize and Blur
    canvas = np.zeros(shape=(height, width), dtype=np.uint8)
    print(canvas)
    np.add.at(canvas, (active_y, active_x), 1)

    return canvas
