import random
import importlib
import multiprocessing

import numpy as np

import src.constants as c
import src.presets as presets
import src.grain_dist as grain_dist
import src.visualize as visualize
import src.light as light
import src.grain as grain
import src.film as film
import src.run_orders as run_orders
import src.save as save


importlib.reload(c)
importlib.reload(presets)
importlib.reload(grain_dist)
importlib.reload(visualize)
importlib.reload(light)
importlib.reload(grain)
importlib.reload(film)
importlib.reload(run_orders)
importlib.reload(save)


# region main
def film_simulation(
    image_name,
    exposure_adjustment=0,
    preset_name="low",
    threads=16,
    num_buckets=5,
    show_visualizations=False,
    ppi=6000,
):

    preset = presets.PRESETS[preset_name]

    total_grains = preset["total_grains"]
    print(f"Total Grains: {total_grains:,.0f}")

    # Create an object that represents the distribution of grain sizes and can
    # return the quantiles and whatnot for bucketing later
    grain_size_distributions, scale_factors = (
        grain_dist.create_grain_distrubutions(
            preset=preset,
            num_buckets=num_buckets,
        )
    )

    ## Create Light Map
    light_map = light.create_light_map(
        image_name=image_name,
        preset=preset,
    )
    print(
        f"Light map created ({light_map.dtype}, {light_map.nbytes / 1024**2} MB)"
    )

    ## Test grain generation
    if show_visualizations:
        grain_batch = {  # Initialize a placeholder
            "grains": None,
            "scale_factor": None,
        }

        bucket = random.randint(0, num_buckets - 1)

        grain.create_batch(
            grain_batch=grain_batch,
            grain_size_distributions=grain_size_distributions,
            scale_factors=scale_factors,
            num_grains=int(c.NUM_CALIBRATION_GRAINS),
            preset=preset,
            bucket=bucket,
        )

        visualize.grain_batch(
            grain_batch,
            preset,
            num_buckets=num_buckets,
            bucket=bucket,
        )

    ## Calibrate Exposure
    # To calibrate our exposure we will create and expose a single small batch
    # of grains and return the exposure adjustment. Here we will also have the
    # option to visualize the grain distribution

    grain_batch = {  # Initialize a placeholder
        "grains": None,
        "scale_factor": None,
    }

    grain.create_batch(
        grain_batch=grain_batch,
        grain_size_distributions=grain_size_distributions,
        scale_factors=scale_factors,
        num_grains=int(c.NUM_CALIBRATION_GRAINS),
        preset=preset,
    )

    exposure_calibration = 0
    for color in ["red", "green", "blue"]:
        exposure_calibration += grain.expose_batch(
            light_map=light_map,
            grain_batch=grain_batch,
            color=color,
            preset=preset,
            exposure_adjustment=exposure_adjustment,
        )
    exposure_calibration /= 3
    print(f"Average exposure adjustment: {exposure_calibration:.3f}x")

    # Generate, expose, develop multiple batches in parallel
    # Each batch should be in the same bucket and in the same color layer for
    # simplicity
    # We should use Pool.map or Pool.imap and return a dictionary that
    # information on the color layer and the density array

    # Figure out the work each thread needs to do:
    colors = ["red", "green", "blue"]
    combinations = [(c, b) for c in colors for b in range(num_buckets)]

    num_combinations = len(combinations)
    grains_in_each_combination = split_qty(total_grains, num_combinations)
    grains_in_each_thread = split_qty(total_grains, threads)

    # Split grains among threads combinations
    orders = []
    thread_orders = []
    max_grains_per_order = (
        c.MAX_GRAINS_AT_ONCE // threads + 1
    )  # must return int
    print(f"Max grains per order: {max_grains_per_order:,.0f}")
    grains_in_thread = grains_in_each_thread.pop()
    for i in range(num_combinations):
        color, bucket = combinations[i]
        grains_in_combination = grains_in_each_combination[i]
        while grains_in_combination > 0:

            # First find the biggest allocation amount that would fit in the order
            if grains_in_combination >= max_grains_per_order:
                grains_allocated = max_grains_per_order
            else:
                grains_allocated = grains_in_combination

            # But if that allocation exceeds the amount remaining in the
            # thread, we have to adjust the number:
            if grains_allocated > grains_in_thread:
                grains_allocated = grains_in_thread

            # Now subtract from grains in thread and combination, and add the
            # order
            grains_in_combination -= grains_allocated
            grains_in_thread -= grains_allocated

            orders.append(
                {
                    "color": combinations[i][0],
                    "bucket": combinations[i][1],
                    "num_grains": int(grains_allocated),
                }
            )

            # Move to the next thread if current thread is full
            if grains_in_thread > 0:
                # early return to make code below less indented
                continue

            thread_order = {
                "orders": orders,
                "grain_size_distributions": grain_size_distributions,
                "scale_factors": scale_factors,
                "light_map": light_map,
                "preset": preset,
                "exposure_adjustment": exposure_adjustment,
                "exposure_calibration": exposure_calibration,
                "ppi": ppi,
                "task_id": np.uint64(random.getrandbits(64)),
            }
            thread_orders.append(thread_order)
            orders = []

            # If there's any more items in grains_in_each_thread, pop it
            if grains_in_each_thread:
                grains_in_thread = grains_in_each_thread.pop()

    if show_visualizations:
        visualize.orders(thread_orders)
        for thread_order in thread_orders:
            print(thread_order["orders"])

    # Now we send this iterable to be processed!

    # print("------ TEST ORDER ------")
    # run_orders.run_orders(thread_orders[0])
    # print("------------------------")

    # Use a 'with' statement to ensure the pool is properly closed
    with multiprocessing.Pool(processes=threads) as p:
        thread_results = p.map(run_orders.run_orders, thread_orders)
        # thread_results is a list a list of dictionaries

    grain_activation_maps = {}
    for thread_result in thread_results:
        for key, active_map in thread_result.items():
            color, bucket = key
            if (color, bucket) in grain_activation_maps:
                grain_activation_maps[(color, bucket)] += active_map
            else:
                grain_activation_maps[(color, bucket)] = active_map

    # Now we develop this to film!
    dye_stack = film.develop(
        grain_activation_maps=grain_activation_maps,
        scale_factors=scale_factors,
        threads=threads,
        preset=preset,
        light_map=light_map,
        ppi=ppi,
    )

    if show_visualizations:
        visualize.dye_stack(dye_stack)

    save.ouput(
        dye_stack,
        image_name=image_name,
        preset_name=preset_name,
    )


# region split_qty
def split_qty(qty, divisior):
    # returns a list of integers split as evently as possible that sum to qty
    results = []

    for i in range(divisior):
        results.append(int((qty - sum(results)) // (divisior - i)))

    return results
