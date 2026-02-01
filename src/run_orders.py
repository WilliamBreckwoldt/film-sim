import importlib

import src.grain as grain
import src.constants as c

importlib.reload(grain)
importlib.reload(c)


def run_orders(orders_dict):
    # This is to be run in parallel

    # Unpack the orders for this thread:
    orders = orders_dict["orders"]
    preset = orders_dict["preset"]
    light_map = orders_dict["light_map"]
    exposure_calibration = orders_dict["exposure_calibration"]
    exposure_adjustment = orders_dict["exposure_adjustment"]
    task_id = orders_dict["task_id"]
    grain_size_distributions = orders_dict["grain_size_distributions"]
    scale_factors = orders_dict["scale_factors"]
    ppi = orders_dict["ppi"]

    # Here consolidate the orders in case any are in the same color and bucket

    grain_batch = {  # Initialize a placeholder
        "grains": None,
        "scale_factor": None,
    }

    order_count = 0
    results = {}
    for order in orders:
        order_count += 1
        print(
            f"Order {order_count:.0f} of {len(orders):.0f}, {order["num_grains"]:.0f} grains:"
        )

        color = order["color"]
        bucket = order["bucket"]
        num_grains = order["num_grains"]

        grain.create_batch(
            grain_batch=grain_batch,
            grain_size_distributions=grain_size_distributions,
            scale_factors=scale_factors,
            num_grains=num_grains,
            preset=preset,
            bucket=bucket,
        )

        grain.expose_batch(
            light_map=light_map,
            grain_batch=grain_batch,
            color=color,
            preset=preset,
            exposure_adjustment=exposure_adjustment,
            exposure_calibration=exposure_calibration,
        )

        active_map = grain.develop_batch(
            grain_map=grain_batch,
            preset=preset,
            ppi=ppi,
        )

        # Either add the result to an existing bucket, or create a new bucket
        if (color, bucket) in results:
            results[(color, bucket)] += active_map
        else:
            results[(color, bucket)] = active_map

    return results
