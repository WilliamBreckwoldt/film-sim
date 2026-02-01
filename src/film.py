import multiprocessing

import numpy as np
import scipy.ndimage as ndimage


def develop(
    grain_activation_maps,
    scale_factors,
    preset,
    threads,
    light_map,
    ppi,
):

    num_grains = preset["total_grains"]
    dye_radius_microns = preset["dye_radius_microns"]
    film_thickness = preset["film_thickness"]

    # 1 inch = 25,400 microns.
    # If we scan at a certain PPI (Pixels Per Inch):
    pixels_per_micron = ppi / 25400.0

    # Package thread orders
    thread_orders = []
    for key, grain_activation_map in grain_activation_maps.items():
        color, bucket = key
        grain_activation_map = np.array(grain_activation_map, dtype=np.float32)
        blur_sigma = (
            dye_radius_microns * pixels_per_micron * scale_factors[bucket]
        )

        thread_orders.append(
            {
                "color": color,
                "blur_sigma": blur_sigma,
                "grain_activation_map": grain_activation_map,
            }
        )

    # Use a 'with' statement to ensure the pool is properly closed
    with multiprocessing.Pool(processes=threads) as p:
        thread_results = p.map(blur_dye, thread_orders)
        # thread_results is a list a list of dictionaries

    dye_densities = {}
    for thread_result in thread_results:
        color = thread_result["color"]
        dye_density = thread_result["dye_density"]

        # To normalize the peak amplitude back to 1.0
        # The factor is roughly 2 * pi * sigma^2
        # We will use an arbitrary parameter to tune the image, and
        # de-couple it from dye cloud radius by just incorporating
        # pixels_per_micron. This ensures the brightness of the image
        # does not change if the ppi changes.
        dye_density *= pixels_per_micron**2

        if color in dye_densities:
            dye_densities[color] += dye_density
        else:
            dye_densities[color] = dye_density

    # target_light = light_map.mean()

    # tolerance = 1e-2
    # # Define search bounds
    # low = 0.0
    # high = 200.0 * (3e7 / num_grains)
    # gain_factor = (low + high) / 2
    # average_light = 0
    # # Maximum iterations to prevent infinite loops
    # max_iterations = 100
    # flattened_dye_densities = {}
    # dye_stack = None  # Initialize so it doens't give an error
    # for i in range(max_iterations):

    #     # Apply flattening
    #     for color, dye_density in dye_densities.items():
    #         flattened_dye_densities[color] = np.tanh(
    #             dye_density * gain_factor * film_thickness
    #         )

    #     # Make the final stack to return
    #     dye_stack = np.stack(
    #         [
    #             flattened_dye_densities["red"],
    #             flattened_dye_densities["green"],
    #             flattened_dye_densities["blue"],
    #         ],
    #         axis=-1,
    #     )

    #     average_light = dye_stack.mean()

    #     # Check if we are within the desired tolerance
    #     if abs(average_light - target_light) <= tolerance:
    #         print(f"Converged in {i+1} iterations.")
    #         break

    #     # Adjust search bounds
    #     if average_light < target_light:
    #         low = gain_factor
    #     else:
    #         high = gain_factor

    #     gain_factor = (low + high) / 2

    # print(f"Final Gain: {gain_factor:.4f}. Average Light: {average_light:.4f}")

    target_light = light_map.mean()
    tolerance = 1e-2
    max_iterations = 100

    # --- Secant Method Initialization ---
    # Define search bounds (will only be used for the first two guesses)
    low = 100.0 * (3e7 / num_grains)
    high = 123.0 * (3e7 / num_grains)

    # Initial guesses and results
    # Use the bounds themselves or two points within the bounds for the first two "iterations"
    gain_factor_0 = low
    gain_factor_1 = high

    # Store results for the secant calculation
    average_light_0 = 0.0  # Will be calculated in the first iteration
    average_light_1 = 0.0  # Will be calculated in the second iteration

    # Pointers for the current guess and its result
    gain_factor_curr = gain_factor_1
    average_light_curr = 0

    flattened_dye_densities = {}
    dye_stack = None

    for i in range(max_iterations):

        # Use the current gain_factor for the calculation
        gain_factor = gain_factor_curr

        # Apply flattening
        for color, dye_density in dye_densities.items():
            # Note: film_thickness is assumed to be defined outside this snippet
            flattened_dye_densities[color] = np.tanh(
                dye_density * gain_factor * film_thickness
            )

        # Make the final stack
        dye_stack = np.stack(
            [
                flattened_dye_densities["red"],
                flattened_dye_densities["green"],
                flattened_dye_densities["blue"],
            ],
            axis=-1,
        )

        average_light_curr = dye_stack.mean()
        error_curr = average_light_curr - target_light

        # Check for convergence
        if abs(error_curr) <= tolerance:
            print(f"Converged in {i+1} iterations.")
            break

        # --- Secant Step ---
        if i == 0:
            # First iteration: calculate result for gain_factor_0 (low bound)
            # This point will serve as the first historical point (x_i-1, f(x_i-1))
            gain_factor_0 = gain_factor_curr
            average_light_0 = average_light_curr
            # For the next guess, jump to the other end of the search space
            # This provides a wide secant line for the first projection
            gain_factor_curr = high if average_light_0 < target_light else low

        elif i == 1:
            # Second iteration: calculate result for gain_factor_1 (high/low bound)
            gain_factor_1 = gain_factor_curr
            average_light_1 = average_light_curr

            # The next guess uses the Secant formula on (0) and (1)
            # We are solving for the root: gain_factor_next where error = 0

            # Secant formula: x_next = x_curr - f(x_curr) * (x_curr - x_prev) / (f(x_curr) - f(x_prev))
            delta_f = average_light_1 - average_light_0
            delta_x = gain_factor_1 - gain_factor_0

            if abs(delta_f) < 1e-9:  # Avoid division by zero (flat slope)
                # Fallback to bisection if the function is flat
                gain_factor_next = (low + high) / 2
            else:
                gain_factor_next = (
                    gain_factor_1 - (error_curr * delta_x) / delta_f
                )

            # Update history for the next iteration (i=2)
            gain_factor_0 = gain_factor_1
            average_light_0 = average_light_1
            gain_factor_1 = gain_factor_next

            gain_factor_curr = (
                gain_factor_next  # Prepare for the next loop run
            )

        else:
            # i >= 2: Standard Secant Iteration

            # Recalculate the difference in function values (errors)
            error_prev = average_light_0 - target_light
            delta_f = error_curr - error_prev
            delta_x = gain_factor_1 - gain_factor_0

            if abs(delta_f) < 1e-9:  # Avoid division by zero
                # Fallback to bisection (safe guess)
                gain_factor_next = (gain_factor_1 + gain_factor_0) / 2
            else:
                # Secant formula
                gain_factor_next = (
                    gain_factor_1 - (error_curr * delta_x) / delta_f
                )

            # Update the history (shift points: point 0 becomes the old point 1, point 1 becomes the new point)
            gain_factor_0 = gain_factor_1
            average_light_0 = average_light_curr
            gain_factor_1 = gain_factor_next

            gain_factor_curr = (
                gain_factor_next  # Prepare for the next loop run
            )

        # Optional: Keep the next guess within the original bounds to prevent divergence
        # gain_factor_curr = np.clip(gain_factor_curr, low, high)

    # Final print statements remain the same, using the last calculated values
    print(
        f"Final Gain: {gain_factor_curr:.4f}. Average Light: {average_light_curr:.4f}"
    )

    return dye_stack


def blur_dye(thread_order):
    grain_activation_map = thread_order["grain_activation_map"]
    color = thread_order["color"]
    blur_sigma = thread_order["blur_sigma"]

    dye_density = ndimage.gaussian_filter(
        grain_activation_map, sigma=blur_sigma
    )

    thread_result = {
        "color": color,
        "dye_density": dye_density,
    }

    return thread_result
