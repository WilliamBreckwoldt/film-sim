import matplotlib.pyplot as plt
from scipy.stats import lognorm
import numpy as np


def grain_batch(
    grain_map,
    preset,
    num_buckets,
    bucket,
):
    aspect_ratio = preset["width"] / preset["height"]
    zoom = 25

    fig_size = 8
    _, ax = plt.subplots(
        figsize=(fig_size * aspect_ratio, fig_size),
    )
    grain_layer = grain_map["grains"]
    mask = (zoom * grain_layer[:, 0] <= 1) & (zoom * grain_layer[:, 1] <= 1)
    grain_layer_subset = grain_layer[mask, :]
    ax.scatter(
        grain_layer_subset[:, 0],
        grain_layer_subset[:, 1],
        s=grain_layer_subset[:, 2],
        c="blue",
        alpha=0.3,
    )

    visible_grains = sum(mask)

    ax.set_title(
        f"Grain Map - {zoom:.0f}x Zoom ({visible_grains:.0f} grains visible)"
    )
    ax.set_xbound(0, 1 / zoom)
    ax.set_ybound(0, 1 / zoom)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.show()

    ## Plot grain sizes
    grain_sizes = grain_layer[:, 2]

    mean = preset["grain_size_mean"]
    std = preset["grain_size_std"]

    # sigma^2 = ln(1 + (variance / mean^2))
    variance = std**2
    sigma_sq = np.log(1 + (variance / (mean**2)))
    sigma = np.sqrt(sigma_sq)

    # mu = ln(mean) - (sigma^2 / 2)
    mu = np.log(mean) - (sigma_sq / 2)

    # Generating dummy data for this example
    grain_sizes = grain_layer[:, 2]

    # Get x-values for the 0.1th and 99.9th percentiles
    x_min = lognorm.ppf(0.001, s=sigma, scale=np.exp(mu))
    x_max = lognorm.ppf(0.999, s=sigma, scale=np.exp(mu))

    plt.xlim(x_min, x_max)

    # 2. PLOT THE HISTOGRAM
    # Note: density=True is crucial. It normalizes the histogram so the
    # area under the bars sums to 1, making it comparable to the PDF curve.
    count, bins, ignored = plt.hist(
        grain_sizes,
        bins=16,
        density=True,
        alpha=0.6,
        color="skyblue",
        edgecolor="black",
        label="Data",
    )

    # 3. CALCULATE THE LOG-NORMAL CURVE
    # Create an x-axis range based on the histogram bins
    x = np.linspace(x_min, x_max, 1000)

    # Calculate the PDF (Probability Density Function)
    # Important: scale must be exp(mu)
    pdf = lognorm.pdf(x, s=sigma, scale=np.exp(mu))

    # 4. PLOT THE CURVE
    plt.plot(
        x,
        pdf * num_buckets,
        "r-",
        linewidth=2,
        label=f"Log-Normal PDF\n(mu={mu}, sigma={sigma})",
    )

    # 5. FORMATTING
    plt.title(
        f"Grain Size Distribution - Bucket {bucket+1:.0f} of {num_buckets:.0f} ({len(grain_sizes):,.0f} grains)"
    )
    plt.xlabel("Grain Size")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.grid(axis="y", alpha=0.5)

    plt.show()


def orders(thread_orders):
    fig, ax = plt.subplots(figsize=(10, 6))

    # Lists to handle x-axis labeling later
    x_positions = []
    x_labels = []

    # 3. Iterate and Plot
    # We loop through each thread (each bar)
    for x_index, thread in enumerate(thread_orders):

        # Track the "bottom" of the next segment
        current_bottom = 0

        # Store label for x-axis
        # (Assuming there might be an ID, otherwise use index)
        label = thread.get("id", f"{x_index+1}")
        x_positions.append(x_index)
        x_labels.append(label)

        # Loop through the orders (the segments of the stack)
        for order in thread["orders"]:
            grains = order["num_grains"]
            color = order["color"]
            bucket_label = order["bucket"]

            # Plot the bar segment
            # x_index = horizontal position
            # grains = height
            # bottom = where this segment starts on the y-axis
            bar = ax.bar(
                x_index,
                grains,
                bottom=current_bottom,
                color=color,
                edgecolor="white",
                width=0.6,
            )

            # Add the label inside the bar
            # We calculate the center point (bottom + half height)
            y_center = current_bottom + (grains / 2)

            # Only label if the segment is big enough to be readable
            if grains > 5:
                ax.text(
                    x_index,
                    y_center,
                    bucket_label,
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="black",
                )

            # Update the bottom for the next segment in this stack
            current_bottom += grains

    # 4. Formatting
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Number of Grains")
    ax.set_ylabel("Thread Number")
    ax.set_title("Stacked Grain Orders by Thread")

    # Optional: Remove top and right borders for a cleaner look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()


def dye_stack(dye_stack_in):
    fig, ax = plt.subplots(figsize=(16, 8))

    ax.imshow(np.clip(dye_stack_in, 0, 1))
    ax.set_title("Dye Density (Additive View)")
    ax.axis("off")

    plt.tight_layout()
    plt.show()


def light_map(light_map_in):
    fig, ax = plt.subplots(figsize=(16, 8))

    ax.imshow(np.clip(light_map_in, 0, 1))
    ax.set_title("Dye Density (Additive View)")
    ax.axis("off")

    plt.tight_layout()
    plt.show()
