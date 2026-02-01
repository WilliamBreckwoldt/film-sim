import os
import numpy as np
from PIL import Image
import scipy.ndimage as ndimage

import matplotlib.pyplot as plt


# region create_light_map
def create_light_map(
    image_name,
    preset,
    add_halation=False,
):
    # For now we just want to represent the image, later we can add base fog
    # and halation

    input_folder = "inputs"
    filepath = os.path.join(input_folder, image_name)

    image = Image.open(filepath).convert("RGB")
    image_array = np.array(image).astype(np.float32) / 255.0

    pixel_height, pixel_width, _ = image_array.shape
    print(f"Original image size: {pixel_width}x{pixel_height} (px)")

    if add_halation:
        # Trying to add halation
        pixel_height, pixel_width, _ = image_array.shape
        # halation_strength = preset["hal_strength"]
        # halation_threshold = preset["hal_threshold"]
        # halation_radius = preset["hal_radius_mm"]
        halation_strength = 1
        halation_threshold = 0.95
        halation_radius = 0.3

        px_per_mm = pixel_width / preset["width"]
        blur_radius_px = halation_radius * px_per_mm
        red_channel = image_array[:, :, 0]
        halation_mask = np.maximum(0, red_channel - halation_threshold)
        # scale so max value is 1:
        halation_mask = (1 / (1 - halation_threshold)) * halation_mask
        # Add a non-linear relationship for faster fall-off:
        halation_mask = halation_mask**2

        glow_map = ndimage.gaussian_filter(halation_mask, sigma=blur_radius_px)

        # Scale glow_map up proportionally
        glow_map *= 0.005 * blur_radius_px**2
        glow_map = np.clip(glow_map, 0, 0.75)

        # The scattered light is tinted Red-Orange
        halo_color = np.array([1.0, 0.4, 0.1]).reshape(1, 1, 3)
        glow_3ch = np.expand_dims(glow_map, 2) * halo_color

        _, ax = plt.subplots(figsize=(16, 8))

        ax.imshow(glow_3ch)
        ax.set_title("Halation Glow")
        ax.axis("off")

        plt.tight_layout()
        plt.show()

        # Add scattered light back to the input signal
        image_array = np.clip(
            image_array + (glow_3ch * halation_strength),
            0,
            10.0,
        )

    base_fog = preset["base_fog"]

    light_map = image_array * (1 - base_fog) + base_fog

    return light_map
