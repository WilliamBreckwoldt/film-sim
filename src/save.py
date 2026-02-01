import os
from datetime import datetime

import numpy as np
from PIL import Image


# region save
def ouput(
    image_array,  # float32 array
    image_name,
    preset_name,
    output_folder="outputs",
):
    """
    Saves a float32 (0-1) numpy array as a PNG.
    """
    # 1. Ensure output directory exists
    os.makedirs(output_folder, exist_ok=True)

    # 2. Generate Timestamp
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    # new name
    image_name, _ = os.path.splitext(image_name)
    filename = f"film-sim_{image_name}_{preset_name}_{timestamp}.png"
    filepath = os.path.join(output_folder, filename)

    # 3. Convert Math (0.0-1.0) to Image (0-255)
    # Clip ensures we don't crash if values are slightly > 1.0 or < 0.0
    image_array *= 255
    image_uint8 = image_array.astype(np.uint8)

    # 4. Save
    img = Image.fromarray(image_uint8)
    img.save(filepath, compress_level=2)
    print(f"Saved: {filepath}")
