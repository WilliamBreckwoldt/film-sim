# NOTE: If you add presets, only use characters that can be in filenames (avoid
# things like " / \ : * ? " < > | " ) or the simulation may fail at the end
# while trying to save the output image!

PRESETS = {
    "ugly": {
        "width": 36,
        "height": 24,
        "total_grains": 3e7,
        "dye_radius_microns": 15,
        "grain_size_std": 3,
        "grain_size_mean": 6,
        "base_fog": 0.05,
        "film_thickness": 0.8,
    },
    "low": {
        "width": 36,
        "height": 24,
        "total_grains": 3e8,
        "dye_radius_microns": 15,
        "grain_size_std": 3,
        "grain_size_mean": 6,
        "base_fog": 0.025,
        "film_thickness": 0.8,
    },
    "medium": {
        "width": 36,
        "height": 24,
        "total_grains": 1e9,
        "dye_radius_microns": 12,
        "grain_size_std": 2,
        "grain_size_mean": 6,
        "base_fog": 0.015,
        "film_thickness": 0.8,
    },
    "high": {
        "width": 36,
        "height": 24,
        "total_grains": 3e9,
        "dye_radius_microns": 6,
        "grain_size_std": 1.2,
        "grain_size_mean": 6,
        "base_fog": 0.005,
        "film_thickness": 0.8,
    },
    "low-m43": {
        "width": 25.4 * (4 / 3),
        "height": 25.4,  # It's easiest to just adjust height than do all the rest
        "total_grains": 3e8,
        "dye_radius_microns": 15,
        "grain_size_std": 3,
        "grain_size_mean": 6,
        "base_fog": 0.025,
        "film_thickness": 0.8,
    },
}
