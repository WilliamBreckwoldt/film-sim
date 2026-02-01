import numpy as np
from scipy.stats import lognorm


def create_grain_distrubutions(
    preset,
    num_buckets,
):
    mean = preset["grain_size_mean"]
    std = preset["grain_size_std"]

    # sigma^2 = ln(1 + (variance / mean^2))
    variance = std**2
    sigma_sq = np.log(1 + (variance / (mean**2)))
    sigma = np.sqrt(sigma_sq)

    # mu = ln(mean) - (sigma^2 / 2)
    mu = np.log(mean) - (sigma_sq / 2)

    dist = lognorm(s=sigma, scale=np.exp(mu))

    # Create sample distribution to pull from later
    num_sample_points = 256
    sample_distributions = []
    scale_factors = []
    quantiles = np.linspace(0, 1, num_buckets + 1)
    for bucket in range(num_buckets):
        # Calculate sample distribution for each bucket
        lower_p, upper_p = quantiles[bucket], quantiles[bucket + 1]
        p_points = np.linspace(lower_p, upper_p, num_sample_points + 2)
        sample_points = dist.ppf(p_points).astype(np.float32)

        sample_points = sample_points[
            1:-1
        ]  # This leaves us with 256, and excludes the 0 from the first bucket and the Inf from the last bucket.

        sample_distributions.append(sample_points)

        # Calculate scale factor for each bucket
        scale_factor = dist.ppf(
            (quantiles[bucket] + quantiles[bucket + 1]) / 2
        ) / dist.ppf(0.5)
        scale_factors.append(scale_factor)

    return sample_distributions, scale_factors
