"""1D k-means for palettization (passed to coremltools lut_function).

The uv.lock environment has neither scikit-learn nor kmeans1d, so coremltools mode="kmeans" does not work.
Since weights are scalars, we solve the same objective (minimizing weighted squared error) using 1D Lloyd's
algorithm over unique FP16 values (at most 65536) weighted by frequency. Quantile initialization makes it deterministic.
"""
import numpy as np


def kmeans_1d_lut(weight, nbits, iterations=40):
    """weight (any shape) -> (lut: (2**nbits,) ascending, indices: flat uint8). lut has weight's dtype."""
    flat = np.asarray(weight).reshape(-1)
    values, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    palette = 1 << nbits
    k = min(len(values), palette)
    values64, counts64 = values.astype(np.float64), counts.astype(np.float64)
    cdf = (np.cumsum(counts64) - counts64 / 2) / counts64.sum()
    centroids = np.interp((np.arange(k) + .5) / k, cdf, values64)
    for _ in range(iterations):
        edges = (centroids[1:] + centroids[:-1]) / 2
        assign = np.searchsorted(edges, values64)
        mass = np.bincount(assign, weights=counts64, minlength=k)
        total = np.bincount(assign, weights=counts64 * values64, minlength=k)
        updated = np.where(mass > 0, total / np.maximum(mass, 1e-12), centroids)
        if np.array_equal(updated.astype(flat.dtype), centroids.astype(flat.dtype)) or np.allclose(
            updated, centroids, rtol=0, atol=1e-7
        ):
            centroids = updated
            break
        centroids = updated
    edges = (centroids[1:] + centroids[:-1]) / 2
    cluster_of_value = np.searchsorted(edges, values64)
    lut = np.zeros(palette, dtype=np.float64)
    lut[:k] = centroids
    return lut.astype(flat.dtype), cluster_of_value[inverse].astype(np.uint8)


def make_lut_function(nbits):
    return lambda weight: kmeans_1d_lut(weight, nbits)
