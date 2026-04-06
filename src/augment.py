"""
Data augmentation for keypoint sequences.

Three augmentation strategies designed for gait analysis:
1. Jittering   - add Gaussian noise to keypoint coordinates
2. Time Warp   - non-linear temporal distortion
3. Scaling     - random uniform scaling of coordinates

Usage:
    from src.augment import augment_keypoint_sequence
    augmented = augment_keypoint_sequence(original_sequence)
"""

import numpy as np
from scipy.interpolate import CubicSpline

from src.config import JITTER_STD, TIME_WARP_SIGMA, SCALE_RANGE


def jitter(sequence: np.ndarray, std: float = JITTER_STD) -> np.ndarray:
    """Add Gaussian noise to keypoint coordinates.

    Args:
        sequence: (T, D) keypoint sequence
        std:      standard deviation of noise

    Returns:
        Jittered sequence of same shape
    """
    noise = np.random.normal(0, std, size=sequence.shape).astype(np.float32)
    return sequence + noise


def time_warp(sequence: np.ndarray, sigma: float = TIME_WARP_SIGMA) -> np.ndarray:
    """Apply smooth non-linear temporal warping.

    Generates a smooth warping path using cubic spline interpolation
    with random knot displacements, then resamples the sequence.

    Args:
        sequence: (T, D) keypoint sequence
        sigma:    strength of temporal distortion

    Returns:
        Time-warped sequence of same shape
    """
    T, D = sequence.shape
    if T < 4:
        return sequence.copy()

    # Create a smooth warping function using cubic spline
    num_knots = 4
    knot_positions = np.linspace(0, T - 1, num_knots)
    knot_displacements = np.random.normal(0, sigma, size=num_knots)
    # Keep endpoints fixed
    knot_displacements[0] = 0
    knot_displacements[-1] = 0

    warped_positions = knot_positions + knot_displacements
    # Build a mapping from uniform time → warped time
    cs = CubicSpline(knot_positions, warped_positions)

    # Generate warped time indices
    original_indices = np.arange(T)
    warped_indices = cs(original_indices)

    # Clip to valid range
    warped_indices = np.clip(warped_indices, 0, T - 1)

    # Resample sequence at warped time points
    result = np.zeros_like(sequence)
    for d in range(D):
        result[:, d] = np.interp(warped_indices, original_indices, sequence[:, d])

    return result.astype(np.float32)


def random_scale(sequence: np.ndarray, scale_range: tuple = SCALE_RANGE) -> np.ndarray:
    """Apply random uniform scaling to coordinates.

    Args:
        sequence:    (T, D) keypoint sequence
        scale_range: (min_scale, max_scale) tuple

    Returns:
        Scaled sequence of same shape
    """
    scale = np.random.uniform(scale_range[0], scale_range[1])
    return (sequence * scale).astype(np.float32)


def augment_keypoint_sequence(sequence: np.ndarray) -> np.ndarray:
    """Apply a random combination of augmentations to a keypoint sequence.

    Randomly selects and applies 1-3 augmentation techniques to create
    a new training sample from the original.

    Args:
        sequence: (T, D) flattened keypoint sequence

    Returns:
        Augmented sequence of same shape
    """
    aug = sequence.copy()

    # Randomly choose which augmentations to apply
    if np.random.random() < 0.8:
        aug = jitter(aug)
    if np.random.random() < 0.5:
        aug = time_warp(aug)
    if np.random.random() < 0.5:
        aug = random_scale(aug)

    return aug
