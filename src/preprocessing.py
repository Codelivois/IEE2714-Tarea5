import numpy as np
from scipy.ndimage import gaussian_filter, sobel


def preprocess_volume(
    vol: np.ndarray,
    sigma_hp: float = 3.0,
    sigma_smooth: float = 0.8,
    z_thresh: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Aísla las superficies cónicas de streaking y suprime el ruido de fondo."""
    highpass = vol - gaussian_filter(vol, sigma=sigma_hp)
    smoothed = gaussian_filter(highpass, sigma=sigma_smooth)

    gx = sobel(smoothed, axis=0)
    gy = sobel(smoothed, axis=1)
    gz = sobel(smoothed, axis=2)
    grad_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    med = np.median(grad_mag)
    mad = np.median(np.abs(grad_mag - med)) + 1e-8
    z_score = (grad_mag - med) / (1.4826 * mad)
    edge_map = np.clip(z_score - z_thresh, 0.0, None)
    return highpass, edge_map
