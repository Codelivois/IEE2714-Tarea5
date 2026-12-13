import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve


def build_double_cone_kernel(half_size: int = 32, thickness: float = 1.2) -> np.ndarray:
    """Construye el kernel 3D del doble cono: (x-x0)^2 + (y-y0)^2 = 0.5*(z-z0)^2."""
    coords = np.arange(-half_size, half_size + 1, dtype=np.float32)
    kx, ky, kz = np.meshgrid(coords, coords, coords, indexing="ij")
    r_xy = np.sqrt(kx**2 + ky**2)
    r_cone = np.abs(kz) / np.sqrt(2.0)

    cone_shell = (np.abs(r_xy - r_cone) <= thickness) & (np.abs(kz) >= 2)
    kernel = cone_shell.astype(np.float32)

    for iz in range(kernel.shape[2]):
        ring_sum = kernel[:, :, iz].sum()
        if ring_sum > 0:
            kernel[:, :, iz] /= ring_sum
    return kernel


def compute_hough_accumulator(edge_map: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Calcula el acumulador de Hough 3D mediante convolución acelerada por FFT."""
    acc = fftconvolve(edge_map, kernel, mode="same")
    return np.maximum(acc, 0.0)


def detect_vertices(
    accumulator: np.ndarray,
    n_vertices: int = 5,
    nms_radius: int = 10,
    min_dist: float = 14.0,
    margin: int = 6,
):
    """Extrae automáticamente los N vértices más probables con NMS 3D."""
    mask_valid = np.zeros_like(accumulator, dtype=bool)
    mask_valid[margin:-margin, margin:-margin, margin:-margin] = True
    acc_masked = np.where(mask_valid, accumulator, 0.0)

    local_max = (acc_masked == maximum_filter(acc_masked, size=2 * nms_radius + 1)) & (acc_masked > 0)
    cand_coords = np.argwhere(local_max)
    cand_scores = acc_masked[local_max]
    order = np.argsort(cand_scores)[::-1]

    selected_idx, selected_scores = [], []
    for idx in order:
        pt = cand_coords[idx]
        if all(np.linalg.norm(pt - prev) >= min_dist for prev in selected_idx):
            selected_idx.append(pt)
            selected_scores.append(float(cand_scores[idx]))
            if len(selected_idx) == n_vertices:
                break

    selected_idx = np.array(selected_idx, dtype=int)
    subvoxel_coords = []
    for (x0, y0, z0) in selected_idx:
        patch = accumulator[x0 - 1 : x0 + 2, y0 - 1 : y0 + 2, z0 - 1 : z0 + 2]
        w = np.maximum(patch - patch.min(), 0.0)
        w_sum = w.sum() + 1e-8
        gx_i, gy_i, gz_i = np.meshgrid(
            [x0 - 1, x0, x0 + 1], [y0 - 1, y0, y0 + 1], [z0 - 1, z0, z0 + 1], indexing="ij"
        )
        subvoxel_coords.append((
            float((w * gx_i).sum() / w_sum),
            float((w * gy_i).sum() / w_sum),
            float((w * gz_i).sum() / w_sum),
        ))
    return selected_idx, subvoxel_coords, selected_scores
