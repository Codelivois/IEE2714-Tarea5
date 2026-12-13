import json
import time
from pathlib import Path
import numpy as np
import scipy.io as sio

from src.preprocessing import preprocess_volume
from src.hough3d import build_double_cone_kernel, compute_hough_accumulator, detect_vertices
from src.visualization import save_all_figures


def find_mat_file() -> Path:
    for candidate_dir in [Path("data"), Path(".")]:
        mats = sorted(candidate_dir.glob("*.mat"))
        if mats:
            return mats[0]
    raise FileNotFoundError("No se encontró ningún archivo .mat en 'data/' ni en la raíz.")


def main() -> None:
    t0 = time.perf_counter()
    mat_path = find_mat_file()
    mat = sio.loadmat(str(mat_path))
    key = "example" if "example" in mat else [k for k in mat if not k.startswith("__")][0]
    vol = np.asarray(mat[key], dtype=np.float32)

    highpass, edge_map = preprocess_volume(vol)
    kernel = build_double_cone_kernel(half_size=32, thickness=1.2)
    accumulator = compute_hough_accumulator(edge_map, kernel)
    vertices_0, subvoxel_0, scores = detect_vertices(accumulator, n_vertices=5, nms_radius=10, min_dist=14.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out_dir = Path("results")
    save_all_figures(vol, highpass, edge_map, accumulator, vertices_0, out_dir)

    results_json = []
    print(f"Archivo procesado: {mat_path} | Tiempo: {elapsed_ms:.1f} ms")
    print("Convención de ejes: (x, y, z) = (dim 0, dim 1, dim 2) del arreglo 3D (160x160x160).")
    print("-" * 92)
    print(f"{'Vértice':<8} | {'0-based (x0, y0, z0)':<22} | {'1-based (x0, y0, z0)':<22} | {'Sub-vóxel (0-based)':<24} | {'Score'}")
    print("-" * 92)
    for i, ((x0, y0, z0), (xs, ys, zs), sc) in enumerate(zip(vertices_0, subvoxel_0, scores), 1):
        print(f"#{i:<7} | ({x0:3d}, {y0:3d}, {z0:3d})          | ({x0+1:3d}, {y0+1:3d}, {z0+1:3d})          | ({xs:6.2f}, {ys:6.2f}, {zs:6.2f})   | {sc:.2e}")
        results_json.append({
            "vertice": i,
            "coords_0_based": [int(x0), int(y0), int(z0)],
            "coords_1_based": [int(x0 + 1), int(y0 + 1), int(z0 + 1)],
            "subvoxel_0_based": [round(xs, 3), round(ys, 3), round(zs, 3)],
            "score_acumulador": sc,
        })

    (out_dir / "vertices.json").write_text(json.dumps(results_json, indent=2), encoding="utf-8")
    print("\nResultados y figuras guardados en 'results/'.")


if __name__ == "__main__":
    main()
