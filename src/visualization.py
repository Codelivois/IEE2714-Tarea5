from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def save_all_figures(
    vol: np.ndarray,
    highpass: np.ndarray,
    edge_map: np.ndarray,
    accumulator: np.ndarray,
    vertices_0: np.ndarray,
    out_dir: Path,
) -> None:
    """Genera las tres figuras diagnósticas del informe."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = vol.shape

    # Figura 1: Preprocesamiento
    y_ref = int(vertices_0[0, 1])
    fig1, ax1 = plt.subplots(1, 3, figsize=(13, 4.2))
    ax1[0].imshow(vol[:, y_ref, :].T, cmap="gray", origin="lower", vmin=-1.5, vmax=1.5)
    ax1[0].set_title(f"(a) Volumen original (corte XZ, y={y_ref})")
    ax1[1].imshow(highpass[:, y_ref, :].T, cmap="gray", origin="lower", vmin=-1.5, vmax=1.5)
    ax1[1].set_title("(b) Filtrado pasa-altos 3D")
    ax1[2].imshow(edge_map[:, y_ref, :].T, cmap="inferno", origin="lower")
    ax1[2].set_title("(c) Mapa de bordes normalizado (MAD)")
    for a in ax1:
        a.set_xlabel("x (vóxeles)")
        a.set_ylabel("z (vóxeles)")
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_preprocesamiento.png", dpi=300)
    plt.close(fig1)

    # Figura 2: MIP del acumulador 3D
    fig2, ax2 = plt.subplots(1, 3, figsize=(13, 4.2))
    ax2[0].imshow(accumulator.max(axis=2).T, cmap="hot", origin="lower")
    ax2[0].scatter(vertices_0[:, 0], vertices_0[:, 1], facecolors="none", edgecolors="cyan", s=120, lw=1.5)
    ax2[0].set_title("(a) MIP Acumulador — Plano XY")
    ax2[0].set_xlabel("x"); ax2[0].set_ylabel("y")

    ax2[1].imshow(accumulator.max(axis=1).T, cmap="hot", origin="lower")
    ax2[1].scatter(vertices_0[:, 0], vertices_0[:, 2], facecolors="none", edgecolors="cyan", s=120, lw=1.5)
    ax2[1].set_title("(b) MIP Acumulador — Plano XZ")
    ax2[1].set_xlabel("x"); ax2[1].set_ylabel("z")

    ax2[2].imshow(accumulator.max(axis=0).T, cmap="hot", origin="lower")
    ax2[2].scatter(vertices_0[:, 1], vertices_0[:, 2], facecolors="none", edgecolors="cyan", s=120, lw=1.5)
    ax2[2].set_title("(c) MIP Acumulador — Plano YZ")
    ax2[2].set_xlabel("y"); ax2[2].set_ylabel("z")
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_acumulador_hough.png", dpi=300)
    plt.close(fig2)

    # Figura 3: Validación geométrica de los 5 vértices
    fig3, ax3 = plt.subplots(5, 2, figsize=(9.5, 16))
    z_line = np.arange(nz)
    for i, (x0, y0, z0) in enumerate(vertices_0):
        dz = np.abs(z_line - z0) / np.sqrt(2.0)
        ax3[i, 0].imshow(vol[:, y0, :].T, cmap="gray", origin="lower", vmin=-1.2, vmax=1.2)
        ax3[i, 0].plot(x0 + dz, z_line, "r--", lw=1.1)
        ax3[i, 0].plot(x0 - dz, z_line, "r--", lw=1.1)
        ax3[i, 0].scatter([x0], [z0], c="cyan", s=45, marker="x", lw=1.5)
        ax3[i, 0].set_xlim(0, nx - 1); ax3[i, 0].set_ylim(0, nz - 1)
        ax3[i, 0].set_title(f"Vértice {i+1}: ({x0}, {y0}, {z0}) — Corte XZ (y={y0})")

        ax3[i, 1].imshow(vol[x0, :, :].T, cmap="gray", origin="lower", vmin=-1.2, vmax=1.2)
        ax3[i, 1].plot(y0 + dz, z_line, "r--", lw=1.1)
        ax3[i, 1].plot(y0 - dz, z_line, "r--", lw=1.1)
        ax3[i, 1].scatter([y0], [z0], c="cyan", s=45, marker="x", lw=1.5)
        ax3[i, 1].set_xlim(0, ny - 1); ax3[i, 1].set_ylim(0, nz - 1)
        ax3[i, 1].set_title(f"Vértice {i+1}: ({x0}, {y0}, {z0}) — Corte YZ (x={x0})")

    plt.tight_layout()
    plt.savefig(out_dir / "fig3_deteccion_5_vertices.png", dpi=300)
    plt.close(fig3)
