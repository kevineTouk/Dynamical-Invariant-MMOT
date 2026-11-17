"""Preview continuous and cell-averaged rotated densities on the unit disk.

Run from the project directory: python -m scripts.plot_gaussian_marginals
Change ANGLES_DEGREES to explore other orientations.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss

# Settings shared by the preview and, later, the solver.
ANGLES_DEGREES = (0.0, 45.0, -60.0)
N = 10
SIGMA_X = 0.48
SIGMA_Y = 0.20
QUADRATURE_ORDER = 8
OUTPUT_FILE = Path("figures/gaussian_marginals_preview.png")


def gaussian_disk_unnormalized(x, y, angle_degrees):
    """Rotated smooth Gaussian-shaped density, supported in the unit disk."""
    theta = np.deg2rad(angle_degrees)
    c, s = np.cos(theta), np.sin(theta)
    # R_{-theta}(x, y): positive theta rotates the shape counterclockwise.
    u = c * x + s * y
    v = -s * x + c * y
    radius_squared = x * x + y * y
    inside = radius_squared < 1.0
    remaining = np.where(inside, 1.0 - radius_squared, 1.0)
    bump = np.where(inside, np.exp(-1.0 / remaining), 0.0)
    return np.exp(-0.5 * ((u / SIGMA_X) ** 2 + (v / SIGMA_Y) ** 2)) * bump


def make_marginals(angles=ANGLES_DEGREES, n=N, quadrature_order=QUADRATURE_ORDER):
    """Return centers, spacing, and normalized cell-average densities.

    Density array has shape (number_of_angles, n, n), with axes (x, y).
    """
    if n < 1 or quadrature_order < 1:
        raise ValueError("n and quadrature_order must be positive.")
    h = 2.0 / n
    centers = -1.0 + (np.arange(n) + 0.5) * h
    nodes, weights = leggauss(quadrature_order)
    x = centers[:, None, None, None] + (h / 2.0) * nodes[None, None, :, None]
    y = centers[None, :, None, None] + (h / 2.0) * nodes[None, None, None, :]
    quadrature_weights = weights[None, None, :, None] * weights[None, None, None, :]
    marginals, normalizers = [], []
    for angle in angles:
        values = gaussian_disk_unnormalized(x, y, angle)
        averages = np.sum(values * quadrature_weights, axis=(2, 3)) / 4.0
        normalizer = h * h * np.sum(averages)
        marginals.append(averages / normalizer)
        normalizers.append(normalizer)
    return centers, h, np.array(marginals), np.array(normalizers)


def main():
    centers, h, marginals, normalizers = make_marginals()
    fine = np.linspace(-1.0, 1.0, 501)
    x, y = np.meshgrid(fine, fine, indexing="ij")
    continuous = [
        gaussian_disk_unnormalized(x, y, angle) / z
        for angle, z in zip(ANGLES_DEGREES, normalizers)
    ]
    vmax = max(float(np.max(density)) for density in continuous)
    vmax = max(vmax, float(np.max(marginals)))
    fig, axes = plt.subplots(2, len(ANGLES_DEGREES),
                             figsize=(4.3 * len(ANGLES_DEGREES), 8),
                             squeeze=False, layout="constrained")
    for i, angle in enumerate(ANGLES_DEGREES):
        for row, density in enumerate((continuous[i], marginals[i])):
            image = axes[row, i].imshow(
                density.T, origin="lower", extent=(-1, 1, -1, 1),
                interpolation="nearest", cmap="viridis", vmin=0, vmax=vmax,
            )
            axes[row, i].add_patch(plt.Circle((0, 0), 1, fill=False,
                                               edgecolor="white", linewidth=0.8))
            axes[row, i].set(xlabel="x", xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
        axes[0, i].set_title(rf"$\mu_{{{i + 1}}}$: {angle:g}°")
        mean_x = h * h * np.sum(marginals[i] * centers[:, None])
        mean_y = h * h * np.sum(marginals[i] * centers[None, :])
        mass = h * h * np.sum(marginals[i])
        print(f"Marginal {i + 1}: angle={angle:g}°, mass={mass:.12f}, "
              f"discrete mean=({mean_x:.2e}, {mean_y:.2e})")
    axes[0, 0].set_ylabel("Continuous density\ny")
    axes[1, 0].set_ylabel(f"Cell averages: {N} × {N}\ny")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Density", shrink=0.8)
    fig.suptitle("Centered anisotropic Gaussian-shaped marginals")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=220)
    print(f"Saved figure: {OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()
