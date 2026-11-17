#!/usr/bin/env python3
"""Create paper figures from the saved disk MMOT results."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator

from scripts.plot_gaussian_marginals import (
    gaussian_disk_unnormalized,
    make_marginals,
)


TARGET_SHIFT = (1.5, 1.5)
ZOOM_START = 300

FILES = {
    "input": "input_marginals.png",
    "classical_means": "classical_conditional_means.npz",
    "invariant_means": "invariant_conditional_means.npz",
    "invariant_terminal": "invariant_terminal_joint.npz",
    "classical_inner": "classical_inner_history.csv",
    "invariant_inner": "invariant_inner_history.csv",
    "classical_history": "classical_history.csv",
    "invariant_history": "invariant_history.csv",
    "configuration": "configuration.json",
    "summary": "summary.json",
}


def load_data(data_dir: Path) -> dict:
    missing = [
        filename
        for filename in FILES.values()
        if not (data_dir / filename).exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required run files: "
            + ", ".join(missing)
            + f"\nData folder: {data_dir}"
        )

    data = {
        "input_path": data_dir / FILES["input"],
        "classical_means": np.load(data_dir / FILES["classical_means"]),
        "invariant_means": np.load(data_dir / FILES["invariant_means"]),
        "terminal": np.load(data_dir / FILES["invariant_terminal"]),
        "classical_inner": pd.read_csv(data_dir / FILES["classical_inner"]),
        "invariant_inner": pd.read_csv(data_dir / FILES["invariant_inner"]),
        "classical_history": pd.read_csv(data_dir / FILES["classical_history"]),
        "invariant_history": pd.read_csv(data_dir / FILES["invariant_history"]),
        "configuration": json.loads(
            (data_dir / FILES["configuration"]).read_text()
        ),
        "summary": json.loads((data_dir / FILES["summary"]).read_text()),
    }

    classical_steps = data["classical_inner"]["pdhg_iteration"].to_numpy(
        dtype=int
    )
    invariant_steps = data["invariant_inner"]["pdhg_iteration"].to_numpy(
        dtype=int
    )

    if not np.array_equal(classical_steps, invariant_steps):
        raise ValueError("The two per-step histories do not have matching steps.")
    if len(classical_steps) == 0 or classical_steps[-1] != 1500:
        final_step = classical_steps[-1] if len(classical_steps) else "none"
        raise ValueError(f"Expected 1500 matched steps; found {final_step}.")
    if len(data["classical_history"]) != len(data["invariant_history"]):
        raise ValueError("The two outer histories have different lengths.")
    if not np.array_equal(
        data["classical_means"]["coordinates"],
        data["invariant_means"]["coordinates"],
    ):
        raise ValueError("The conditional means use different grids.")

    return data


def make_angle_plot(data: dict, out_dir: Path) -> None:
    history = data["invariant_history"]
    steps = history["pdhg_iterations"].to_numpy()

    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    ax.plot(
        steps,
        np.degrees(history["theta2_after"]),
        lw=2,
        label=r"$\theta_2$",
    )
    ax.plot(
        steps,
        np.degrees(history["theta3_after"]),
        lw=2,
        label=r"$\theta_3$",
    )
    ax.axhline(30, color="C0", ls="--", alpha=0.75, label="Reference: 30°")
    ax.axhline(-35, color="C1", ls="--", alpha=0.75, label="Reference: −35°")
    ax.set(
        xlabel="Cumulative PDHG iterations",
        ylabel="Angle (degrees)",
        title="Invariant MMOT angle updates",
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(
        out_dir / "02_angle_evolution.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def make_action_plot(data: dict, out_dir: Path) -> None:
    classical = data["classical_inner"]
    invariant = data["invariant_inner"]

    steps = classical["pdhg_iteration"].to_numpy(dtype=int)
    action_classical = classical["auxiliary_action"].to_numpy(dtype=float)
    action_invariant = invariant["auxiliary_action"].to_numpy(dtype=float)
    zoom = steps >= ZOOM_START

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.4, 4.8),
        layout="constrained",
    )

    for ax in axes:
        ax.plot(
            steps,
            action_classical,
            color="#e87522",
            lw=1.8,
            label="Classical MMOT",
        )
        ax.plot(
            steps,
            action_invariant,
            color="#277db5",
            lw=1.8,
            label="Invariant MMOT",
        )
        ax.grid(alpha=0.23)
        ax.set_xlabel("Cumulative PDHG iteration")

    axes[0].set_ylabel("Total auxiliary action")
    axes[0].set_title("Full 1,500-step run")
    axes[0].set_xlim(0, steps[-1])

    axes[1].set_ylabel("Total auxiliary action (zoomed scale)")
    axes[1].set_title(f"Close-up: iterations {ZOOM_START}–{steps[-1]}")
    axes[1].set_xlim(ZOOM_START, steps[-1])

    zoom_min = min(action_classical[zoom].min(), action_invariant[zoom].min())
    zoom_max = max(action_classical[zoom].max(), action_invariant[zoom].max())
    padding = max(0.05 * (zoom_max - zoom_min), 1e-7)
    axes[1].set_ylim(zoom_min - padding, zoom_max + padding)
    axes[1].text(
        0.03,
        0.04,
        "Zoomed vertical axis",
        transform=axes[1].transAxes,
        color="#555",
        fontsize=9,
    )

    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Total auxiliary action: classical and invariant MMOT")
    fig.savefig(
        out_dir / "03_action_full_and_zoom_after_300.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)

    start_index = np.flatnonzero(steps == ZOOM_START)
    if len(start_index):
        i300 = int(start_index[0])
        print(
            f"Action at PDHG {ZOOM_START}: "
            f"classical={action_classical[i300]:.9f}, "
            f"invariant={action_invariant[i300]:.9f}"
        )

    print(
        f"Final action at PDHG {steps[-1]}: "
        f"classical={action_classical[-1]:.9f}, "
        f"invariant={action_invariant[-1]:.9f}"
    )


def make_map_figures(data: dict, out_dir: Path) -> None:
    classical_means = data["classical_means"]
    invariant_means = data["invariant_means"]
    terminal = data["terminal"]
    configuration = data["configuration"]

    coordinates = classical_means["coordinates"]
    input_angles = tuple(configuration["input_angles_degrees"])
    grid_size = int(configuration["grid_size"])
    quadrature_order = int(configuration["quadrature_order"])

    marginal_coordinates, _, _, normalizers = make_marginals(
        angles=input_angles,
        n=grid_size,
        quadrature_order=quadrature_order,
    )
    if not np.allclose(marginal_coordinates, coordinates):
        raise ValueError("The saved conditional means use a different grid.")

    angles = np.array(
        [
            float(terminal["theta2_used"]),
            float(terminal["theta3_used"]),
        ]
    )
    angles_degrees = np.degrees(angles)

    fine = np.linspace(-1.0, 1.0, 501)
    X, Y = np.meshgrid(fine, fine, indexing="ij")

    # Use the same density formula and normalizers as the solver.
    densities = np.asarray(
        [
            gaussian_disk_unnormalized(X, Y, angle) / normalizer
            for angle, normalizer in zip(input_angles, normalizers)
        ]
    )

    grid_points = np.stack(
        np.meshgrid(coordinates, coordinates, indexing="ij"),
        axis=-1,
    ).reshape(-1, 2)

    classical_interpolants = []
    invariant_interpolants = []

    for j in range(2):
        # Both arrays already use physical coordinates.
        means_classical = classical_means["means"][j].reshape(-1, 2)
        means_invariant = invariant_means["means"][j].reshape(-1, 2)

        valid_classical = np.isfinite(means_classical).all(axis=1)
        valid_invariant = np.isfinite(means_invariant).all(axis=1)

        classical_interpolants.append(
            LinearNDInterpolator(
                grid_points[valid_classical],
                means_classical[valid_classical],
                fill_value=np.nan,
            )
        )
        invariant_interpolants.append(
            LinearNDInterpolator(
                grid_points[valid_invariant],
                means_invariant[valid_invariant],
                fill_value=np.nan,
            )
        )

    sample_axis = np.linspace(-0.78, 0.78, 9)
    sample_x, sample_y = np.meshgrid(sample_axis, sample_axis, indexing="ij")
    sample_points = np.c_[sample_x.ravel(), sample_y.ravel()]

    density_at_samples = RegularGridInterpolator(
        (fine, fine),
        densities[0],
        bounds_error=False,
        fill_value=0.0,
    )(sample_points)

    keep = (
        (sample_points**2).sum(axis=1) < 0.94**2
    ) & (
        density_at_samples > 0.07 * density_at_samples.max()
    )
    sample_points = sample_points[keep]

    contour_fractions = np.array([0.12, 0.28, 0.50, 0.72])
    shift = np.asarray(TARGET_SHIFT)

    for j, target_index in enumerate((2, 3)):
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(13.5, 4.8),
            layout="constrained",
        )

        ax = axes[0]
        ax.contour(
            X,
            Y,
            densities[0],
            levels=densities[0].max() * contour_fractions,
            colors="#555555",
            linewidths=1.0,
        )

        target_density = densities[j + 1]
        ax.contour(
            X + shift[0],
            Y + shift[1],
            target_density,
            levels=target_density.max() * contour_fractions,
            colors="#4c806a",
            linewidths=1.0,
            linestyles="--",
        )
        ax.text(-0.92, 2.72, r"$\mu_1$", color="#444444")
        ax.text(
            1.55,
            2.72,
            rf"$\mu_{target_index}+(a,a)$",
            color="#416d5a",
        )
        ax.set(
            xlim=(-1.15, 2.95),
            ylim=(-1.15, 2.95),
            xlabel="x",
            ylabel="y",
            title="Input geometry",
        )
        ax.set_aspect("equal")

        panels = (
            (
                axes[1],
                classical_interpolants[j],
                "Classical",
                "#e87522",
            ),
            (
                axes[2],
                invariant_interpolants[j],
                rf"Invariant ($\theta_{target_index}={angles_degrees[j]:.1f}^\circ$)",
                "#277db5",
            ),
        )

        for ax, interpolant, title, color in panels:
            ax.contour(
                X,
                Y,
                densities[0],
                levels=densities[0].max() * contour_fractions,
                colors="#888888",
                linewidths=0.8,
            )

            means = interpolant(sample_points)
            valid = np.isfinite(means).all(axis=1)
            points = sample_points[valid]
            displacement = means[valid] - points

            ax.quiver(
                points[:, 0],
                points[:, 1],
                displacement[:, 0],
                displacement[:, 1],
                angles="xy",
                scale_units="xy",
                scale=1,
                color=color,
                alpha=0.88,
                width=0.0048,
                headwidth=4.2,
                headlength=5.0,
            )
            ax.set(
                xlim=(-1.05, 1.05),
                ylim=(-1.05, 1.05),
                xlabel="x",
                title=title,
            )
            ax.set_aspect("equal")

        axes[1].set_ylabel("y")
        axes[2].set_ylabel("y")

        fig.suptitle(
            rf"Conditional-mean displacements for "
            rf"$X_1\to X_{target_index}$: $m_j(x)-x$",
            y=1.04,
        )
        fig.text(
            0.5,
            -0.015,
            "Contours show the continuous input marginals; arrows are "
            "interpolated from the 7×7 conditional means. "
            "The target shift is for display only.",
            ha="center",
            fontsize=9,
        )

        fig.savefig(
            out_dir / f"04_conditional_mean_1_to_{target_index}.png",
            dpi=220,
            bbox_inches="tight",
        )
        plt.close(fig)


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    default_data_dir = project_dir / "figures" / "article_disk_illustration"
    default_output_dir = project_dir / "figures" / "paper_figures"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir,
        help="folder containing the saved run outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
        help="folder for the generated paper figures",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(data_dir)
    shutil.copy2(data["input_path"], output_dir / "01_input_marginals.png")
    make_angle_plot(data, output_dir)
    make_action_plot(data, output_dir)
    make_map_figures(data, output_dir)

    print(f"Figures saved in: {output_dir}")


if __name__ == "__main__":
    main()
