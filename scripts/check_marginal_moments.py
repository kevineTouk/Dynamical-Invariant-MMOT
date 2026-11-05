"""Inspect mass and second moments of saved marginal paths."""

from pathlib import Path

import numpy as np


def marginal_mass_and_second_moment(
    marginals,
    coordinates,
):
    """
    Compute mass and second moment for each marginal and time.

    Parameters
    ----------
    marginals : ndarray
        Shape (3, Nt + 1, N, N).

    coordinates : ndarray
        Cell-center coordinates of shape (N,).

    Returns
    -------
    masses : ndarray
        Shape (3, Nt + 1).

    second_moments : ndarray
        Shape (3, Nt + 1).
    """

    marginals = np.asarray(
        marginals,
        dtype=float,
    )

    coordinates = np.asarray(
        coordinates,
        dtype=float,
    )

    if (
        coordinates.ndim != 1
        or coordinates.size < 2
        or not np.all(np.isfinite(coordinates))
    ):
        raise ValueError(
            "coordinates must contain at least two finite values."
        )

    if (
        marginals.ndim != 4
        or marginals.shape[0] != 3
        or marginals.shape[2:] != (
            coordinates.size,
            coordinates.size,
        )
        or not np.all(np.isfinite(marginals))
    ):
        raise ValueError(
            "marginals must be finite with shape "
            "(3, Nt + 1, N, N)."
        )

    spacings = np.diff(coordinates)

    if (
        np.any(spacings <= 0.0)
        or not np.allclose(
            spacings,
            spacings[0],
            rtol=1e-12,
            atol=1e-12,
        )
    ):
        raise ValueError(
            "coordinates must be uniformly spaced "
            "and strictly increasing."
        )

    h = float(spacings[0])

    x1, x2 = np.meshgrid(
        coordinates,
        coordinates,
        indexing="ij",
    )

    radius_squared = x1**2 + x2**2

    masses = (
        h**2
        * np.sum(
            marginals,
            axis=(-2, -1),
        )
    )

    second_moments = (
        h**2
        * np.sum(
            marginals
            * radius_squared[None, None, :, :],
            axis=(-2, -1),
        )
    )

    return masses, second_moments


def inspect_saved_paths(path, method):
    """
    Print diagnostics from one saved marginal-path file.
    """

    with np.load(path) as data:
        marginals = np.asarray(
            data["marginals"],
            dtype=float,
        )

        coordinates = np.asarray(
            data["coordinates"],
            dtype=float,
        )

        times = np.asarray(
            data["times"],
            dtype=float,
        )

    if (
        times.ndim != 1
        or times.size != marginals.shape[1]
        or not np.all(np.isfinite(times))
    ):
        raise ValueError(
            "times must contain one finite value "
            "per marginal time node."
        )

    masses, second_moments = (
        marginal_mass_and_second_moment(
            marginals,
            coordinates,
        )
    )

    print()
    print(method.upper())
    print("-" * 75)

    for i in range(3):
        print(f"\nMarginal {i + 1}")
        print("  time       mass          second moment")
        print("  ----------------------------------------")

        for k, time in enumerate(times):
            print(
                f"  {time:6.3f}   "
                f"{masses[i, k]:12.8f}   "
                f"{second_moments[i, k]:14.8f}"
            )

    print(
        "\nMaximum mass defect: "
        f"{np.max(np.abs(masses - 1.0)):.6e}"
    )


def main():
    directory = Path(
        "figures/outer_comparison_contour"
    )

    for name in (
        "classical",
        "invariant",
    ):
        path = directory / f"{name}_marginals.npz"

        if not path.is_file():
            raise FileNotFoundError(
                f"Could not find {path}. "
                "Check the directory containing your saved results."
            )

        inspect_saved_paths(
            path,
            name,
        )


if __name__ == "__main__":
    main()