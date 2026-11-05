import numpy as np


# ================================================================
# BASIC NORMALIZATION
# ================================================================

def normalize_density(
    mu,
    h,
):
    """
    Normalize a 2D finite-volume density so that

        h^2 * sum(mu) = 1.
    """

    mu = np.asarray(
        mu,
        dtype=float,
    ).copy()

    mass = (
        h**2
        * np.sum(mu)
    )

    if mass <= 0.0:
        raise ValueError(
            "Density has nonpositive mass."
        )

    return (
        mu
        / mass
    )


# ================================================================
# TWO-MOONS / DOUBLE-CRESCENT CENTERLINES
# ================================================================

def build_two_moons_curve(
    n_curve=1200,
    scale=0.60,
):
    """
    Deterministic two-moons / double-crescent geometry.

    This is based on the same standard two-moons construction:

        moon 1:
            x = cos(t)
            y = sin(t)

        moon 2:
            x = 1 - cos(t)
            y = -sin(t) - 1/2

    for t in [0, pi].

    The combined geometry is centered and then rescaled.

    Parameters
    ----------
    n_curve : int
        Number of points used on each crescent centerline.

    scale : float
        Final spatial scale of the centered two-moons geometry.

    Returns
    -------
    moon1 : ndarray, shape (n_curve, 2)

    moon2 : ndarray, shape (n_curve, 2)
    """

    t = np.linspace(
        0.0,
        np.pi,
        n_curve,
    )

    # ------------------------------------------------------------
    # First crescent
    # ------------------------------------------------------------

    x1 = np.cos(
        t
    )

    y1 = np.sin(
        t
    )

    # ------------------------------------------------------------
    # Second crescent
    # ------------------------------------------------------------

    x2 = (
        1.0
        -
        np.cos(t)
    )

    y2 = (
        -np.sin(t)
        -
        0.5
    )

    moon1 = np.stack(
        [
            x1,
            y1,
        ],
        axis=1,
    )

    moon2 = np.stack(
        [
            x2,
            y2,
        ],
        axis=1,
    )

    # ------------------------------------------------------------
    # Center both crescents together
    # ------------------------------------------------------------

    all_points = np.concatenate(
        [
            moon1,
            moon2,
        ],
        axis=0,
    )

    center = np.mean(
        all_points,
        axis=0,
        keepdims=True,
    )

    all_points = (
        all_points
        -
        center
    )

    # ------------------------------------------------------------
    # Scale inside the computational domain
    # ------------------------------------------------------------

    max_abs = np.max(
        np.abs(
            all_points
        )
    )

    if max_abs <= 0.0:
        raise ValueError(
            "Degenerate two-moons geometry."
        )

    all_points /= (
        max_abs
    )

    all_points *= (
        scale
    )

    moon1 = all_points[
        :n_curve
    ]

    moon2 = all_points[
        n_curve:
    ]

    return (
        moon1,
        moon2,
    )


# ================================================================
# SMOOTH DOUBLE-CRESCENT DENSITY
# ================================================================

def smooth_two_moons_density(
    X,
    Y,
    sigma=0.10,
    scale=0.60,
    n_curve=1200,
):
    """
    Construct a smooth deterministic density concentrated around
    the two crescent centerlines.

    This avoids random sampling and histogram artifacts.

    Parameters
    ----------
    X, Y : ndarray
        2D meshgrid arrays.

    sigma : float
        Thickness of the crescent tubes.

    scale : float
        Spatial scale of the double crescent.

    n_curve : int
        Number of centerline points on each crescent.

    Returns
    -------
    rho : ndarray
        Unnormalized smooth double-crescent density.
    """

    (
        moon1,
        moon2,
    ) = build_two_moons_curve(
        n_curve=n_curve,
        scale=scale,
    )

    rho = np.zeros_like(
        X,
        dtype=float,
    )

    inv_two_sigma_sq = (
        1.0
        /
        (
            2.0
            * sigma**2
        )
    )

    # ------------------------------------------------------------
    # First crescent
    # ------------------------------------------------------------

    for px, py in moon1:

        distance_squared = (
            (X - px)**2
            +
            (Y - py)**2
        )

        rho += np.exp(
            -distance_squared
            * inv_two_sigma_sq
        )

    # ------------------------------------------------------------
    # Second crescent
    # ------------------------------------------------------------

    for px, py in moon2:

        distance_squared = (
            (X - px)**2
            +
            (Y - py)**2
        )

        rho += np.exp(
            -distance_squared
            * inv_two_sigma_sq
        )

    return rho


# ================================================================
# PURE ROTATION
# ================================================================

def rotated_two_moons_density(
    X,
    Y,
    angle_degrees,
    sigma=0.10,
    scale=0.60,
    n_curve=1200,
):
    """
    Density of the pushforward

        (R_angle)_# mu

    where mu is the reference smooth two-moons density.

    Since rotations have determinant 1,

        rho_rot(x)
        =
        rho_ref(R_{-angle} x).
    """

    angle = np.deg2rad(
        angle_degrees
    )

    c = np.cos(
        angle
    )

    s = np.sin(
        angle
    )

    # ------------------------------------------------------------
    # Inverse rotation:
    #
    #     R_{-angle} x
    # ------------------------------------------------------------

    X_back = (
        c * X
        +
        s * Y
    )

    Y_back = (
        -s * X
        +
        c * Y
    )

    rho = smooth_two_moons_density(
        X_back,
        Y_back,
        sigma=sigma,
        scale=scale,
        n_curve=n_curve,
    )

    return rho


# ================================================================
# ROTATION + ANISOTROPIC STRETCH
# ================================================================

def rotated_stretched_two_moons_density(
    X,
    Y,
    angle_degrees,
    stretch_x,
    stretch_y,
    sigma=0.10,
    scale=0.60,
    n_curve=1200,
):
    """
    Density of the pushforward

        (R_angle A)_# mu

    where

        A = diag(stretch_x, stretch_y)

    and mu is the reference smooth two-moons density.

    Thus

        rho_new(x)
        =
        rho_ref(
            A^{-1} R_{-angle} x
        )
        /
        |det A|.

    Parameters
    ----------
    stretch_x, stretch_y : float
        Positive anisotropic stretch factors.
    """

    if (
        stretch_x <= 0.0
        or
        stretch_y <= 0.0
    ):
        raise ValueError(
            "Stretch factors must be positive."
        )

    angle = np.deg2rad(
        angle_degrees
    )

    c = np.cos(
        angle
    )

    s = np.sin(
        angle
    )

    # ------------------------------------------------------------
    # Inverse rotation
    # ------------------------------------------------------------

    X_rot_back = (
        c * X
        +
        s * Y
    )

    Y_rot_back = (
        -s * X
        +
        c * Y
    )

    # ------------------------------------------------------------
    # Inverse anisotropic stretch
    # ------------------------------------------------------------

    X_back = (
        X_rot_back
        /
        stretch_x
    )

    Y_back = (
        Y_rot_back
        /
        stretch_y
    )

    # ------------------------------------------------------------
    # Evaluate the same reference density
    # ------------------------------------------------------------

    rho = smooth_two_moons_density(
        X_back,
        Y_back,
        sigma=sigma,
        scale=scale,
        n_curve=n_curve,
    )

    # ------------------------------------------------------------
    # Jacobian correction for pushforward
    # ------------------------------------------------------------

    determinant = (
        stretch_x
        *
        stretch_y
    )

    rho /= (
        determinant
    )

    return rho


# ================================================================
# SHARED THREE-MARGINAL BENCHMARK
# ================================================================

def make_three_marginals(
    coordinates,
    h,
    rotation_mu2=30.0,
    rotation_mu3=-35.0,
    stretch_x_mu3=1.30,
    stretch_y_mu3=0.78,
    moon_sigma=0.10,
    moon_scale=0.60,
    n_curve=1200,
):
    """
    Construct the three terminal marginals used in both the
    classical and invariant MMOT experiments.

    The benchmark is

        mu_1 = mu,

        mu_2 = (R_{rotation_mu2})_# mu,

        mu_3 =
            (R_{rotation_mu3}
             diag(stretch_x_mu3, stretch_y_mu3))_# mu,

    where mu is one smooth deterministic double-crescent density.

    Parameters
    ----------
    coordinates : ndarray, shape (grid_size,)
        Cell-center coordinates.

    h : float
        Spatial finite-volume mesh size.

    rotation_mu2 : float
        Rotation angle of mu_2, in degrees.

    rotation_mu3 : float
        Rotation angle of mu_3, in degrees.

    stretch_x_mu3 : float
        Horizontal stretch factor of mu_3.

    stretch_y_mu3 : float
        Vertical stretch factor of mu_3.

    moon_sigma : float
        Thickness of the smooth crescent density.

    moon_scale : float
        Spatial scale of the reference double crescent.

    n_curve : int
        Number of centerline points per crescent.

    Returns
    -------
    target_marginals : list
        [mu1, mu2, mu3]

    metadata : dict
        Parameters describing the benchmark.
    """

    coordinates = np.asarray(
        coordinates,
        dtype=float,
    )

    if coordinates.ndim != 1:
        raise ValueError(
            "coordinates must be one-dimensional."
        )

    if len(coordinates) < 2:
        raise ValueError(
            "At least two spatial coordinates are required."
        )

    X, Y = np.meshgrid(
        coordinates,
        coordinates,
        indexing="ij",
    )

    # ============================================================
    # MU_1
    #
    # Reference double crescent
    # ============================================================

    mu1_raw = smooth_two_moons_density(
        X,
        Y,
        sigma=moon_sigma,
        scale=moon_scale,
        n_curve=n_curve,
    )

    mu1 = normalize_density(
        mu1_raw,
        h,
    )

    # ============================================================
    # MU_2
    #
    # Pure rotation of exactly the same reference density
    # ============================================================

    mu2_raw = rotated_two_moons_density(
        X,
        Y,
        angle_degrees=rotation_mu2,
        sigma=moon_sigma,
        scale=moon_scale,
        n_curve=n_curve,
    )

    mu2 = normalize_density(
        mu2_raw,
        h,
    )

    # ============================================================
    # MU_3
    #
    # Rotation + genuine anisotropic deformation of exactly
    # the same reference density
    # ============================================================

    mu3_raw = rotated_stretched_two_moons_density(
        X,
        Y,
        angle_degrees=rotation_mu3,
        stretch_x=stretch_x_mu3,
        stretch_y=stretch_y_mu3,
        sigma=moon_sigma,
        scale=moon_scale,
        n_curve=n_curve,
    )

    mu3 = normalize_density(
        mu3_raw,
        h,
    )

    # ============================================================
    # OUTPUT
    # ============================================================

    target_marginals = [
        mu1,
        mu2,
        mu3,
    ]

    metadata = {
        "reference_shape": (
            "smooth double crescent / two moons"
        ),
        "moon_sigma": float(
            moon_sigma
        ),
        "moon_scale": float(
            moon_scale
        ),
        "n_curve": int(
            n_curve
        ),
        "mu1_rotation_degrees": 0.0,
        "mu2_rotation_degrees": float(
            rotation_mu2
        ),
        "mu3_rotation_degrees": float(
            rotation_mu3
        ),
        "mu3_stretch_x": float(
            stretch_x_mu3
        ),
        "mu3_stretch_y": float(
            stretch_y_mu3
        ),
    }

    return (
        target_marginals,
        metadata,
    )