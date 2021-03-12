"""Functions that solve the classical two body problem.
"""
from collections import namedtuple

import numpy as np
from scipy.spatial.transform import Rotation as R

from drama.constants import gm_earth

StateVector = namedtuple("StateVector", ["r_eci", "v_eci"])


def orbital_elements_to_rv(
    a: float, e: float, i: float, raan: float, arg_p: float, true_anomaly: float
) -> tuple[np.ndarray]:
    """Convert the classical Keplerian elements (semi-major axis a, eccentricity
    e, inclination i, RAAN Ω, argument of periapsis ω, and true anomaly ν) to
    state vector of position and velocity in an inertial coordinate frame (ECI).

    Parameters
    ----------
    a : float
        Semi-major axis [m].
    e : float
        Eccentricity.
    i : float
        Inclination [rad].
    raan : float
        Right ascension of ascending node [rad].
    arg_p : float
        Argument of perigee [rad].
    true_anomaly : float
        True anomaly [rad].

    Returns
    -------
    tuple[np.ndarray]
        A named tuple, StateVector, with elements r_eci and v_eci. Each element
        is an ndarray in cartesian coordinates.

    Notes
    -----
    The algorithm is based on Algorithm 10 of Vallado_[1] and Algorithm 4.5 of
    Curtis_[2]

    References
    ----------
    .. [1] Vallado DA, McClain WD. Fundamentals of Astrodynamics and
    Applications. 4th ed. Hawthorne, CA: Microcosm Press; 2013.
    ..[2] Curtis, H. D. (2013). Orbital mechanics for engineering
    students. Butterworth-Heinemann.
    """
    sin_ta = np.sin(true_anomaly)
    cos_ta = np.cos(true_anomaly)
    # semi-latus rectum
    p = a * (1 - e ** 2)
    # radial distance from centre of orbiting body from central body
    r = p / (1 + e * cos_ta)
    # the position vector is compute in the perifocal plane where the basis
    # vectors are P, Q and N:
    # * P is in the direction of periapsis
    # * Q lies at 90° true anomaly
    # * N is normal to the orbital plane.
    r_pqn = np.array([r * cos_ta, r * sin_ta, 0])
    # velocity in the perifocal frame
    v_pqn = np.sqrt(gm_earth / p) * np.array([-sin_ta, e + cos_ta, 0])
    r_3 = R.from_euler("zxz", [arg_p, i, raan], degrees=False)
    r_eci = r_3.as_matrix() @ r_pqn
    v_eci = r_3.as_matrix() @ v_pqn
    return StateVector(r_eci, v_eci)
