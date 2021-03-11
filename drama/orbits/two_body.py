"""Functions that solve the classical two body problem.
"""
from collections import namedtuple

import numpy as np
from scipy.spatial.transform import Rotation as R

from drama.constants import gm_earth

StateVector = namedtuple("StateVector", ["r_eci", "v_eci"])


def orbital_elements_to_rv(
    a: float, e: float, i: float, raan: float, arg_p: float, true_anomaly: float
) -> tuple[float]:
    sin_ta = np.sin(true_anomaly)
    cos_ta = np.cos(true_anomaly)
    # semi-latus rectum
    p = a * (1 - e ** 2)
    # radial distance from centre of orbiting body from central body
    r = p / (1 + e * cos_ta)
    # the position vector is compute in the perifocal plane where the basis vectors are P, Q and N:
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
