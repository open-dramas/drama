import unittest
from datetime import datetime

import numpy as np
from numpy import deg2rad

import drama.orbits.two_body as d_two_body
from drama.constants import r_polar, r_equatorial, gm_earth


class TestKepler(unittest.TestCase):
    def setUp(self):
        self.r_eci_atol = 3e-2
        self.v_eci_atol = 5e-3

    def test_orbital_elements_to_rv(self):
        """Determine the position and velocity vectors from the classical orbital elements.

        The orbital elements are:
        p = 11,067.790 km, e = 0.832_85, i = 87.87°, Ω = 227.89°, ω = 53.38°, ν = 92.335°

        The position and velocity in cartesian coordinates (ECI):
        r = 6525.344     i + 6861.535     j + 6449.125     k km
        v =    4.902_276 i +    5.533_124 j –    1.975_709 k km/s

        Notes
        _____
        The values are taken from Example 2-6 - Finding Position and Velocity Vectors (COE2RV Test Case) of Vallado_[1]
        References
        ----------
        ..[1] Vallado, D. A.; McClain, W. D. Fundamentals of Astrodynamics and Applications, 4th ed.; Space Technology Library; Microcosm Press: Hawthorne, CA, 2013.
        """
        semi_latus = 11067.790e3
        e = 0.83285
        a = semi_latus / (1 - e ** 2)
        i = deg2rad(87.87)
        raan = deg2rad(227.89)
        arg_p = deg2rad(53.38)
        true_anomaly = deg2rad(92.335)

        r_eci, v_eci = d_two_body.orbital_elements_to_rv(
            a, e, i, raan, arg_p, true_anomaly
        )
        r_eci_expected = np.array([6525.344, 6861.535, 6449.125])
        np.testing.assert_allclose(r_eci / 1e3, r_eci_expected, atol=self.r_eci_atol)
        v_eci_expected = np.array([4.902276, 5.533124, -1.975709])
        np.testing.assert_allclose(v_eci / 1e3, v_eci_expected, atol=self.r_eci_atol)

    def test_orbital_elements_to_rv_curtis(self):
        """Determine the position and velocity vectors from the classical orbital elements.

        The orbital elements are:
        h = 80_000 km^2/s, e = 1.4, i = 30°, Ω = 40°, ω = 60°, ν = 30°

        The position and velocity in cartesian coordinates (ECI):
        r = -4040 i    + 4815     j + 3629     k km
        v = -  10.39 i -    4.772 j –    1.744 k km/s

        Notes
        _____
        The values are taken from Example 4.7 of Curtis_[2]

        References
        ----------
        ..[2] Curtis, H. D. (2013). Orbital mechanics for engineering students. Butterworth-Heinemann.
        """
        h = 80000 * 1e6  # m^2/s
        e = 1.4
        semi_latus = h ** 2 / gm_earth
        a = semi_latus / (1 - e ** 2)
        i = deg2rad(30)
        raan = deg2rad(40)
        arg_p = deg2rad(60)
        true_anomaly = deg2rad(30)

        r_eci, v_eci = d_two_body.orbital_elements_to_rv(
            a, e, i, raan, arg_p, true_anomaly
        )
        r_eci_expected = np.array([-4040, 4815, 3629])
        np.testing.assert_allclose(r_eci / 1e3, r_eci_expected, atol=1)
        v_eci_expected = np.array([-10.39, -4.772, 1.744])
        np.testing.assert_allclose(v_eci / 1e3, v_eci_expected, atol=self.v_eci_atol)
