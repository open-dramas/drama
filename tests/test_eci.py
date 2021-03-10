import unittest
from datetime import datetime

import numpy as np
from astropy.time import Time

import drama.geo.geometry as d_geo


class TestECI(unittest.TestCase):
    def test_eci_to_ecef(self):
        # Test values from Matlab documentation on eci2ecef
        t0_utc = datetime(2019, 1, 4, 12)
        # t0_utc = Time(t0_utc, format="datetime", scale="utc")
        # epoch = t0_utc.jd
        eci = [-2981784, 5207055, 3161595]
        ecef = d_geo.eci_to_ecef(eci, t0_utc)
        np.testing.assert_allclose(ecef, [-5.7627e6, -1.6827e6, 3.1560e6], rtol=0.02)

    def test_eci_to_ecef2(self):
        """
        Notes
        -----
        Test scenario taken from Vallado_[1] Example 3-15: Performing IAU-76/FK5 reduction.
        The example shows that for
        UTC epoch = April 6, 2004, 07:51:28.386009

        """
        t0_utc = datetime(2004, 4, 6, 7, 51, 28)
        eci = [5102.50895790e3, 6123.01140070e3, 6378.13692820e3]
        ecef = d_geo.eci_to_ecef(eci, t0_utc)
        np.testing.assert_allclose(
            ecef, [-1033.4793830e3, 7901.2952754e3, 6380.3565958e3], rtol=0.02
        )

    def test_eci_to_ecef2_array(self):
        to_utc = np.array((datetime(2019, 1, 4, 12), datetime(2004, 4, 6, 7, 51, 28)))
        eci = np.array(
            [
                (-2981784, 5207055, 3161595),
                (5102.50895790e3, 6123.01140070e3, 6378.13692820e3),
            ]
        )
        expected = np.array(
            [
                (-5.7627e6, -1.6827e6, 3.1560e6),
                (-1033.4793830e3, 7901.2952754e3, 6380.3565958e3),
            ]
        )
        ecef = d_geo.eci_to_ecef(eci, to_utc)
        np.testing.assert_allclose(ecef, expected, rtol=0.02)


if __name__ == "__main__":
    unittest.main()
