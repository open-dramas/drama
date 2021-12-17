import copy
import numpy as np
import scipy.interpolate as interpolate
import drama.utils as drtls
from drama import constants as const
from drama.geo import geometry as geom
from drama.geo.swath_geo import SingleSwath
from drama.io import cfg as cfg
from drama.orbits import sunsync_orbit as sso
from drama.geo.derived_geo import BistaticRadarGeometry

class CompanionPolarizations(BistaticRadarGeometry):
    """This class calculates useful geometric relations.

    Parameters
    ----------
    par_file :
        parameter file defining orbit, etc
    companion_delay :
        separation in seconds of companion satellited

    Returns
    -------

    """
    def __init__(self, par_file, companion_delay=None):
        self.ready = False
        super().__init__(par_file, companion_delay)
        # Receive Polarizarions
        # Horizontal Polarization
        # \hat{r}_r x \hat{z}
        z_n = np.array([0,0,1]).reshape((1, 1, 3))
        self.qH = np.cross(self.r_v_r, z_n, axis=-1)
        self.qH = self.qH / np.linalg.norm(self.qH, axis=2)[..., np.newaxis]
        self.qV = np.cross(self.qH, self.r_v_r)
        self.qV = self.qV / np.linalg.norm(self.qV, axis=2)[..., np.newaxis]
        # Out-of-plane
        self.qO = np.cross(self.r_v_t, self.r_v_r, axis=-1)
        self.qO = self.qO / np.linalg.norm(self.qO, axis=2)[..., np.newaxis]
        if self.qO[:,:,2].mean() < 0:
            self.qO = - self.qO
        # In-plane
        self.qI = np.cross(self.r_v_r, self.qO, axis=-1)
        # Rotation w.r.t. H-V
        self.IOrot = np.arcsin(np.sum(self.qO * self.qH, axis=-1))
        #self.qO = self.qO / np.linalg.norm(self.qO, axis=2)[..., np.newaxis]
        # Principal Polarizations
        # Mayor
        aux = self.r_v_t + self.r_v_r
        self.qM = np.cross(np.cross(aux, z_n, axis=-1),
                           self.r_v_r, axis=-1)
        self.qM = self.qM / np.linalg.norm(self.qM, axis=2)[..., np.newaxis]
        # Minor
        self.qm = np.cross(self.r_v_r, self.qM, axis=-1)
        self.PRProt = np.arcsin(np.sum(self.qM * self.qH, axis=-1))
        self.ready = True
        # Initialize latitude
        self.lat = 0

    @property
    def lat(self):
        """ """
        return self.__lat

    @lat.setter
    def lat(self, lat):
        """

        Parameters
        ----------
        lat :

        Returns
        -------

        """
        if not self.ready:
            return None
        self.__lat = lat
        mid_range = int(self.swth_t.lats.shape[1] / 2)
        lats = self.swth_t.lats
        asclats = lats[self.swth_t.asc_idx[0] : self.swth_t.asc_idx[1], mid_range]
        dsclats = lats[self.swth_t.asc_idx[1] :, mid_range]
        self.__asc_latind = np.argmin(np.abs(asclats - lat)) + self.swth_t.asc_idx[0]
        self.__dsc_latind = np.argmin(np.abs(dsclats - lat)) + self.swth_t.asc_idx[1]
        self.swth_t.lat = lat
        self.swth_r.lat = lat
        # Ascending
        self.__asc_incm2IOrot = interpolate.interp1d(
            self.swth_t.master_inc[self.__asc_latind],
            self.IOrot[self.__asc_latind],
            "linear",
            bounds_error=False,
            fill_value=np.NaN,
        )
        self.__asc_incm2PRProt = interpolate.interp1d(
            self.swth_t.master_inc[self.__asc_latind],
            self.PRProt[self.__asc_latind],
            "linear",
            bounds_error=False,
            fill_value=np.NaN,
        )
        # Descending
        self.__dsc_incm2IOrot = interpolate.interp1d(
            self.swth_t.master_inc[self.__dsc_latind],
            self.IOrot[self.__dsc_latind],
            "linear",
            bounds_error=False,
            fill_value=np.NaN,
        )
        self.__dsc_incm2PRProt = interpolate.interp1d(
            self.swth_t.master_inc[self.__dsc_latind],
            self.PRProt[self.__dsc_latind],
            "linear",
            bounds_error=False,
            fill_value=np.NaN,
        )

    def inc2IOrot(self, inc_m, ascending=True):
        """ Returns the rotation of the In-plane out-of-plane basis
            w.r.t. the H-V basis

        Parameters
        ----------
        inc :

        ascending :
             (Default value = True)

        Returns
        -------

        """
        if ascending:
            return self.__asc_incm2IOrot(inc_m)
        else:
            return self.__dsc_incm2IOrot(inc_m)

    def inc2PRProt(self, inc_m, ascending=True):
        """ Returns the rotation of the In-plane out-of-plane basis
            w.r.t. the H-V basis

        Parameters
        ----------
        inc :

        ascending :
             (Default value = True)

        Returns
        -------

        """
        if ascending:
            return self.__asc_incm2PRProt(inc_m)
        else:
            return self.__dsc_incm2PRProt(inc_m)

# %%
if __name__ == '__main__':
    import os
    from matplotlib import pyplot as plt
    stereoid_dir = os.path.expanduser("~/Documents/CODE/STEREOID")
    # drama_dir = os.path.expanduser("~/Code/drama")
    run_id = "2021_1"
    par_dir = os.path.join(stereoid_dir, "PAR")
    par_file = os.path.join(par_dir, ("Hrmny_%s.cfg" % run_id))
    bsgeo = CompanionPolarizations(par_file=par_file, companion_delay= 350e3/7.4e3)
#%%
    bsgeo.r_v_t[1000,100]
    bsgeo.r_v_r[1000,100]
    print(bsgeo.qH[1000,50])
    print(bsgeo.qV[1000,50])
    print(bsgeo.qO[1000,50])
    print(bsgeo.qI[1000,50])
    print(bsgeo.qM[1000,50])
    print(bsgeo.qm[1000,50])
    np.sum(bsgeo.qH[1000,100] * bsgeo.r_v_r[1000,100])
    bsgeo.qO[:,:,2].max()
    bsgeo.IOrot[1000,100]
    np.degrees(bsgeo.inc2IOrot(np.radians(20)))
