"""
Physical constants shared by all oceanpy modules.

Reference values that depend on the application, such as a reference density rho0, are not
constants: they are keyword arguments of the functions that use them.
"""
import numpy as np

__all__ = ['OMEGA', 'G0', 'R_EARTH', 'coriolis']

OMEGA = 7.292115e-5     # s-1: Earth's rotation rate (as in TEOS-10, gsw.f)
G0 = 9.81               # m s-2: constant gravity (a latitude-dependent g adds spurious structure
                        #        to dynamic height and buoyancy)
R_EARTH = 6371e3        # m: mean Earth radius


def coriolis(lat):
    """
    Coriolis parameter f = 2 Omega sin(lat) (s-1), identical to gsw.f.

    lat : latitude (degrees north); float, numpy array or xarray.DataArray (the type is kept).
    """
    return 2 * OMEGA * np.sin(np.deg2rad(lat))
