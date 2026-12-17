============
Observations
============

Functions in :mod:`oceanpy.obs` for hydrography, satellite altimetry and
velocity profiles.

Gravest Empirical Mode (GEM)
----------------------------

TEOS-10 conversion, neutral density, the link between sea surface height and
dynamic height, and construction of the GEM and satGEM.

.. automodule:: oceanpy.obs.satgem

Grid
----

Finite differences on regular latitude-longitude grids.

.. automodule:: oceanpy.obs.grid

Velocity
--------

Streamfunctions, geostrophic and gradient-wind velocities, vertical velocity
from continuity and ageostrophic velocity from the omega equation.

.. automodule:: oceanpy.obs.velocity

Satellite altimetry
-------------------

Gradient-wind velocity from sea surface height, from the balance

.. math::
  \kappa\left|{\bf u}\right|^2 + f\left|{\bf u}\right| = f\left|{\bf u_g}\right|

.. automodule:: oceanpy.obs.satellite

Quasi-geostrophic omega equation
--------------------------------

Buoyancy frequency, smoothing of stratification and topography, regridding to
depth and the boundary conditions of the omega equation.

.. automodule:: oceanpy.obs.omega

Tracer advection
----------------

Advection of temperature, salinity and oxygen by the geostrophic, ageostrophic
and vertical flow, and the heave-spice decomposition of tracer fluctuations.

.. automodule:: oceanpy.obs.advection

.. automodule:: oceanpy.obs.spice

Vertical velocity from profiles
-------------------------------

.. automodule:: oceanpy.obs.vertical_velocity

Tides
-----

.. automodule:: oceanpy.obs.tides

Hydrographic profiles
---------------------

Dynamic height (constant gravity), steric height, threshold mixed-layer depth
and front criteria on plain numpy (profile, pressure) arrays.

.. automodule:: oceanpy.obs.hydrography

CTD profiles
------------

.. automodule:: oceanpy.obs.ctd

Stability
---------

.. automodule:: oceanpy.obs.stability
