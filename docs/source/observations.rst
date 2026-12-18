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

Gradient-wind speed
^^^^^^^^^^^^^^^^^^^

:class:`~oceanpy.obs.velocity.GradientWindVelocity` solves the gradient-wind
balance (Holton 2004) along the streamlines of the geostrophic flow,

.. math::
  \kappa V^2 + fV = fV_g ,

with :math:`V_g = |\mathbf{u}_g|`, :math:`f` the Coriolis parameter and
:math:`\kappa = 1/R` the signed curvature of the streamlines
(:attr:`~oceanpy.obs.velocity.StreamFunction.curvature`). The gradient-wind
velocity has the direction of :math:`\mathbf{u}_g` and the speed :math:`V`.

**Roots.** With :math:`x = 4V_g\kappa/f`, the two roots of the quadratic are

.. math::
  V = -\frac{fR}{2} \pm \sqrt{\frac{f^2R^2}{4} + fRV_g}
    = \frac{f}{2\kappa}\left(-1 \pm \sqrt{1 + x}\right) ,

where the sign of :math:`f/\kappa` is absorbed in :math:`\pm`. For
:math:`\kappa \to 0` (straight flow), :math:`\sqrt{1+x} \approx 1 + x/2`, so
the root with :math:`+\sqrt{1+x}` tends to :math:`V_g` (the *regular* root),
while the other tends to :math:`-f/\kappa` and has no geostrophic limit (the
*anomalous* root). The usual classification by hemisphere and sense of
rotation (NH cyclonic: minus, NH anticyclonic: plus, SH cyclonic: plus, SH
anticyclonic: minus, in the :math:`R` form) selects the regular root in all
four cases.

**Cancellation-free form.** Multiplying the regular root by
:math:`(1 + \sqrt{1+x})/(1 + \sqrt{1+x})` and using
:math:`(\sqrt{1+x} - 1)(\sqrt{1+x} + 1) = x`,

.. math::
  V = \frac{f}{2\kappa}\,\frac{x}{1 + \sqrt{1+x}}
    = \frac{2V_g}{1 + \sqrt{1 + 4V_g\kappa/f}} .

The two forms are equal in exact arithmetic, but only the second is safe in
floating point. The :math:`R` form subtracts two terms of size
:math:`|fR|/2`, so its absolute rounding error is about
:math:`\epsilon\,|fR|/2` (:math:`\epsilon \approx 2\times10^{-16}`); on nearly
straight streamlines of gridded fields (:math:`\kappa \sim 10^{-26}` m\
:sup:`-1`, :math:`f \sim 10^{-4}` s\ :sup:`-1`) that is
:math:`\sim 10^{6}` m s\ :sup:`-1`. In the second form the denominator is at
least 1, there is no subtraction, and :math:`\kappa = 0` gives
:math:`V = V_g` without a special case. ``GradientWindVelocity`` uses the
second form (since December 2026); away from near-zero curvature the two agree
to :math:`10^{-13}` m s\ :sup:`-1`.

**Range.** :math:`x > 0` (cyclonic curvature) gives :math:`V < V_g`
(subgeostrophic); :math:`-1 \le x < 0` (anticyclonic) gives
:math:`V_g < V \le 2V_g` (supergeostrophic). For :math:`x < -1` (tight
anticyclones) there is no real root and :math:`V = V_g` is used, as where
:math:`\kappa` is undefined (stagnation points).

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
