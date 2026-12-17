===============
Getting Started
===============

Installation
------------

Clone the repository and install it into your environment:

.. code-block:: bash

   git clone https://github.com/janjaapmeijer/oceanpy.git
   pip install -e oceanpy

Dependencies
------------

Core: ``numpy``, ``scipy``, ``xarray``, ``pandas``, ``gsw`` (TEOS-10),
``netCDF4``, ``pyproj``, ``xgcm``, ``scikit-image`` and ``matplotlib``.

Optional:

* ``pygamma_n``: neutral density (:func:`oceanpy.obs.satgem.neutral_density`).
* ``dask`` / ``distributed``: parallel computation of large fields.
* ``xinvert``: solves the omega equation in VelaGEM; OceanPy builds its
  forcing and boundary conditions (:mod:`oceanpy.obs.omega`).

Quick start
-----------

All public functions are available from the top-level package:

.. code-block:: python

   import oceanpy as op

   # TEOS-10 variables (CT, SA) from in-situ CTD profiles (t, SP, p)
   hydro = op.teos_from_insitu(ctd)

   # dynamic height anomaly relative to 1500 dbar
   deltaD = op.dyn_hght_anomaly(hydro, p_ref=1500)

   # regress dynamic height on absolute dynamic topography at the casts
   coeffs, D = op.connect_ssh_to_dynh(adt_at_casts, deltaD)

   # GEM: CT and SA as smooth functions of dynamic height and pressure
   gem = op.construct_gem(hydro, D, variables=('CT', 'SA'))

See :doc:`observations` for the full API.
