===============
Getting Started
===============

Installation
------------

Create the conda environment with all dependencies from ``environment.yml``
(conda-forge), then install OceanPy itself into it:

.. code-block:: bash

   git clone https://github.com/janjaapmeijer/oceanpy.git
   cd oceanpy
   conda env create -f environment.yml
   conda activate oceanpy
   pip install --no-deps -e .

``--no-deps`` leaves the dependencies to conda, so pip does not replace
conda packages.

Dependencies
------------

``environment.yml`` lists everything OceanPy uses:

* Core: ``numpy``, ``scipy``, ``xarray``, ``pandas``, ``gsw`` (TEOS-10),
  ``netcdf4``, ``pyproj``, ``xgcm``, ``scikit-image``, ``matplotlib`` and
  ``ffmpeg`` (saving animations).
* Parallel computation: ``dask``, ``distributed`` and ``joblib``.
* Used by specific modules:

  * ``pygamma_n``: neutral density (:func:`oceanpy.obs.satgem.neutral_density`).
  * ``xinvert``: Poisson inversion in :mod:`oceanpy.obs.velocity`.
  * ``pytmd``: tidal currents in :mod:`oceanpy.obs.tides`.

* Optional: ``shapely``, ``pyshp`` and ``xlrd``, used only by
  ``tools/shapefiles`` and ``tools/readwrite``.

Modules are imported on first use, so a missing package only raises an error
when a module that needs it is first used.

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
