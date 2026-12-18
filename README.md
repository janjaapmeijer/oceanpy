# OceanPy
Python package for physical oceanography: Gravest Empirical Mode (GEM and satGEM)
reconstructions from hydrography and sea surface height, gradient-wind and
quasi-geostrophic (omega equation) velocities, tracer advection, and vertical
velocity from profiles. It is the core library of
[VelaGEM](https://github.com/janjaapmeijer/velagem).

Documentation: https://oceanpy.readthedocs.io

## Installation

```
git clone https://github.com/janjaapmeijer/oceanpy.git
cd oceanpy
conda env create -f environment.yml    # all dependencies, from conda-forge
conda activate oceanpy
pip install --no-deps -e .
```

## Usage

```python
import oceanpy as op
D = op.dynamic_height(SA, CT, p, p_top=20, p_ref=1900)
```

Modules are imported on first use (`oceanpy/_lazy.py`): `import oceanpy` is fast, and `op.<function>` or
`from oceanpy.obs.hydrography import dynamic_height` imports only the module that defines it. This matters
for parallel workers (joblib), which each import the package. `from oceanpy import *` still imports
everything. A new module must be added to `_MODULES` in its package's `__init__.py`.

## Structure

```
oceanpy
├── constants.py           OMEGA, G0, R_EARTH, coriolis(lat)
├── obs                    observations
│   ├── satgem.py          TEOS-10, neutral density, SSH-dynamic height link, GEM/satGEM
│   ├── grid.py            finite differences on lat-lon grids
│   ├── velocity.py        streamfunction, geostrophic/gradient-wind, w and ageostrophic velocity
│   ├── satellite.py       gradient wind from sea surface height
│   ├── omega.py           N2, smoothing, regridding, omega-equation boundary conditions
│   ├── advection.py       tracer advection by geostrophic, ageostrophic and vertical flow
│   ├── spice.py           heave-spice decomposition of tracer fluctuations
│   ├── vertical_velocity.py  w from pairs of velocity/density profiles (LADCP, EM-APEX)
│   ├── tides.py           TPXO barotropic tides, LADCP detiding
│   ├── ctd.py             CTD profiles
│   ├── hydrography.py     dynamic height (constant g), steric height, threshold MLD, front criteria
│   └── stability.py       mixed layer depth
├── models                 GCM diagnostics (grid, vorticity budget, velocity)
├── plot                   animations, maps (south-polar map axes)
├── tools                  contours, projections/distances, track curvature, netCDF attributes
└── docs
```
