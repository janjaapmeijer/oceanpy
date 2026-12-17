import xarray as xr
import numpy as np
from gsw import Nsquared, z_from_p
from oceanpy.constants import coriolis, R_EARTH
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import median_filter, gaussian_filter1d, gaussian_filter


__all__ = ['buoyancy_frequency', 'smooth_N2', 'regrid_to_depth', 'smooth_topography',
           'boundary_conditions_for_omega', 'BOTTOM_BCS']

# bottom boundary conditions of the omega equation (see velagem/docs/omega-boundary.tex)
BOTTOM_BCS = ('zero', 'kinematic')

def buoyancy_frequency(satgem, lon_name='longitude', lat_name='latitude', z_name='pressure'):
    """
    N² = -g/rho0 * d(rho)/dz       buoyancy frequency squared (s^-2)

    Parameters
    ----------
    rho  : xr.DataArray (z, x)   in-situ density (kg/m^3)
    g    : float                 gravitational acceleration (m/s^2)
    rho0 : float                 reference density (kg/m^3)

    Returns
    -------
    xr.Dataset with N2
    """

    N2, p_mid = xr.apply_ufunc(
        Nsquared,
        satgem.SA, satgem.CT, satgem.pressure, satgem.latitude,
        input_core_dims=[[z_name], [z_name], [z_name], []],
        output_core_dims=[[z_name+'_mid'], [z_name+'_mid']],
        vectorize=True, dask='parallelized',
        output_dtypes=[satgem.SA.dtype, satgem.pressure.dtype],
        dask_gufunc_kwargs={'output_sizes': {z_name+'_mid': satgem.sizes[z_name] - 1}})
    
    pressure_mid = (satgem.pressure[1:].values + satgem.pressure[:-1].values)/2
    N2 = N2.assign_coords(pressure_mid=pressure_mid)
    N2 = N2.interp(pressure_mid=satgem.pressure.values).rename({z_name+'_mid': z_name})
    N2.attrs = {'long_name': 'Buoyancy frequency squared', 'units': 's-2'}

    return N2

def smooth_N2(N2, dim='depth', median_size=5, gaussian_sigma=1.5, floor=1e-8):
    """
    Smooth a stratification (N^2) profile along `dim` without truncating
    the domain or relying on a hard floor to suppress noisy/near-zero values.
    """

    N2 = N2.sortby(dim)
    # fill nan and extrapolate at the ends of the profile
    N2_filled = N2.interpolate_na(dim=dim, method='linear', fill_value='extrapolate')

    # smooth in log-space, treating the surface and deep proportinally
    prop = np.log(N2_filled.clip(min=floor))

    def _smooth_1d(arr):
        arr = median_filter(arr, size=median_size, mode='nearest')
        arr = gaussian_filter1d(arr, sigma=gaussian_sigma, mode='nearest')
        return arr

    logN2_smooth = xr.apply_ufunc(
        _smooth_1d, prop,
        input_core_dims=[[dim]], output_core_dims=[[dim]],
        vectorize=True,
    )

    N2_smooth = np.exp(logN2_smooth)
    N2_smooth = xr.where(N2_smooth < floor, floor, N2_smooth)
    
    return N2_smooth.sortby(dim, ascending=False)

def regrid_to_depth(ds, ssh, deltaD, gravity, depth_grd, variables=None):
    """
    Transform a dataset from pressure to depth coordinates.

    Parameters
    ----------
    ds : xr.Dataset
        Must contain variables 'CT', 'SA', 'adt' and dims/coords
        'time', 'latitude', 'longitude', 'pressure'.
    gravity : float
        Gravitational acceleration (m/s^2) used to compute surface geopotential.
    depth_grd : array-like, optional
        Target depth levels (negative downward, in metres).
        Defaults to np.arange(-1500, 0, 10).

    Returns
    -------
    xr.Dataset
        Dataset with CT, SA (and pressure as a variable) on dims
        (time, latitude, longitude, depth).
    """
    depth_grd = np.asarray(depth_grd, dtype=float)
    if variables is None:
        variables = [var for var in list(ds.variables.keys()) if var not in list(ds.coords.keys())]
    
    ssh = ssh.get("adt", ssh.get("ADT", ssh))

    # --- 1. Compute depth from pressure (your existing logic) ---
    # geopotential at p_0 surface
    # p_0 = rho_0 * g * eta
    # surface geopotential
    Phi = gravity * ssh
    
    depth = xr.apply_ufunc(z_from_p, ds.pressure, ds.latitude, deltaD, Phi,
                           dask="parallelized", output_dtypes=[float],).transpose(
        "time", "latitude", "longitude", "pressure")

    # --- 2. 1D interpolation along pressure for each (t, lat, lon) column ---
    def _interp_column(var_col, depth_col, target):
        # Remove NaNs
        valid     = np.isfinite(depth_col) & np.isfinite(var_col)
        depth_col = depth_col[valid]
        var_col   = var_col[valid]
        
        if len(depth_col) < 2:
            return np.full(len(target), np.nan)
        
        # Sort ascending and remove duplicates
        order        = np.argsort(depth_col)
        depth_sorted = depth_col[order]
        var_sorted   = var_col[order]
        
        _, unique_idx = np.unique(depth_sorted, return_index=True)
        depth_unique  = depth_sorted[unique_idx]
        var_unique    = var_sorted[unique_idx]
    
        # flip it to ascending for np.interp, then flip result back to match original target order
        result = np.interp(np.flip(target), depth_unique, var_unique, left=np.nan, right=np.nan)
        return np.flip(result)
    
    def _to_depth(var):
        return xr.apply_ufunc(_interp_column, var, depth,
            input_core_dims=[["pressure"], ["pressure"]], output_core_dims=[["depth"]], exclude_dims={"pressure"},
            vectorize=True, kwargs={"target": depth_grd}, output_dtypes=[float], dask="parallelized", dask_gufunc_kwargs={"output_sizes": {"depth": len(depth_grd)}})

    data_vars = {}
    for var in variables:
        data_vars[var] = _to_depth(ds[var])

    # Pressure as a data variable on the new grid
    if 'pressure' in ds.coords:    
        pressure_b = ds.pressure.broadcast_like(depth)
        p_d = _to_depth(pressure_b)
        data_vars['p'] = p_d

    # --- 3. Return data in xarray.Dataset ---
    out = xr.Dataset( data_vars,
        coords={"time": ds.time, "latitude": ds.latitude, "longitude": ds.longitude, "depth": depth_grd},)
    out["depth"].attrs.update(units="m", positive="up", long_name="depth (negative downward)")
    if 'p' in data_vars.keys():
        out["p"].attrs.update(units="dbar", long_name="sea water pressure")    
    
    return out

def smooth_topography(H, scale_km, lat='latitude', lon='longitude', R_earth=R_EARTH):
    """
    Gaussian smoothing of the seafloor height H (lat, lon) with standard deviation `scale_km`, used for
    the slope in the kinematic bottom condition w_b = u_b . grad(h). The grid spacing in km is taken
    at the mean latitude; NaN (land) is left out of the average and stays NaN.
    """
    dlat = float(abs(H[lat].diff(lat)).median())
    dlon = float(abs(H[lon].diff(lon)).median())
    dy = R_earth * np.deg2rad(dlat) / 1e3
    dx = R_earth * np.deg2rad(dlon) * np.cos(np.deg2rad(float(H[lat].mean()))) / 1e3
    H = H.transpose(lat, lon)
    valid = np.isfinite(H.values)
    sigma = (scale_km / dy, scale_km / dx)
    num = gaussian_filter(np.where(valid, H.values, 0.), sigma, mode='nearest')
    den = gaussian_filter(valid.astype(float), sigma, mode='nearest')
    out = H.copy(data=np.where(valid, num / den, np.nan))
    out.attrs.update(H.attrs, smoothing=f'Gaussian, sigma = {scale_km:g} km')
    return out


def _bottom_level(FQ):
    """
    First undefined level below each water column of the forcing FQ (time, depth, lat, lon).

    Returns kb (index of the first level below the water column), zb (its depth; the deepest grid
    level for columns without an undefined level) and has_bottom (column has an undefined level).
    The surface level is never taken as the bottom.
    """
    invalid = FQ.isel(time=0, drop=True).isnull()
    invalid = invalid.where(invalid.depth < 0, False)
    has_bottom = invalid.any('depth')
    kb = invalid.argmax('depth')
    zb = FQ.depth.isel(depth=kb).where(has_bottom, FQ.depth.min())
    return kb, zb, has_bottom


def boundary_conditions_for_omega(grid, FQ, bottom='kinematic', *, N2=None, w_side=None, mask_topo=None,
                                  vel=None, H=None, H_slope=None, decay_scale=100.0,
                                  ub_prime=None, vb_prime=None,
                                  dims=('time', 'depth', 'latitude', 'longitude')):
    """
    Boundary conditions for the QG omega equation solved with xinvert (see velagem/src/03_omega.py).

        f^2 d2w/dz2 + N^2 lap_h(w) = FQ

    Surface: w = 0 (rigid lid; `w_side` there, which is 0 for w from gradient-wind continuity).
    Lateral edges: set by the solver's iParams['BCs'] ('extend': dw/dn = 0; 'fixed': `w_side`).
    Topography flanks: w = 0 (xinvert keeps undefined cells at 0). `w_side` is also the initial guess.
    Bottom, `bottom`:

    - 'zero':      w = 0 at the first level below the water column;
    - 'kinematic': w = u_b . grad(h) where the forcing ends at the seafloor (no flow through a sloping
                   bottom); columns deeper than the forcing end on an artificial level and keep w = 0.
                   xinvert keeps w = 0 at every undefined point, so the value is imposed by lifting:
                   w = w' + w_lift, with w_lift = w_b at the bottom level decaying upward over
                   `decay_scale` (m); w' solves the equation with forcing FQ - L(w_lift).

    Parameters
    ----------
    grid : oceanpy Grid ('X', 'Y' on longitude, latitude)
    FQ : xr.DataArray (time, depth, latitude, longitude), forcing; NaN below the water column.
    bottom : {'zero', 'kinematic'}
    N2 : xr.DataArray (depth,) or (time, depth), buoyancy frequency used by the solver (kinematic).
    w_side : xr.DataArray, optional, boundary values of w at the lateral edges (same grid as FQ).
    mask_topo : xr.DataArray of bool, optional, True below the seafloor.
    vel : xr.Dataset with 'u', 'v' (forcing velocity; kinematic only).
    H : xr.DataArray (latitude, longitude), seafloor height (negative; kinematic only); decides where the
        GEM reaches the seafloor (must match the topography mask).
    H_slope : xr.DataArray, optional, seafloor height used only for the slope in w_b = u_b . grad(h)
        (e.g. smoothed with smooth_topography); default H.
    decay_scale : float, vertical scale (m) of the lifting field (kinematic only).
    ub_prime, vb_prime : xr.DataArray (time, latitude, longitude), optional, velocity added to the forcing
        velocity at the bottom level in w_b (kinematic only), e.g. the deep-pressure anomaly u_b' of a deep
        layer that the GEM does not contain.

    Returns
    -------
    xr.Dataset with
        FQ    : forcing passed to the solver (FQ - L(w_lift) for kinematic);
        icbc  : initial guess and fixed boundary values;
        wb    : bottom vertical velocity (time, latitude, longitude); 0 unless kinematic;
        w_lift: (kinematic only) field added to the solution;
    attrs: bottom, and for kinematic the fraction of seafloor columns.
    """
    if bottom not in BOTTOM_BCS:
        raise ValueError(f"unknown bottom boundary condition {bottom!r}, choose from {BOTTOM_BCS}")

    FQ = FQ.transpose(*dims)
    if w_side is None:
        icbc = xr.zeros_like(FQ)
    else:
        icbc = xr.where(np.isfinite(w_side), w_side, 0).transpose(*dims)
    if mask_topo is not None:
        icbc = icbc.where(~mask_topo, 0)
    icbc = icbc.transpose(*dims)

    wb = xr.zeros_like(FQ.isel(depth=0, drop=True))
    out = {}
    attrs = {'bottom': bottom}

    if bottom == 'kinematic':
        if vel is None or H is None or N2 is None:
            raise ValueError("bottom = 'kinematic' needs vel, H and N2")
        kb, zb, has_bottom = _bottom_level(FQ)
        h = H.reindex_like(zb, method='nearest').load()
        # the forcing ends at the seafloor (not at the artificial level below the deepest GEM level)
        seafloor = ((zb < h) & has_bottom).load()
        ub = vel.u.isel(depth=(kb - 1).clip(0)).drop_vars('depth', errors='ignore')
        vb = vel.v.isel(depth=(kb - 1).clip(0)).drop_vars('depth', errors='ignore')
        if ub_prime is not None:
            ub = ub + ub_prime.fillna(0)
            vb = vb + vb_prime.fillna(0)
        h_slope = h if H_slope is None else H_slope.reindex_like(zb, method='nearest').load()
        dhdx, dhdy = grid.gradient(h_slope, ['X', 'Y'])
        wb = (ub * dhdx + vb * dhdy).where(seafloor, 0).fillna(0).transpose(
            'time', 'latitude', 'longitude').load()

        # lifting field: w_b at the bottom level, decaying upward, so that its grid-scale structure
        # (from the topography) stays near the bottom
        w_lift = (wb * np.exp(-(FQ.depth - zb) / decay_scale)).where(FQ.depth >= zb, wb)
        w_lift = w_lift.transpose(*dims).load()
        # omega operator applied to w_lift: f(lat)^2 d2/dz2 (same second difference as the solver) + N2 lap_h
        f_lat = coriolis(FQ.latitude)
        dz = float(abs(FQ.depth.diff('depth')).median())
        d2z = (w_lift.shift(depth=1) - 2 * w_lift + w_lift.shift(depth=-1)) / dz**2
        Lw = (f_lat**2 * d2z + N2 * grid.laplacian(w_lift)).fillna(0)
        FQ = (FQ - Lw).transpose(*dims)
        icbc = (icbc - w_lift)
        if mask_topo is not None:
            icbc = icbc.where(~mask_topo, 0)
        icbc = icbc.transpose(*dims)
        out['w_lift'] = w_lift
        attrs['seafloor_fraction'] = float(seafloor.mean())

    out.update(FQ=FQ.load(), icbc=icbc.load(), wb=wb.rename(None))
    return xr.Dataset(out, attrs=attrs)


