import gsw
import pygamma_n
import numpy as np
import xarray as xr
from scipy.interpolate import UnivariateSpline
import pygamma_n
from joblib import Parallel, delayed

from oceanpy.tools.netcdf import retrieve_attrs

__all__ = ['teos_from_insitu', 'neutral_density', 'connect_ssh_to_dynh', 'construct_gem', 'construct_satgem']

# ---------------------------------------------------------------------------
# Equation of state  →  SA, CT, rho
# ---------------------------------------------------------------------------

def teos_from_insitu(ds,
    variables=('t', 'SP', 'p'),
    coordinates=('longitude', 'latitude', 'pressure')): # dimensions=('profile', 'level'),

    """
    Compute Absolute Salinity and Conservative Temperature from T, S, p
    using TEOS-10 (gsw) on the original (station x pressure) grid.

    Parameters
    ----------
    ds : xr.Dataset
        Raw transect dataset with dims (station, pressure).
    variables : tuple of str
        Variable names for (temperature, salinity, pressure).
    dimensions : tuple of str
        Dimension names for (profile, level) axes.
    coordinates : tuple of str
        Coordinate names for (longitude, latitude, pressure).

    Returns
    -------
    xr.Dataset
        Dataset containing SA and CT on the original (station x pressure) grid.
    """
    
    t = ds[variables[0]]
    SP = ds[variables[1]]

    p_name = variables[2] if variables[2] in ds else coordinates[2]
    if p_name not in ds:
        raise KeyError(
            f"Pressure not found as variable '{variables[2]}' "
            f"or coordinate '{coordinates[2]}'.")
    p = ds[p_name]

    # Broadcast p to 2D if it is 1D along pressure
    if p.ndim == 1:
        p = p.broadcast_like(SP)

    lon = ds[coordinates[0]]
    lat = ds[coordinates[1]]
    # if lon.ndim == 1:
    #     lon = lon[:, np.newaxis]
    # if lat.ndim == 1:
    #     lat = lat[:, np.newaxis]

    SA = gsw.SA_from_SP(SP, p, lon, lat)
    SA.name = 'SA'
    CT = gsw.CT_from_t(SA, t, p)
    CT.name = 'CT'

    hydro = xr.merge([SA, CT])
    hydro.attrs.clear()
    hydro = hydro.assign_coords(ds.coords).assign_attrs(ds.attrs)
    variables = ['SA', 'CT']
    attrs = retrieve_attrs(variables)
    for var in variables:
        hydro[var] = hydro[var].assign_attrs(attrs[var])    
    
    return hydro

# neutral density (Jackett and McDougall, 1997)
# using: https://currents.soest.hawaii.edu/git/Oceanography_Tools/pygamma
# See also: http://www.teos-10.org/preteos10_software/neutral_density.html
def _gamman(s, t, p, lon_val, lats):
    """s, t: (lat, pressure) numpy arrays for one (time, lon)."""
    gamma, _, _ = pygamma_n.gamma_n(
        np.ma.masked_invalid(s),
        np.ma.masked_invalid(t),
        p,
        np.full(lats.shape, lon_val),
        lats,
    )
    return np.ma.filled(gamma, np.nan)


def neutral_density(ds, variables=('CT', 'SA'), dimensions=('time', 'longitude', 'latitude', 'pressure'), ncpus=-1):
    """
    Neutral density (gamma_n) from Absolute Salinity and Conservative Temperature.

    SA, CT : xarray DataArrays with dims including time_dim, lon, lat, p
    lon, lat, p : 1D DataArrays (coordinates), e.g. satgem.longitude, satgem.latitude,
                  satgem.pressure (dbar)
    Returns a DataArray with the same dims/order as CT.
    """

    CT, SA = ds[variables[0]], ds[variables[1]]
    lon, lat, p = ds[dimensions[1]], ds[dimensions[2]], ds[dimensions[3]]
    
    # In-situ temperature and practical salinity (aligned by dimension name)
    T = gsw.t_from_CT(SA, CT, p)
    SP = gsw.SP_from_SA(SA, p, lon, lat)

    # Fix dim order once, convert to numpy once
    SP = SP.transpose(*dimensions).values
    T = T.transpose(*dimensions).values
    p = p.values
    lon = lon.values
    lat = lat.values

    Nt, Nx = SP.shape[:2]
    args = [(i, j) for i in range(Nt) for j in range(Nx)]

    results = Parallel(n_jobs=ncpus)(
        delayed(_gamman)(SP[i, j], T[i, j], p, lon[j], lat)
        for i, j in args
    )

    gamma = np.stack(results).reshape(Nt, Nx, len(lat), len(p))

    gamman = xr.DataArray(
        gamma, dims=dimensions,
        coords={d: SA[d] for d in dimensions},
        name='gamman',
    ).transpose(*CT.dims)

    gamman.attrs['long_name'] = 'Neutral density (Jackett & McDougall 1997)'
    gamman.attrs['units'] = 'kgm-3'
    
    return gamman


    # if density == 'rho':
    #     rho = gsw.rho(SA, CT, p)
    #     rho.name = 'rho'
    #     return xr.merge([SA, CT, rho])
    # elif density == 'sigma':
    #     sigma = gsw.sigma0(SA, CT)
    #     rho.name = 'rho'

# ---------------------------------------------------------------------------
# Connect SSH to GEM  →  SSH, TEOS10, Stream function (Dynamic Height)
# ---------------------------------------------------------------------------
def connect_ssh_to_dynh(
    ssh, streamfunc,
    variables=('deltaD', 'g'),
    coordinates=('time', 'longitude', 'latitude', 'pressure'),
    dimensions=('profile', 'pressure')):
    
    try:
        ssh = ssh.get("adt", ssh.get("ADT", ssh))
    except AttributeError:
        pass

    # get SSH and DH at CTD locations
    try:
        ssh_ctd = ssh.sel(
            time=streamfunc[coordinates[0]], 
            longitude=streamfunc[coordinates[1]], 
            latitude=streamfunc[coordinates[2]], method='nearest').values
    except:
        ssh_ctd = ssh.values
    
    p_idx = np.isfinite(streamfunc[variables[0]]).all(dimensions[0]).argmax()
    print('p_0 closest to surface: %s' % streamfunc[coordinates[3]].isel({dimensions[1]: p_idx}).values)
    D = streamfunc[variables[0]].isel({dimensions[1]: p_idx}) / streamfunc[variables[1]].isel({dimensions[1]: p_idx})

    # relation between SSH and DH (y = ax + b)
    mask = np.isfinite(ssh_ctd) & np.isfinite(D)
    coeffs = np.polyfit(ssh_ctd[mask], D[mask], deg=1)
    D_ssh = xr.apply_ufunc(np.polyval, coeffs, ssh, dask="parallelized", output_dtypes=[ssh.dtype])
    # valid = (D_ssh >= D.min()) & (D_ssh <= D.max())
    # D_ssh = D_ssh.where(valid)
        
    return coeffs, D

def construct_gem(
    hydro, D, minobs=None, window_frac=None, smooth_fac=None,
    variables=('CT', 'SA'),
    coordinates=('time', 'longitude', 'latitude', 'pressure'),
    dimensions=('profile', 'pressure')):

    # fit splines once over stations (D is static)
    # if minobs is None:
    npf = len(hydro[dimensions[0]])
    splines = {}
    nobs = {}
    for p in hydro[coordinates[3]].values:
        p = int(p)
        splines[p] = {}
        for var in variables:
            mask = np.isfinite(D.values) & np.isfinite(hydro[var].sel({coordinates[3]: p}).values)
            x_raw, y_raw = D.values[mask], hydro[var].sel({coordinates[3]: p}).values[mask]
            
            # sort by x for spline
            sort_idx = np.argsort(x_raw)
            x, y = x_raw[sort_idx], y_raw[sort_idx]
            n = len(x)

            minobs = minobs if minobs is not None else 0.05 * npf
            if n >= minobs:
                # if var in ['CT', 'SA']:
                #     splines[p][var] = UnivariateSpline(x, y)
                # else:

                window_frac = window_frac if window_frac is not None else 0.1
                window = max(5, int(round(n * window_frac)))
                local_std = np.empty(n)
                half = window // 2
                for i in range(n):
                    lo, hi = max(0, i - half), min(n, i + half+1)
                    local_std[i] = np.std(y[lo:hi])
                
                # guard against both zero and absurdly tiny local_std blowing up weights
                floor = max(1e-6, 0.01 * np.nanstd(y))
                local_std = np.clip(local_std, floor, None)  # avoid divide-by-zero
                weight = 1.0 / local_std

                smooth_fac = smooth_fac if smooth_fac is not None else 2
                splines[p][var] = UnivariateSpline(x, y, w=weight, s=smooth_fac*len(weight))
                
                nobs[p] = n

    p_max = max(nobs.keys())
    print('p_max of static GEM: %s dbar, with %s of datapoints to fit spline' %(p_max, nobs[p_max]))
    
    # remove pressures with no splines from dict
    splines = {k: v for k, v in splines.items() if v != {}}
    return splines

def construct_satgem(
    ssh, splines, D_limits, coeffs, 
    variables=('CT', 'SA'), 
    coordinates=('time', 'longitude', 'latitude', 'pressure')):

    ssh = ssh.get("adt", ssh.get("ADT", ssh))
    
    # find dynamic height values from relation (y=ax+b) with ADT
    D_ssh = xr.apply_ufunc(np.polyval, coeffs, ssh, dask="parallelized", output_dtypes=[ssh.dtype])
    valid = (D_ssh >= D_limits[0]) & (D_ssh <= D_limits[1])
    D_ssh = D_ssh.where(valid)

    # evaluate splines on full D_ssh grid (time, lat, lon) for each pressure level
    D_flat = D_ssh.values.flatten()  # (time * lat * lon,)
    pressure_coord = list(splines.keys())
    output_shape = D_ssh.shape + (len(pressure_coord),)  # (time, lat, lon, pressure)
    results = {var: np.full(output_shape, np.nan) for var in variables}
    for i, p in enumerate(pressure_coord):
        p = int(p)
        for var in variables:
            if splines[p][var] is not None:
                results[var][:,:,:,i] = splines[p][var](D_flat).reshape(D_ssh.shape)

    # assemble into Dataset
    dims = list(ssh.dims)
    coords = {dim: ssh[dim] for dim in dims}
    coords[coordinates[3]] = pressure_coord
    data_dict = {var: xr.DataArray(results[var], dims=dims+[coordinates[3]], coords=coords) for var in variables}

    # add ssh and dynamic height fields
    data_dict['D'] = xr.DataArray(D_ssh, dims=dims, coords={dim: ssh[dim] for dim in dims})
    satgem = xr.merge([xr.Dataset(data_dict), ssh])

    return satgem