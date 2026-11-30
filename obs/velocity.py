"""
Classes
-------
StreamFunction
    Wraps a scalar field (SSH or dynamic height anomaly) and a Grid.
    Computes and caches spatial derivatives, curvature, and flow
    orientation using the Grid's metric throughout.
 
GeostrophicVelocity
    Geostrophic velocity from SSH (adt), dynamic height anomaly (deltaD),
    or both combined.  The mode is determined by which inputs are provided:
 
      adt only   → surface absolute geostrophic velocity
      deltaD only → baroclinic shear only (no surface reference)
      adt + deltaD → combined: barotropic + baroclinic shear geostrophic velocities
 
GradientWindVelocity
    Gradient wind correction applied on top of GeostrophicVelocity.
    Accepts the same adt / deltaD inputs and constructs the geostrophic
    velocity internally.  Solves the gradient wind equation for each
    hemisphere and curvature sign (Holton, 2004), falling back to
    geostrophic speed where the discriminant is negative or curvature
    is zero.
"""
 
from __future__ import annotations
 
import numpy as np
import xarray as xr
from distributed import get_client
from oceanpy.tools.netcdf import retrieve_attrs

from gsw import grav, geo_strf_dyn_height, f as coriolis
 
__all__ = [
    'StreamFunction',
    'GeostrophicVelocity',
    'GradientWindVelocity',
    'dyn_hght_anomaly',
    'w_from_gradientwind',
    'ageostrophic_velocity_from_omega',
    'decompose_vel_wrt_ssh'
]
 
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
 
def _broadcast_fcor(lat: xr.DataArray, like: xr.DataArray) -> xr.DataArray:
    """
    Coriolis parameter broadcast to the shape of `like`.
    """
    return xr.DataArray(coriolis(lat.values), coords=lat.coords, dims=lat.dims)
 
 
def _broadcast_gravity(lat: xr.DataArray, like: xr.DataArray) -> xr.DataArray:
    """Surface gravity broadcast to the shape of `like`."""
    return xr.DataArray(grav(lat.values, p=0), coords=lat.coords, dims=lat.dims)
 
 
# def _smooth(field: xr.DataArray, method: str | None, window: int) -> xr.DataArray:
#     """
#     Optional 2-D smoothing on a DataArray.
#     Works on the last two dimensions so it is safe inside apply_ufunc
#     and on full (time, lat, lon) arrays alike.
#     """
#     if method is None:
#         return field
#     from scipy.ndimage import uniform_filter, gaussian_filter
#     fn = uniform_filter if method == 'boxcar' else gaussian_filter
#     return xr.apply_ufunc(
#         fn, field, kwargs={'size': window},
#         dask='parallelized', output_dtypes=[field.dtype],
#     )

def _smooth(field: xr.DataArray, method: str | None, window: int) -> xr.DataArray:
    """
    NaN-aware 2-D smoothing on a DataArray.
 
    Both scipy filters propagate NaNs across the entire kernel window,
    which blanks out large regions near land/data boundaries.
    Fix: replace NaNs with zero, smooth field and validity mask
    separately with the same kernel, then divide.  Equivalent to a
    weighted average where NaN cells contribute zero weight.
    Result is NaN only where the *entire* kernel window was NaN.
 
    Parameters
    ----------
    method : 'boxcar' or 'gaussian'
        boxcar   -> scipy.ndimage.uniform_filter  (kernel size = window)
        gaussian -> scipy.ndimage.gaussian_filter (sigma = window)
    window : int
        For boxcar:   kernel width in grid cells.
        For gaussian: standard deviation in grid cells.
    """
    if method is None:
        return field
 
    from scipy.ndimage import uniform_filter, gaussian_filter
 
    is_gaussian = method == 'gaussian'
    fn  = gaussian_filter if is_gaussian else uniform_filter
    kw  = {'sigma': window} if is_gaussian else {'size': window}
 
    def _nan_aware(arr):
        mask        = np.isfinite(arr).astype(float)
        filled      = np.where(np.isfinite(arr), arr, 0.0)
        smooth_data = fn(filled, **kw)
        smooth_mask = fn(mask,   **kw)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(smooth_mask > 0, smooth_data / smooth_mask, np.nan)
 
    return xr.apply_ufunc(
        _nan_aware, field,
        dask='parallelized', output_dtypes=[field.dtype],
    )

 
 
# ---------------------------------------------------------------------------
# StreamFunction
# ---------------------------------------------------------------------------
 
class StreamFunction:
    """
    Scalar stream-function field with metric-aware spatial derivatives.
 
    Parameters
    ----------
    field : xr.DataArray
        The scalar field ψ.  Units: m (SSH/ADT) or m² s⁻² (ΔD).
    grid : Grid
        An initialised Grid instance from grid.py.
    smooth : None | str | dict
        Optional smoothing applied to the first derivatives before any
        further computation.  Accepts ``'boxcar'``, ``'gaussian'``,
        or ``{'boxcar': window}`` / ``{'gaussian': window}``.
    """
 
    def __init__(self, field: xr.DataArray, grid, smooth=None):
        self.field        = field
        self.grid         = grid
        self._smooth_spec = self._parse_smooth(smooth)
        self._dfdx        = None   # lazy
        self._dfdy        = None

    @classmethod
    def from_gradients(cls, dfdx: xr.DataArray, dfdy: xr.DataArray, grid,
                       field: xr.DataArray = None) -> 'StreamFunction':
        """
        Build a StreamFunction from precomputed first derivatives.

        Use this when ∇ψ is known more reliably than ψ itself, e.g. the
        combined SSH + ΔD geostrophic streamfunction, whose gradient is
        (f·vg, -f·ug).  The gradients are taken as final: no smoothing or
        masking is applied.  ``field`` is optional and informational only.
        """
        sf = cls(field, grid, smooth=None)
        sf._dfdx = dfdx
        sf._dfdy = dfdy
        return sf

    # ------------------------------------------------------------------
    # Public properties — all lazy, computed on first access
    # ------------------------------------------------------------------
 
    @property
    def dfdx(self) -> xr.DataArray:
        """∂ψ/∂x in physical units per metre (eastward positive)."""
        if self._dfdx is None:
            self._compute_gradients()
        return self._dfdx
 
    @property
    def dfdy(self) -> xr.DataArray:
        """∂ψ/∂y in physical units per metre (northward positive)."""
        if self._dfdy is None:
            self._compute_gradients()
        return self._dfdy
 
    @property
    def speed(self) -> xr.DataArray:
        """Magnitude of the horizontal gradient |∇ψ|."""
        return np.sqrt(self.dfdx**2 + self.dfdy**2)
 
    @property
    def curvature(self) -> xr.DataArray:
        """
        Signed curvature κ of the streamlines (m⁻¹).
 
            κ = [-(∂²ψ/∂x²)(∂ψ/∂y)² - (∂²ψ/∂y²)(∂ψ/∂x)²
                  + 2(∂²ψ/∂x∂y)(∂ψ/∂x)(∂ψ/∂y)] / |∇ψ|³
 
        Masked where |∇ψ| ≈ 0 (stagnation points).
        """
        d2fdx2  = self.grid.gradient(self.dfdx, dims=['X'])
        d2fdy2  = self.grid.gradient(self.dfdy, dims=['Y'])
        d2fdxdy = self.grid.gradient(self.dfdx, dims=['Y'])
 
        px, py = self.dfdx, self.dfdy
        denom  = (px**2 + py**2) ** (3/2)
 
        kappa = (- d2fdx2  * py**2
                 - d2fdy2  * px**2
                 + 2 * d2fdxdy * px * py) / denom
 
        return kappa.where(denom > 0)
 
    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
 
    def _compute_gradients(self):
        method, window = self._smooth_spec

        # Identify the valid CTD coverage mask before any filling
        valid = np.isfinite(self.field)

        # Fill NaNs at the boundary with zero — we will mask them back
        # afterward. Zero is safe here because we're not extrapolating
        # into the NaN region — we only use the result where valid is True,
        # expanded inward by one cell to exclude stencil-contaminated edges.
        field_filled = self.field.fillna(0.0)
        
        gx, gy = self.grid.gradient(field_filled, dims=['X', 'Y'])
    
        # Erode the valid mask by 1 cell in each direction to exclude
        # any derivative point whose stencil touched a NaN neighbour.
        # rolling(...).min() acts as a morphological erosion:
        #   if any cell in the 3-point window is 0 (was NaN), result is 0.
        lon_dim = self.grid.dmap['X']
        lat_dim = self.grid.dmap['Y']
        eroded  = (valid.astype(float)
                .rolling({lon_dim: 3}, center=True, min_periods=3).min()
                .rolling({lat_dim: 3}, center=True, min_periods=3).min()
                .fillna(0)
                .astype(bool))

        self._dfdx = _smooth(gx.where(eroded), method, window)
        self._dfdy = _smooth(gy.where(eroded), method, window)
 
    @staticmethod
    def _parse_smooth(smooth) -> tuple[str | None, int]:
        if smooth is None or smooth is False:
            return None, 3
        methods = ('boxcar', 'gaussian')
        if isinstance(smooth, dict):
            method, window = next(iter(smooth.items()))
            if method not in methods:
                raise ValueError(
                    f"smooth method must be one of {methods}, got '{method}'")
            if not isinstance(window, int):
                raise TypeError(
                    f"smooth window must be int, got {type(window)}")
            return method, window
        if isinstance(smooth, str):
            if smooth not in methods:
                raise ValueError(
                    f"smooth method must be one of {methods}, got '{smooth}'")
            return smooth, 3
        raise TypeError(
            f"smooth must be None, str, or dict, got {type(smooth)}")
 
 
# ---------------------------------------------------------------------------
# GeostrophicVelocity
# ---------------------------------------------------------------------------
 
class GeostrophicVelocity:
    """
    Geostrophic velocity from SSH, dynamic height anomaly, or both.
 
    The computation mode is determined by which fields are supplied:
 
    ``adt`` only
        Surface absolute geostrophic velocity.
        u = -(g/f) ∂η/∂y,  v = (g/f) ∂η/∂x
        Result has no pressure dimension.
 
    ``deltaD`` only
        Baroclinic shear geostrophic velocity without a surface reference.
        u = -(1/f) ∂ΔD/∂y,  v = (1/f) ∂ΔD/∂x
        Result has the same dimensions as deltaD (includes pressure).
 
    ``adt`` + ``deltaD``
        Combined barotropic + baroclinic.
        u_absolute = u_barotropic + u_baroclinic
        At pressure=0 the surface absolute geostrophic (satellite) velocities are 
        substituted directly because CTD data is typically unreliable at the surface.
 
    Parameters
    ----------
    grid : Grid
        Shared Grid instance from grid.py.  Pass the same instance to
        both GeostrophicVelocity and GradientWindVelocity to maximise
        metric-scale cache reuse.
    adt : xr.DataArray, optional
        Absolute dynamic topography η  (m).
    deltaD : xr.DataArray, optional
        Dynamic height anomaly ΔD  (m² s⁻²).
    lat_name, lon_name : str
        Coordinate names for latitude and longitude.
    smooth : None | str | dict
        Smoothing specification forwarded to StreamFunction.
        Applied once to the first derivatives; curvature and second
        derivatives are computed from the already-smoothed gradients.
    """
 
    def __init__(self, grid, *, adt: xr.DataArray = None,
                 deltaD: xr.DataArray = None,
                 lat_name: str = 'latitude',
                 lon_name: str = 'longitude',
                 smooth=None):
 
        if adt is None and deltaD is None:
            raise ValueError("At least one of 'adt' or 'deltaD' must be provided.")
 
        self.grid     = grid
        self.lat_name = lat_name
        self.lon_name = lon_name
 
        # Build StreamFunction objects for whichever fields were supplied.
        # Both share the same grid so the metric-scale cache is reused.
        self._sf_adt    = StreamFunction(adt,    grid, smooth=smooth) \
                          if adt    is not None else None
        self._sf_deltaD = StreamFunction(deltaD, grid, smooth=smooth) \
                          if deltaD is not None else None
        self._sf_combined = None   # lazy, combined mode only
        self._result = None   # cached Dataset
 
    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
 
    @property
    def mode(self) -> str:
        """One of 'surface', 'baroclinic', or 'combined'."""
        if self._sf_adt is not None and self._sf_deltaD is not None:
            return 'combined'
        if self._sf_adt is not None:
            return 'surface'
        return 'baroclinic'
 
    def compute(self, verbose=True) -> xr.Dataset:
        """
        Compute geostrophic velocities.
 
        Parameters
        ----------
        verbose : bool
            If True (default), print the computation mode and relevant
            references on the first call.
 
        Returns
        -------
        xr.Dataset
            Variables: ug, vg, Vg  (m s⁻¹).
            Dimensions match the input field(s).
 
        References
        ----------
        Theory and decomposition:
            Stewart, R.H. (2008). Introduction to Physical Oceanography,
            Chapter 10. Texas A&M University (open access).
            https://geo.libretexts.org/Bookshelves/Oceanography/
            Introduction_to_Physical_Oceanography_(Stewart)
 
            Beal, L.M. Lecture 12: Geostrophic Velocity. University of Miami.
            https://beal-agulhas.earth.miami.edu/teaching/courses/lecture-twelve/

        """
        if self._result is not None:
            return self._result
 
        _REFS = (
            "  Theory : Stewart (2008), Intro to Physical Oceanography, Ch. 10\n"
            "           Beal, L.M., Lecture 12, Univ. of Miami\n"
            "           https://beal-agulhas.earth.miami.edu/teaching/courses/lecture-twelve/"
        )
 
        if self.mode == 'surface':
            if verbose:
                print("GeostrophicVelocity [surface mode]\n"
                      "  ug = -(g/f) dη/dy,  vg = (g/f) dη/dx\n"
                      "  Source: SSH/ADT from satellite altimetry\n"
                      + _REFS)
            self._result = self._surface(self._sf_adt)
 
        elif self.mode == 'baroclinic':
            if verbose:
                print("GeostrophicVelocity [baroclinic mode]\n"
                      "  ug = -(1/f) dΔD/dy,  vg = (1/f) dΔD/dx\n"
                      "  Source: dynamic height anomaly (https://www.teos-10.org/pubs/gsw/html/gsw_geo_strf_dyn_height.html)\n"
                      + _REFS)
            self._result = self._baroclinic(self._sf_deltaD)
 
        else:
            if verbose:
                print("GeostrophicVelocity [combined mode]\n"
                      "  ug_absolute = ug_baroclinic(ΔD(T,S)) + ug_surface(SSH)\n"
                      "  ug_absolute = -(1/f) dΔD/dy - (g/f) dη/dy,\n"
                      "  vg_absolute =  (1/f) dΔD/dx + (g/f) dη/dx\n"
                      "  \n"
                      "  surface (p=0)                  : surface geostrophic substituted\n"
                      "  below dyn. height ref. level   : masked as NaN\n"
                      "  \n"
                      "  Source:    - dynamic height anomaly (https://www.teos-10.org/pubs/gsw/html/gsw_geo_strf_dyn_height.html)\n"
                      "             - SSH/ADT from satellite altimetry\n"
                      + _REFS)
            self._result = self._combined()
 
        return self._result

 
    # ------------------------------------------------------------------
    # Convenience accessors (needed by GradientWindVelocity)
    # ------------------------------------------------------------------
 
    @property
    def streamfunc(self) -> StreamFunction:
        """
        StreamFunction, used by GradientWindVelocity to access curvature and orientation.

        surface / baroclinic mode: the ADT or ΔD stream function.

        combined mode: a single full-depth geopotential stream function

            Φ(z) = g·η + ΔD(z) - ΔD(z_shallowest)        (m² s⁻²)

        whose gradient is the absolute geostrophic velocity at every level:

            ∂Φ/∂x = f·vg,   ∂Φ/∂y = -f·ug.

        It is built from the gradients of the combined velocities rather
        than by differentiating Φ, so it inherits the surface substitution,
        gap-filling and CTD mask of ``_combined`` exactly, and `curvature`
        is consistent with (ug, vg) throughout the water column.
        """
        if self.mode != 'combined':
            return self._sf_adt if self._sf_adt is not None else self._sf_deltaD

        if self._sf_combined is None:
            geo  = self.compute(verbose=False)
            ug, vg = geo['ug'], geo['vg']
            fcor = _broadcast_fcor(ug[self.lat_name], ug)
            dPhidx = ( fcor * vg).transpose(*ug.dims)
            dPhidy = (-fcor * ug).transpose(*ug.dims)
            self._sf_combined = StreamFunction.from_gradients(
                dPhidx, dPhidy, self.grid, field=self._combined_field())
        return self._sf_combined

    def _combined_field(self) -> xr.DataArray:
        """
        Φ = g·η + ΔD - ΔD(shallowest valid level), with g·η at the surface.
        Informational: derivatives of the combined StreamFunction come from
        the velocities, not from differentiating this field.
        """
        deltaD = self._sf_deltaD.field
        vert_dim = next((d for d in ('pressure', 'depth') if d in deltaD.dims), None)
        adt  = self._sf_adt.field
        g    = _broadcast_gravity(adt[self.lat_name], adt)
        geta = (g * adt).broadcast_like(deltaD)
        Phi  = geta + deltaD - deltaD.bfill(vert_dim).isel({vert_dim: 0}, drop=True)
        Phi  = xr.where(deltaD[vert_dim] == 0, geta, Phi).transpose(*deltaD.dims)
        Phi.name = 'Phi'
        Phi.attrs.update(units='m2 s-2',
                         long_name='geopotential streamfunction (g*adt + deltaD rel. to surface)')
        return Phi

    @property
    def fcor(self) -> xr.DataArray:
        """Coriolis parameter broadcast to the primary field's grid."""
        lat = self.streamfunc.field[self.lat_name]
        return _broadcast_fcor(lat, self.streamfunc.field)
 
    @property
    def curvature(self) -> xr.DataArray:
        """Streamline curvature κ (m⁻¹) from the primary stream function."""
        return self.streamfunc.curvature
 
    # ------------------------------------------------------------------
    # Internal computation modes
    # ------------------------------------------------------------------
    def _surface(self, sf: StreamFunction) -> xr.Dataset:
        """u = -(g/f) ∂η/∂y,  v = (g/f) ∂η/∂x"""
        lat  = sf.field[self.lat_name]
        fcor = _broadcast_fcor(lat, sf.field)
        g    = _broadcast_gravity(lat, sf.field)
        ug   = -(g / fcor) * sf.dfdy
        vg   =  (g / fcor) * sf.dfdx
        return self._package(ug, vg)
 
    def _baroclinic(self, sf: StreamFunction) -> xr.Dataset:
        """u = -(1/f) ∂ΔD/∂y,  v = (1/f) ∂ΔD/∂x  (baroclinic shear)."""
        lat  = sf.field[self.lat_name]
        fcor = _broadcast_fcor(lat, sf.field)
        ug   = -(1 / fcor) * sf.dfdy
        vg   =  (1 / fcor) * sf.dfdx
        return self._package(ug, vg)
     
    # def _surface(self) -> xr.Dataset:
    #     """u = -(g/f) ∂η/∂y,  v = (g/f) ∂η/∂x"""
    #     sf   = self._sf_adt
    #     lat  = sf.field[self.lat_name]
    #     fcor = _broadcast_fcor(lat, sf.field)
    #     g    = _broadcast_gravity(lat, sf.field)
 
    #     ug = -(g / fcor) * sf.dfdy
    #     vg =  (g / fcor) * sf.dfdx
    #     return self._package(ug, vg)
 
    # def _baroclinic(self) -> xr.Dataset:
    #     """u = -(1/f) ∂ΔD/∂y,  v = (1/f) ∂ΔD/∂x  (no surface reference)."""
    #     sf   = self._sf_deltaD
    #     lat  = sf.field[self.lat_name]
    #     fcor = _broadcast_fcor(lat, sf.field)
 
    #     ug = -(1 / fcor) * sf.dfdy
    #     vg =  (1 / fcor) * sf.dfdx
    #     return self._package(ug, vg)
 
    def _combined(self) -> xr.Dataset:
        """
        Barotropic + baroclinic shear where CTD coverage exists.
 
        Three zones (in order of priority):
          1. pressure=0 (surface):            surface geostrophic velocity (satellite).
          2. CTD-valid levels:                barotropic + baroclinic shear.
          3. Outside CTD / below ref. level:  NaN
        """

        dims = self._sf_deltaD.field.dims
        vert_dim = next((d for d in ('pressure', 'depth') if d in dims), None)
        if vert_dim is None:
            raise ValueError("deltaD must have a 'pressure' or 'depth' dimension")
        
        surf_ds = self._surface(self._sf_adt)
        baroc_ds   = self._baroclinic(self._sf_deltaD)
        ug_bc, vg_bc = baroc_ds['ug'], baroc_ds['vg']

        # broadcast surface field to the full 3-D grid
        ug_ref = surf_ds['ug'].broadcast_like(ug_bc)
        vg_ref = surf_ds['vg'].broadcast_like(vg_bc)

        # shallowest valid velocity along the vertical per profile
        def _rel_to_shallowest(v):
            return v - v.bfill(vert_dim).isel({vert_dim: 0}, drop=True)

        # reference velocity field to p_ref=0: v_bc = v(z) - v(0)
        ug_rel = _rel_to_shallowest(ug_bc)
        vg_rel = _rel_to_shallowest(vg_bc)
        ug_abs = ug_ref + ug_rel
        vg_abs = vg_ref + vg_rel

        # fill NaN surface values with satellite velocity there
        gap_u = ug_bc.isnull() & ug_bc.bfill(vert_dim).notnull()
        gap_v = vg_bc.isnull() & vg_bc.bfill(vert_dim).notnull()
        ug_abs = xr.where(gap_u, ug_ref, ug_abs).transpose(*ug_bc.dims)
        vg_abs = xr.where(gap_v, vg_ref, vg_abs).transpose(*vg_bc.dims)

        # combine only where baroclinic is valid; elsewhere NaN
        ctd_valid = (np.isfinite(ug_bc) & np.isfinite(vg_bc)) | gap_u | gap_v
        ug_abs  = xr.where(ctd_valid, ug_abs, np.nan)
        vg_abs  = xr.where(ctd_valid, vg_abs, np.nan)

        # surface level: always use satellite regardless of CTD coverage
        at_surface = self._sf_deltaD.field[vert_dim] == 0
        ug_abs   = xr.where(at_surface, ug_ref, ug_abs).transpose(*ug_bc.dims)
        vg_abs   = xr.where(at_surface, vg_ref, vg_abs).transpose(*vg_bc.dims)

        # deepest valid velocity per profile (assumes vertical sorted surface-first)
        def _rel_to_deepest(v):
            return v - v.ffill(vert_dim).isel({vert_dim: -1}, drop=True)

        # strong at surface, ~0 at deepest valid level
        ug_bc_deep = _rel_to_deepest(ug_bc)
        vg_bc_deep = _rel_to_deepest(vg_bc)
        ug_bt = ug_abs - ug_bc_deep.bfill(vert_dim)
        vg_bt = vg_abs - vg_bc_deep.bfill(vert_dim)

        return xr.Dataset({
            'ug': ug_abs, 'vg': vg_abs,
            'ugbc': ug_bc_deep, 'vgbc': vg_bc_deep,
            'ugbt': ug_bt, 'vgbt': vg_bt,
            })
        # return self._package(ug_abs, vg_abs)
 
    @staticmethod
    def _package(ug: xr.DataArray, vg: xr.DataArray) -> xr.Dataset:
        if isinstance(ug, xr.Dataset):
            ug = ug[list(ug.data_vars)[0]]
        if isinstance(vg, xr.Dataset):
            vg = vg[list(vg.data_vars)[0]]
        return xr.Dataset({'ug': ug, 'vg': vg})
 
 
# ---------------------------------------------------------------------------
# GradientWindVelocity
# ---------------------------------------------------------------------------
 
class GradientWindVelocity:
    """
    Gradient wind correction on top of geostrophic velocity.
 
    Accepts the same ``adt`` / ``deltaD`` inputs as GeostrophicVelocity
    and constructs it internally, so you never need to instantiate
    GeostrophicVelocity separately unless you want its output too.
 
    Alternatively, pass an already-constructed GeostrophicVelocity via
    the ``geostrophic`` keyword to avoid recomputation.
 
    The gradient wind equation (Holton 2004):
 
        Vgw = -fR/2 ± sqrt(f²R²/4 + fRVg)
 
    Sign classification:
        NH cyclonic     (Rcurv < 0, f > 0):  use minus
        NH anticyclonic (Rcurv > 0, f > 0):  use plus
        SH cyclonic     (Rcurv < 0, f < 0):  use plus
        SH anticyclonic (Rcurv > 0, f < 0):  use minus
 
    Falls back to geostrophic speed where Rcurv = 0 or the discriminant
    is negative (imaginary root — rare, occurs in very tight anticyclones).
 
    Parameters
    ----------
    grid : Grid
        Shared Grid instance.
    adt : xr.DataArray, optional
    deltaD : xr.DataArray, optional
    geostrophic : GeostrophicVelocity, optional
        Pass a pre-computed GeostrophicVelocity to skip its construction.
        If given, adt/deltaD are ignored.
    lat_name, lon_name : str
    smooth : None | str | dict
        Forwarded to GeostrophicVelocity / StreamFunction.
    """
 
    def __init__(self, grid, *, adt: xr.DataArray = None,
                 deltaD: xr.DataArray = None,
                 geostrophic: GeostrophicVelocity = None,
                 lat_name: str = 'latitude',
                 lon_name: str = 'longitude',
                 smooth=None):
 
        if geostrophic is not None:
            self.geostrophic = geostrophic
        elif adt is not None or deltaD is not None:
            self.geostrophic = GeostrophicVelocity(
                grid, adt=adt, deltaD=deltaD,
                lat_name=lat_name, lon_name=lon_name,
                smooth=smooth,
            )
        else:
            raise ValueError(
                "Provide 'adt', 'deltaD', or a pre-built 'geostrophic' instance.")
 
        self._result = None
 
    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------ 
    def compute(self, verbose=True) -> xr.Dataset:
        """
        Compute gradient wind velocities.
 
        Returns
        -------
        xr.Dataset
            Variables: ugw, vgw, Vgw, uagw, vagw, kappa  (m s⁻¹ / m⁻¹).
        """
        if self._result is not None:
            return self._result
        
        _REFS = (
            "  Theory : Holton (2004), An Introduction to Dynamic Meteorology, Ch. 3.2\n"
            "  V = -(f/R)/2 ± ((f^2/R^2)/4 + f*R*Vg)^(1/2)\n"
        )
        
        if self.geostrophic.mode == 'surface' and verbose:
            print("GradientWindVelocity [surface mode]\n"
                    "  Source: SSH/ADT from satellite altimetry\n"
                    + _REFS)
        if self.geostrophic.mode == 'baroclinic' and verbose:
            print("GradientWindVelocity [baroclinic mode]\n"
                    "  Source: dynamic height anomaly (https://www.teos-10.org/pubs/gsw/html/gsw_geo_strf_dyn_height.html)\n"
                    + _REFS)
        if self.geostrophic.mode == 'combined' and verbose:
            print("GradientWindVelocity [combined mode]\n"
                    "  Source:    - dynamic height anomaly (https://www.teos-10.org/pubs/gsw/html/gsw_geo_strf_dyn_height.html)\n"
                    "             - SSH/ADT from satellite altimetry\n"
                    + _REFS)

        geo_ds = self.geostrophic.compute(verbose=verbose)
        Vg     = np.sqrt(geo_ds['ug']**2 + geo_ds['vg']**2) # geo_ds['Vg']
        kappa  = self.geostrophic.curvature
        fcor   = self.geostrophic.fcor
        # orient = self.geostrophic.streamfunc.orientation
        orient = np.arctan2(geo_ds['vg'], geo_ds['ug'])
 
        # radius of curvature — masked where κ = 0
        Rcurv = (1.0 / kappa).where(kappa != 0)
 
        # gradient wind discriminant
        discriminant = (fcor**2 * Rcurv**2) / 4 + fcor * Rcurv * Vg
        root         = np.sqrt(discriminant.where(discriminant >= 0))
        half_fR      = -(fcor * Rcurv) / 2
 
        NH      = fcor >= 0
        SH      = fcor <  0
        cyc     = Rcurv <= 0
        anticyc = Rcurv >  0
        fallback = (~np.isfinite(kappa)) | (kappa == 0) | (discriminant < 0)
 
        Vgw = xr.where(fallback,      Vg,
              xr.where(NH & cyc,      half_fR - root,
              xr.where(NH & anticyc,  half_fR + root,
              xr.where(SH & cyc,      half_fR + root,
              xr.where(SH & anticyc,  half_fR - root,
                                      Vg)))))
 
        # project onto Cartesian components using the flow orientation
        # ugw  = -Vgw * np.sin(orient)
        # vgw  =  Vgw * np.cos(orient)
        ugw = Vgw * np.cos(orient)
        vgw = Vgw * np.sin(orient)
        uagw = ugw - geo_ds['ug']
        vagw = vgw - geo_ds['vg']
 
        # Vgw.name = 'Vgw'; ugw.name  = 'ugw'; vgw.name  = 'vgw'
        # uagw.name = 'uagw'; vagw.name = 'vagw'; kappa.name = 'kappa'
 
        self._result = xr.Dataset({
            'ugw': ugw, 'vgw': vgw,
            'uagw': uagw, 'vagw': vagw,
            'kappa': kappa,
        })
        return self._result
 
# ---------------------------------------------------------------------------
# Vertical velocity from the gradient wind
# ---------------------------------------------------------------------------
 
def w_from_gradientwind(grid, gw_vel, vdim='depth', bc='surface', z_pos='up'):
    """
    Vertical velocity from the continuity equation applied to the
    gradient wind velocity (incompressible flow):
 
        dw/dz = -(du/dx + dv/dy)  =>  w(z) = w(z_ref) - int_{z_ref}^{z} div dz'
 
    The horizontal divergence uses Grid.divergence, so the
    spherical curvature term -v*tan(phi)/R is included.
 
    Parameters
    ----------
    grid : Grid
    gw_vel : xr.Dataset
        Gradient wind components ugw, vgw (m/s).
    vdim : str
        Name of the vertical dimension (default 'depth').
    bc : 'surface' | 'bottom'
        Level where w = 0.  'surface' integrates downwards from the
        shallowest level, 'bottom' upwards from the deepest level.
    z_pos: 'down' | 'up'
        Sign convention of the vertical coordinate values. 
        'up' means depth = 0, -5, -10, ...
    mask_topo : xr.DataArray of bool, optional
        True where cells are invalid (seafloor/land).
    
    Returns
    -------
    xr.DataArray
        w in m/s
 
    Notes
    -----
    * w is 0 at the first (surface) or last (bottom) level of the grid.  If
      the shallowest level is not at 0 m, w there is set to 0 rather than
      the true surface value.
    """

    if bc not in ('surface', 'bottom'):
        raise ValueError("bc must be 'surface' or 'bottom'")
    if z_pos not in ('down', 'up'):
        raise ValueError("z_pos must be 'down' or 'up'")

    # aooky continuity equation
    ugw, vgw = gw_vel['ugw'], gw_vel['vgw'] 
    div   = grid.divergence(ugw, vgw).fillna(0.0)
 
    # order the column so the reference level (w = 0) comes first.
    ascending = (bc == 'surface') == (z_pos == 'down')
    div = div.sortby(vdim, ascending=ascending)
    sign = 1.0 if z_pos == 'down' else -1.0
    w = sign * div.cumulative_integrate(vdim)

    # order dimensions and fill topography with 0
    w = w.sel({vdim: ugw[vdim].values}).transpose(*ugw.dims)
    
    w.name = 'wgw'
    w.attrs.update(long_name='vertical velocity from gradient wind',
                   units='m s-1', positive='up', reference_level=bc)
    
    return w

def ageostrophic_velocity_from_omega(grid, w, mParams, Qvector, boundary='surface', iParams=None):
    """
    Diagnose the horizontal ageostrophic wind (u_ag, v_ag) by integrating
    the vertical-shear relations of Hoskins et al. (1978), eq. (5):

        du_ag/dz = (N^2 dw/dx - 2 Qx) / f^2
        dv_ag/dz = (N^2 dw/dy - 2 Qy) / f^2

    The shear does not determine the depth-independent (barotropic) part; `boundary` selects it:

    - 'bottom': u_ag = 0 at the bottom of each column (integration from the bottom up). Consistent
      with continuity only for dw/dz = 0 at the bottom, not for w = 0 or the kinematic condition;
    - 'surface': u_ag = 0 at the surface;
    - 'zero_mean': zero depth mean over the water column. With w = 0 at surface and bottom this is
      the choice consistent with continuity, du/dx + dv/dy + dw/dz = 0 at every depth;
    - 'poisson': zero-mean shear part u_bc plus a depth-mean potential flow u_mean = grad(phi)
      chosen so that continuity holds on average over each water column:
          laplacian(phi) = - < div(u_bc) + dw/dz >_z        (phi = 0 at the lateral boundaries)
      This includes a non-zero bottom vertical velocity (through dw/dz) and removes the column-mean
      continuity error of the shear (e.g. from f0 in the shear relation vs f(lat) in the omega
      equation).

    Parameters
    ----------
    w : xr.DataArray
        Vertical velocity from the omega equation, dims (time, depth, latitude, longitude);
        NaN outside the water column.
    grid : Grid
        Configured Grid object
    mParams : dict
        Physical parameters: {'N2': <depth profile>, 'f0': <scalar/profile>}.
    Qvector : xr.Dataset with 'Qx', 'Qy'.
    boundary : {'bottom', 'surface', 'zero_mean', 'poisson'}
    iParams : dict, optional, iteration parameters of the Poisson inversion (xinvert).
    """

    N2, f0 = mParams['N2'], mParams['f0']
    if boundary in ('zero_mean', 'poisson'):
        # f(lat), as in the omega equation solved on the sphere (xinvert, coords='lat-lon'), so that
        # div(du/dz) = -d2w/dz2 holds; the original options keep the constant f0
        f0 = 2 * 7.2921e-5 * np.sin(np.deg2rad(w.latitude))

    dwdx, dwdy = grid.gradient(w, dims=['X', 'Y'])
    dudz = (N2 * dwdx - 2 * Qvector.Qx) / f0**2
    dvdz = (N2 * dwdy - 2 * Qvector.Qy) / f0**2

    dudz_f = dudz.fillna(0.0)
    dvdz_f = dvdz.fillna(0.0)

    if boundary == 'bottom':
        uag = dudz_f.sortby('depth').cumulative_integrate('depth').sortby('depth', ascending=False)
        vag = dvdz_f.sortby('depth').cumulative_integrate('depth').sortby('depth', ascending=False)
    elif boundary in ('surface', 'zero_mean', 'poisson'):
        uag = dudz_f.cumulative_integrate('depth')   # depth already surface-first (0 ... -4150)
        vag = dvdz_f.cumulative_integrate('depth')
    else:
        raise ValueError(f"unknown boundary option: {boundary!r}")

    if boundary in ('zero_mean', 'poisson'):
        # water column: where w is defined, plus the surface level (w = 0 boundary, NaN in w)
        wet = w.notnull()
        surface = w.depth == w.depth.max()
        wet = wet | (surface & wet.shift(depth=-1, fill_value=False))
        dz = float(abs(w.depth.diff('depth')).median())
        D = wet.sum('depth') * dz                                   # column thickness (m)
        uag = uag - uag.where(wet).mean('depth')
        vag = vag - vag.where(wet).mean('depth')

        if boundary == 'poisson':
            from xinvert import invert_Poisson
            # column-mean continuity error of the baroclinic part (w = 0 at the surface level)
            w0 = w.where(~(surface & wet), 0.0)
            dudx, _ = grid.gradient(uag, dims=['X', 'Y'])
            _, dvdy = grid.gradient(vag, dims=['X', 'Y'])
            err = (dudx + dvdy + w0.differentiate('depth')).where(wet).mean('depth')
            F = (-err).where(D > 0).transpose('time', 'latitude', 'longitude')
            iP = {'BCs': ['fixed', 'fixed'], 'mxLoop': 5000, 'tolerance': 1e-9}
            iP.update(iParams or {})
            phi = invert_Poisson(F, dims=['latitude', 'longitude'], coords='lat-lon', iParams=iP)
            dphidx, dphidy = grid.gradient(phi, dims=['X', 'Y'])
            uag = uag + dphidx.where(D > 0)
            vag = vag + dphidy.where(D > 0)

        uag, vag = uag.where(wet), vag.where(wet)

    return xr.Dataset({"uag": uag, "vag": vag})

def decompose_vel_wrt_ssh(grid, ssh, vel, variables=('adt', 'u', 'v'), min_grad=1e-8):

    """
    Decompose a velocity field into components along and across SSH contours.

    The SSH gradient is perpendicular to SSH contours, so it defines a local
    frame at each grid point without tracing contours:

        n = grad(eta) / |grad(eta)|          across-contour unit vector
        t = sign(f) * (k x n)                along-contour unit vector
          = sign(f) * (-n_y, n_x)

    Velocity is projected onto this frame:

        u_across = u.n = u*n_x + v*n_y
        u_along  = u.t = u*t_x + v*t_y
    """
    
    eta = ssh[variables[0]] if isinstance(ssh, xr.Dataset) else ssh
    u, v = vel[variables[1]], vel[variables[2]]
    
    detadx, detady = grid.gradient(eta, ["X", "Y"])
    
    mag = np.hypot(detadx, detady)
    mag = mag.where(mag > min_grad)          # mask flat regions

    # unit vectors along-contour (tangent) and across-contour (normal)
    nx, ny = detadx / mag, detady / mag
    tx, ty = -ny, nx    
    # flip in the Southern Hemisphere
    sign = np.sign(ssh.latitude)
    tx, ty = sign * tx, sign * ty

    u_along  = u * tx + v * ty
    v_across = u * nx + v * ny

    data_vars = {'%s_along' %variables[1]: u_along, '%s_across' %variables[2]: v_across}
    ds = xr.Dataset(data_vars)
    
    return ds#, (tx, ty), (nx, ny)

def dyn_hght_anomaly(
    ds,
    variables=('CT', 'SA', 'p'),
    coordinates=('longitude', 'latitude', 'pressure'),
    p_ref='deepest_common',
):
    """
    p_ref modes
    -----------
    - numeric: single fixed reference pressure for all profiles
    - None: use the deepest pressure common to ALL profiles (the deepest
      level where every profile is still finite).
    - 'deepest_profile': use each profile's OWN deepest pressure as
      its individual reference level. 
    """
    CT = ds[variables[0]]
    SA = ds[variables[1]]
    p_name = variables[2] if variables[2] in ds else coordinates[2]
    if p_name not in ds:
        raise KeyError(
            f"Pressure not found as variable '{variables[2]}' "
            f"or coordinate '{coordinates[2]}'."
        )
    p = ds[p_name]

    # the DIMENSION carrying pressure levels is not always the same string
    # as the pressure VARIABLE name (e.g. variable 'p' along dimension 'pressure')
    p_dim = coordinates[2]
    if p_dim not in SA.dims:
        p_dim = [d for d in SA.dims if d in p.dims][0]

    profile_dim = [d for d in SA.dims if d != p_dim][0]

    finite_mask = np.isfinite(SA) & np.isfinite(CT)

    # Deepest pressure common to all profiles
    all_finite = finite_mask.all(dim=profile_dim)
    deepest_common = ds[p_name].where(all_finite).max()

    if isinstance(p_ref, str) and p_ref == 'deepest_common':
        p_ref = float(deepest_common.values)
        print(f"p_ref = {p_ref} dbar using deepest common pressure")
    elif isinstance(p_ref, str) and p_ref == 'deepest_profile':
        print(f"p_ref takes in each profile the deepest pressure available")
    else:
        p_ref = float(p_ref)
        if p_ref <= deepest_common.values:
            print(f"p_ref = {p_ref} <= deepest common pressure = {deepest_common.values}: \u2713")
        else:
            print(f"Consider setting p_ref to value < {deepest_common.values}")

    if p.ndim == 1:
        p = p.broadcast_like(SA)

    lat = ds[coordinates[1]]
    if 'time' in p.dims:
        g = grav(lat, p.isel(time=0).drop_vars('time'))
    else:
        g = grav(lat, p)
    g.name = 'g'

    axis = SA.get_axis_num(p_dim)

    if isinstance(p_ref, float):

        dim_names = SA.dims
        if ('time' in dim_names) & ('pressure' in dim_names) & ('latitude' in dim_names) & ('longitude' in dim_names):
            SA_chunked = SA.chunk({"time": 1, "pressure": -1, "latitude": "auto", "longitude": "auto"})
            CT_chunked = CT.chunk({"time": 1, "pressure": -1, "latitude": "auto", "longitude": "auto"})
            p_chunked = p.chunk({"time": 1, "pressure": -1, "latitude": "auto", "longitude": "auto"})

            chunk_bytes = np.prod([c[0] for c in SA_chunked.chunks]) * SA.dtype.itemsize
            print(f"Chunk size (~128MB): {chunk_bytes / 1e6:.1f} MB")

            def _persist(*arrays):
                try:
                    client = get_client()
                    return [client.persist(a) for a in arrays]
                except ValueError:
                    return list(arrays)

            SA, CT, p = _persist(SA_chunked, CT_chunked, p_chunked)

        deltaD = xr.apply_ufunc(
            geo_strf_dyn_height, SA, CT, p, p_ref, kwargs={"axis": axis},
            input_core_dims=[["pressure"], ["pressure"], ["pressure"], []],
            output_core_dims=[["pressure"]],
            dask="parallelized",
            output_dtypes=[SA.dtype],
        )
        deltaD = deltaD.compute()

        # single shared p_ref: one vectorized call, as before
        # deltaD = xr.DataArray(
        #     geo_strf_dyn_height(SA, CT, p, p_ref, axis=axis),
        #     dims=SA.dims, coords=SA.coords,
        # )
    else:
        # per-profile p_ref: loop over profiles
        deepest_per_profile = ds[p_name].where(finite_mask).max(dim=p_dim)
        print(f"p_ref = {deepest_per_profile.mean().values:.1f} dbar on average, using deepest pressure of profile")

        deltaD_data = np.full(SA.shape, np.nan)

        for i in range(ds.sizes[profile_dim]):
            sel = {profile_dim: i}
            this_p_ref = deepest_per_profile.isel(**sel).values
            if not np.isfinite(this_p_ref):
                continue  # fully-NaN profile, leave as NaN

            sa_i = SA.isel(**sel)
            ct_i = CT.isel(**sel)
            p_i = p.isel(**sel)
            axis_i = sa_i.get_axis_num(p_dim) if p_dim in sa_i.dims else 0

            dh_i = geo_strf_dyn_height(sa_i, ct_i, p_i, float(this_p_ref), axis=axis_i)

            idx = [slice(None)] * SA.ndim
            idx[SA.dims.index(profile_dim)] = i
            deltaD_data[tuple(idx)] = dh_i

        deltaD = xr.DataArray(deltaD_data, dims=SA.dims, coords=SA.coords)

    deltaD.name = 'deltaD'

    streamfunc = xr.merge([g, deltaD])
    streamfunc.attrs.clear()
    streamfunc = streamfunc.assign_coords(ds.coords).assign_attrs(ds.attrs)

    return streamfunc


# def streamfunction(ds, 
#     variables=('CT', 'SA', 'p'), 
#     coordinates=('longitude', 'latitude', 'pressure'), p_ref=1500):
    
#     CT = ds[variables[0]]
#     SA = ds[variables[1]]
#     p_name = variables[2] if variables[2] in ds else coordinates[2]
#     if p_name not in ds:
#         raise KeyError(
#             f"Pressure not found as variable '{variables[2]}' "
#             f"or coordinate '{coordinates[2]}'.")
#     p = ds[p_name]

#     # Deepest pressure where all stations are still finite
#     try:
#         all_finite = np.isfinite(ds[variables[0]]).all(dim='profile')
#         deepest_common = ds[p_name].where(all_finite).max()
#         print(f"Deepest common pressure: {deepest_common.values} dbar")
#         if p_ref <= deepest_common.values:
#             print(f"p_ref <= {deepest_common.values}: " + u"\u2713")
#         else:
#             print(f'Consider setting p_ref to value < {deepest_common.values}')
#     except ValueError:
#         pass

#     if p.ndim == 1:
#         p = p.broadcast_like(SA)
#     # if lat.ndim == 1:
#     lat = ds[coordinates[1]]#[:, np.newaxis]

#     if 'time' in p.dims:
#         g = grav(lat, p.isel(time=0).drop_vars('time'))
#     else:
#         g = grav(lat, p)
#     g.name = 'g'
    
#     axis = ds[variables[1]].get_axis_num(p_name)
#     # print('%s, axis number: %s' %(p_name, axis))
#     # deltaD = geo_strf_dyn_height(SA, CT, p, p_ref, axis=axis)
#     deltaD = xr.DataArray(
#         geo_strf_dyn_height(SA, CT, p, p_ref, axis=axis),
#         dims=SA.dims, coords=SA.coords,
#         )
#     deltaD.name = 'deltaD'

#     streamfunc = xr.merge([g, deltaD])
#     streamfunc.attrs.clear()
#     streamfunc = streamfunc.assign_coords(ds.coords).assign_attrs(ds.attrs)
#     variables = ['g', 'deltaD']
#     attrs = retrieve_attrs(variables)
#     for var in variables:
#         streamfunc[var] = streamfunc[var].assign_attrs(attrs[var])  
    
#     return streamfunc