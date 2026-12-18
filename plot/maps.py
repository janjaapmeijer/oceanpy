"""
Map axes.

    fig = plt.figure(figsize=(13, 6.5))
    ax = south_polar_axes(fig, 1, 2, 1, north=-30)        # circular south-polar stereographic map to 30°S
    ax.pcolormesh(lon, lat, field, transform=ccrs.PlateCarree())
"""
import numpy as np

__all__ = ['south_polar_axes']


def south_polar_axes(fig, nrows, ncols, index, north=-30, coastlines='50m', ylocs=(-70, -60, -50, -40, -30),
                     land=None):
    """Subplot (nrows, ncols, index) of fig as a circular South Polar Stereographic map from the pole to
    latitude `north`, with coastlines (Natural Earth resolution, None: none), latitude gridlines at ylocs and,
    if land is a colour, filled land. Returns the cartopy GeoAxes."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.path as mpath
    ax = fig.add_subplot(nrows, ncols, index, projection=ccrs.SouthPolarStereo())
    ax.set_extent([-180, 180, -90, north + 0.5], ccrs.PlateCarree())
    th = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(mpath.Path(np.c_[np.sin(th), np.cos(th)] * 0.5 + 0.5), transform=ax.transAxes)
    if land is not None:
        ax.add_feature(cfeature.LAND.with_scale(coastlines or '110m'), facecolor=land, zorder=2)
    if coastlines:
        ax.coastlines(resolution=coastlines, lw=0.4, zorder=3)
    ax.gridlines(lw=0.3, color='0.6', ylocs=list(ylocs))
    return ax
