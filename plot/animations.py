#!/usr/bin/env python
# https://brushingupscience.com/2016/06/21/matplotlib-animations-the-easy-way/

'''
nc_animation makes an animation of a NetCDF file
'''


import os

from netCDF4 import Dataset
import matplotlib.pyplot as plt
from matplotlib import animation

from pandas import to_datetime

# from pylab import *
# from .colormaps import *
# from OpenEarthTools.plot.colormap_vaklodingen import *
# from mpl_toolkits.mplot3d import Axes3D

__all__ = ['play2d']

# class ncAnimation:
#     filename = ''
#     workdir = ''
#     anim = 0 #
#
#     self.anim = 0
#     self.x = 0
#     self.y = 0
#     self.z = 0)

def play2d(x, y, z=None, z2=None, u=None, v=None, time=None,
           interval=100, mask=None, anim_type=('pcolor',),
           cmap=plt.cm.jet, cmin=None, cmax=None, levels=None,
           figsize=(12, 6), save=False, savepath=False):

    fig, ax = plt.subplots(figsize=figsize)

    if 'pcolor' in anim_type:
        kw = dict(cmap=cmap, shading='auto')
        cax = ax.pcolormesh(x, y, z[0], **kw)
        fig.colorbar(cax, ax=ax)

    if 'contourf' in anim_type:
        kw = dict(cmap=cmap)
        cfax = ax.contourf(x, y, z[0], **kw)
        fig.colorbar(cfax, ax=ax)

    if 'contour' in anim_type:
        kw_ct = dict(levels=levels, colors='gray')
        ctax = ax.contour(x, y, z2[0], **kw_ct)
        ax.clabel(ctax)

    if 'quiver' in anim_type:
        qax = ax.quiver(x, y, u[0], v[0])

    def animate(i):

        ax.cla()
        if 'pcolor' in anim_type:
            cax = ax.pcolormesh(x, y, z[i], **kw)
            if cmin is None and cmax is None:
                cax.set_clim([z[i,].min(), z[i,].max()])
            else:
                cax.set_clim([cmin, cmax])

        if 'contourf' in anim_type:
            cfax = ax.contourf(x, y, z[i], **kw)

        if 'contour' in anim_type:
            ctax = ax.contour(x, y, z2[i], **kw_ct)
            ax.clabel(ctax)

        if 'quiver' in anim_type:
            qax = ax.quiver(x, y, u[i], v[i])

        try:
            title = ax.set_title(time[i].data.strftime("%B %d, %Y"))
        except AttributeError:
            title = ax.set_title(to_datetime(time[i]).strftime("%B %d, %Y"))
        if mask is not None:
            if mask[i]:
                plt.setp(title, color='r')

        return ax

    # call the animator.  blit=True means only re-draw the parts that have changed.
    anim = animation.FuncAnimation(fig, animate, frames=time.size, interval=interval, blit=False)  # , init_func=init

    def animation_save(path, filename, dpi):
        writer = animation.writers['ffmpeg'](fps=5)
        anim.save(os.path.join(path, filename + '.mp4'), writer=writer, dpi=dpi)

    if save:
        # path = input('Provide path to write the animation to: ')
        filename = input('Provide filename for animation: ')
        if not os.path.exists(savepath):
            os.makedirs(savepath)
        animation_save(savepath, filename, dpi=300)

    return anim


