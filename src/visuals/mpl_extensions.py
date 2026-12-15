
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, Normalize, BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import seaborn as sns
from typing import Union, Optional, Tuple

#c_orange = '#cc8400'
#c_oranges = ['#f3f0ee','#e9d5b3','#dfba77','#d69f3b','#cc8400']
#c_teal = '#006060'
#c_teals = ['#b2d8d8','#66b2b2','#008080','#006666','#004c4c']
#
#solid_line = dict(c='C0', lw=0.5, ls='-', alpha=0.8)
#dashed_line = dict(c='C0', lw=0.5, ls='--', alpha=0.8)
#gridlines = dict(color='C0', linewidth=0.75, linestyle='--', alpha=0.9)
#
#
#cmap_temp = sns.cubehelix_palette(start=1.3, rot=-1.5, gamma=0.8, hue=1.0,
#									light=0.8, dark=0.25, reverse=True, as_cmap=True)
#cmap_rad = sns.cubehelix_palette(start=1.5, rot=-0.8, gamma=0.9, hue=1.0,
#                                 light=1, dark=0, reverse=False, as_cmap=True)
#cmap_wind = sns.diverging_palette(130, 300, s=60, l=30, as_cmap=True)
#cmap_moist = sns.color_palette("mako_r", as_cmap=True)
#cmap_liquid = sns.cubehelix_palette(start=.5, rot=-.75, as_cmap=True)

class MinorSymLogLocator(mticker.Locator):
    """
    Locator for minor ticks on a symmetric log (symlog) axis.

    This locator dynamically finds minor tick positions based on the positions of
    major ticks for a symlog scaling. The placement is linear for values between
    -linthresh and linthresh, and logarithmic outside that range.

    Parameters
    ----------
    linthresh : float
        The threshold within which the axis is linear (centered at zero).
    nints : int, optional
        Number of intervals between major ticks (default is 10).

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from mpl_extensions import MinorSymLogLocator
    >>> fig, ax = plt.subplots()
    >>> ax.set_xscale('symlog', linthresh=1)
    >>> ax.xaxis.set_minor_locator(MinorSymLogLocator(linthresh=1, nints=10))
    >>> ax.plot(np.linspace(-100, 100, 100), np.linspace(-100, 100, 100))
    >>> plt.show()
    """
    
    def __init__(self, linthresh: float, nints: int = 10):
        """
        Initialize the MinorSymLogLocator.

        Parameters
        ----------
        linthresh : float
            The threshold within which the axis is linear (centered at zero).
        nints : int, optional
            Number of intervals between major ticks (default is 10).
        """
        self.linthresh = linthresh
        self.nintervals = nints

    def __call__(self) -> np.ndarray:
        """
        Return the locations of the minor ticks.

        Returns
        -------
        np.ndarray
            Array of minor tick locations.
        """
        # Return the locations of the ticks
        majorlocs = self.axis.get_majorticklocs()

        if len(majorlocs) == 1:
            return self.raise_if_exceeds(np.array([]))

        # add temporary major tick locs at either end of the current range
        # to fill in minor tick gaps
        dmlower = majorlocs[1] - majorlocs[0]    # major tick difference at lower end
        dmupper = majorlocs[-1] - majorlocs[-2]  # major tick difference at upper end

        # add temporary major tick location at the lower end
        if majorlocs[0] != 0. and ((majorlocs[0] != self.linthresh and dmlower > self.linthresh) or (dmlower == self.linthresh and majorlocs[0] < 0)):
            majorlocs = np.insert(majorlocs, 0, majorlocs[0]*10.)
        else:
            majorlocs = np.insert(majorlocs, 0, majorlocs[0]-self.linthresh)

        # add temporary major tick location at the upper end
        if majorlocs[-1] != 0. and ((np.abs(majorlocs[-1]) != self.linthresh and dmupper > self.linthresh) or (dmupper == self.linthresh and majorlocs[-1] > 0)):
            majorlocs = np.append(majorlocs, majorlocs[-1]*10.)
        else:
            majorlocs = np.append(majorlocs, majorlocs[-1]+self.linthresh)

        # iterate through minor locs
        minorlocs = []

        # handle the lowest part
        for i in range(1, len(majorlocs)):
            majorstep = majorlocs[i] - majorlocs[i-1]
            if abs(majorlocs[i-1] + majorstep/2) < self.linthresh:
                ndivs = self.nintervals
            else:
                ndivs = self.nintervals - 1.

            minorstep = majorstep / ndivs
            locs = np.arange(majorlocs[i-1], majorlocs[i], minorstep)[1:]
            minorlocs.extend(locs)

        return self.raise_if_exceeds(np.array(minorlocs))

    def tick_values(self, vmin: float, vmax: float) -> np.ndarray:
        """
        Not implemented for MinorSymLogLocator.

        Parameters
        ----------
        vmin : float
            Minimum value of the axis.
        vmax : float
            Maximum value of the axis.

        Raises
        ------
        NotImplementedError
            Always raised, as this method is not implemented.
        """
        raise NotImplementedError('Cannot get tick locations for a '
                          '%s type.' % type(self))


def clipped_cmap(
    cmap: Union[str, LinearSegmentedColormap],
    levels: Optional[Union[int, np.ndarray]] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cbar_vmin: Optional[float] = None,
    cbar_vmax: Optional[float] = None
    ) -> Tuple[LinearSegmentedColormap, Union[Normalize, BoundaryNorm]]:
    """
    Create a colormap clipped to a specified range while preserving intensity spacing.

    Supports both continuous and discrete (level-based) colormaps. Useful for focusing
    color mapping on a subset of the data range, e.g., for colorbars that do not span
    the full data range.

    Parameters
    ----------
    cmap : matplotlib.colors.Colormap or str
        The original colormap (e.g., plt.cm.coolwarm or 'coolwarm').
    levels : int or array-like, optional
        Number of discrete levels (if int) or explicit level boundaries (if array-like).
        If not specified, creates a continuous colormap.
    vmin : float, optional
        The full data range minimum value (original range of data).
    vmax : float, optional
        The full data range maximum value (original range of data).
    cbar_vmin : float, optional
        The minimum value to display on the colormap. Defaults to vmin.
    cbar_vmax : float, optional
        The maximum value to display on the colormap. Defaults to vmax.

    Returns
    -------
    clipped_cmap : matplotlib.colors.LinearSegmentedColormap
        The clipped colormap.
    norm : matplotlib.colors.Normalize or matplotlib.colors.BoundaryNorm
        The normalization object for mapping data to the colormap.

    Raises
    ------
    ValueError
        If vmin or vmax are not specified and cannot be inferred from levels.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from mpl_extensions import clipped_cmap
    >>> cmap, norm = clipped_cmap('viridis', vmin=0, vmax=100, cbar_vmin=20, cbar_vmax=80)
    >>> plt.imshow(data, cmap=cmap, norm=norm)
    >>> plt.colorbar()
    """
    if levels is not None and not isinstance(levels, int):
        vmin = min(levels)
        vmax = max(levels)
    if vmin is None or vmax is None:
        raise ValueError("vmin and vmax must be specified unless levels is a range.")

    # Set default display range if not provided
    if cbar_vmin is None:
        cbar_vmin = vmin
    if cbar_vmax is None:
        cbar_vmax = vmax

    # Convert cmap to a Colormap object if it's a string
    if isinstance(cmap, str):
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap(cmap)

    # Get the colormap colors
    cmap_colors = cmap(np.linspace(0, 1, 256))

    # Calculate the start and end fractions of the colormap to retain
    start = (cbar_vmin - vmin) / (vmax - vmin)
    end = (cbar_vmax - vmin) / (vmax - vmin)
    #print(cbar_vmin, cbar_vmax, vmin, vmax, start, end)

    # Slice the colormap to the desired range
    clipped_cmap = LinearSegmentedColormap.from_list(
        f'clipped_{cmap.name}', cmap_colors[int(start * 256):int(end * 256)]
    )

    # Handle levels
    if levels is None:
        # Continuous colormap: use Normalize
        norm = Normalize(vmin=cbar_vmin, vmax=cbar_vmax)
    else:
        # Discrete colormap: create levels and use BoundaryNorm
        if isinstance(levels, int):
            levels = np.linspace(cbar_vmin, cbar_vmax, levels)
        else:
            interval = np.diff(levels)[0]
            levels = np.arange(cbar_vmin, cbar_vmax+1e-6, interval)

        norm = BoundaryNorm(levels, ncolors=clipped_cmap.N, clip=True)

    return clipped_cmap, norm


def add_cartopy_features(ax: "matplotlib.axes.Axes", gridlabels: bool = False, colour: str = '0.5'):
    """
    Add standard Cartopy features and optional grid labels to a map axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The Matplotlib Axes object to which features will be added.
    gridlabels : bool, optional
        If True, draw latitude and longitude grid labels on the map. Default is False.

    Returns
    -------
    None

    Notes
    -----
    Features added include ocean, land, lakes, coastlines, borders, and US states.
    Gridlines are always drawn, but labels are only shown if `gridlabels` is True.
    """
    ax.add_feature(cfeature.OCEAN, fc="azure", ec='none')
    ax.add_feature(cfeature.LAND, lw=1.0)
    ax.add_feature(cfeature.LAKES, fc="azure", ec='none', alpha=1.0, zorder=0)
    ax.add_feature(cfeature.COASTLINE, ec=colour, zorder=4)
    #ax.add_feature(cfeature.RIVERS)
    ax.add_feature(cfeature.BORDERS, ec=colour, ls=":")
    ax.add_feature(cfeature.STATES, ec=colour, ls=':', lw=0.5)
    ax.gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False, ls=':')
    if gridlabels:
        gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, ls=':')
        gl.xlabel_style = {'color':'0.25', 'fontsize':8}
        gl.ylabel_style = {'color':'0.25', 'fontsize':8}
        #gl.top_labels = False
        #gl.right_labels = False



# Cartopy projections for the US
ccrs_us_albers = ccrs.AlbersEqualArea(central_longitude=-96, central_latitude=37.5, 
                                        false_easting=0, false_northing=0, 
                                        standard_parallels=(29.5, 45.5))
ccrs_us_lambert = ccrs.LambertConformal(central_longitude=-96, central_latitude=39, 
                                        false_easting=0, false_northing=0, 
                                        standard_parallels=(33, 45))
ccrs_us_equidistant = ccrs.EquidistantConic(central_longitude=-96, central_latitude=39, 
                                        false_easting=0, false_northing=0, 
                                        standard_parallels=(33, 45))

    
    
