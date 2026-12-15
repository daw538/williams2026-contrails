import matplotlib.pyplot as plt
import matplotlib.gridspec as gs
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import pandas as pd

# For interactive maps
import io, base64
#import folium
#from folium import plugins
#from folium.raster_layers import ImageOverlay
#import xyzservices.providers as xyz

# Custom modules
from cds_tools import era5
from contrails import open_contrails
import geodata as gd
from visuals import mpl_extensions as aesthetics


def plot_geolocated_image(image):
	"""
	Plot a geolocated image with geographic features and false color representation.

	This function takes an image with associated geospatial metadata and plots it using a geographic projection.
	It overlays geographic features such as coastlines, borders, and states, and applies a false color representation
	to the image data.

	Parameters
	----------
	image : dict
		A dictionary containing the image data and geospatial metadata. Required keys include:
		- 'col_min': Top-left Easting (meters).
		- 'col_size': Pixel width (meters).
		- 'row_min': Top-left Northing (meters).
		- 'row_size': Pixel height (meters, negative indicates top-down orientation).
		- 'projection_wkt': Well-Known Text (WKT) string defining the source coordinate reference system (CRS).
		- 'human_pixel_masks': A 3D array where the first two dimensions define the grid shape.
		- 'timestamp': The timestamp of the image in seconds since the epoch.

	Returns
	-------
	fig : matplotlib.figure.Figure
		The matplotlib figure object containing the plot.

	Notes
	-----
	This function uses the `cartopy` library for geographic plotting and `matplotlib` for visualization.
	Ensure both libraries are installed in your environment.

	The function calls `image_latlon` to convert pixel coordinates to latitude and longitude, and
	`false_color_image` to generate a false color representation of the image data.

	Examples
	--------
	>>> image = {
	...     'col_min': 500000,
	...     'col_size': 30,
	...     'row_min': 4000000,
	...     'row_size': -30,
	...     'projection_wkt': b'PROJCS[...]',
	...     'human_pixel_masks': np.zeros((256, 256, 1)),
	...     'timestamp': 1633046400
	... }
	>>> fig = plot_geolocated_image(image)
	"""
	geolocated_image = gd.geolocate(image, verbose=False)
	fc_image = open_contrails.false_color_image(image)
	lats = geolocated_image['grid'][..., 0]
	lons = geolocated_image['grid'][..., 1]

	fig, ax = plt.subplots(figsize=(4, 4), subplot_kw={'projection': ccrs.PlateCarree()})

	ax.add_feature(cfeature.OCEAN, fc="azure", ec='none')
	ax.add_feature(cfeature.LAND, lw=1.0)
	ax.add_feature(cfeature.COASTLINE, ec="0.25")
	ax.add_feature(cfeature.BORDERS, ec='0.25', ls=":")
	ax.add_feature(cfeature.STATES, ec='0.25', lw=0.5, ls=':')
	#ax.set_extent([lons.min(), lons.max(), lats.min(), lats.max()])
	gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, ls=':')
	gl.xlabel_style = {'color':'0.25', 'fontsize':8}
	gl.ylabel_style = {'color':'0.25', 'fontsize':8}

	ax.pcolormesh(lons, lats, np.zeros_like(lats), 
					color=fc_image.reshape(-1, 3), shading='auto', 
					transform=ccrs.PlateCarree(), alpha=1.0)

	contrail_mask = np.ma.masked_equal(image['human_pixel_masks'][:,:,0],0)
	plt.pcolormesh(lons, lats, contrail_mask, cmap='Greys', vmin=0, vmax=1,
					transform=ccrs.PlateCarree(), zorder=2)

	centre_lat = np.mean(lats)
	centre_lon = np.mean(lons)
	centre_lat_str = f'{abs(centre_lat):.1f}' + ('N' if centre_lat >= 0 else 'S')
	centre_lon_str = f'{abs(centre_lon):.1f}' + ('E' if centre_lon >= 0 else 'W')

	timestamp = pd.to_datetime(image['timestamp'], unit='s')
	formatted_time = timestamp.strftime('%d/%m/%Y %H:%M:%S')
	plt.title(f'{formatted_time}')#+'\n'+f'{centre_lat_str} {centre_lon_str}')
	plt.show()
	return fig, (centre_lat_str, centre_lon_str)









def plt_to_image_url(fig):
    """
    Convert a Matplotlib figure to a base64-encoded image URL.

    This function takes a Matplotlib figure object, saves it to an in-memory buffer 
    as a PNG image, and then encodes it as a base64 string for direct use in 
    web-based applications like Folium's ImageOverlay.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The Matplotlib figure to convert.

    Returns
    -------
    str
        A base64-encoded data URI (image/png) that can be used in HTML or web applications.
    
    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> ax.plot([0, 1], [0, 1])
    >>> image_url = plt_to_image_url(fig)
    >>> print(image_url[:30])  # Output: 'data:image/png;base64,iVBORw...'
    """
    buf = io.BytesIO()  # Create a bytes buffer
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, transparent=True)  # Save figure to buffer
    plt.close(fig)  # Close the figure to free memory
    
    encoded_image = base64.b64encode(buf.getvalue()).decode("utf-8")  # Encode image as base64
    return f"data:image/png;base64,{encoded_image}"  # Return data URL



def plot_interactive_map(image):
	
	# Find location of the image
	geolocated_image = gd.geolocate(image, verbose=False)
	lats = geolocated_image['grid'][..., 0]
	lons = geolocated_image['grid'][..., 1]
	bounds = [[np.min(lats), np.min(lons)], [np.max(lats), np.max(lons)]]
	# Process images
	fc_image = open_contrails.false_color_image(image)
	contrail_mask = np.ma.masked_equal(image['human_pixel_masks'][:,:,0],0)

	# Create false colour layer
	fig, ax = plt.subplots(figsize=(4, 4))
	fc_image = open_contrails.false_color_image(image)
	ax.imshow(fc_image[..., 0, :])
	ax.set_aspect(1)
	ax.set_axis_off()
	image_url_fc = plt_to_image_url(fig)

	# Create contrail mask layer
	fig, ax = plt.subplots(figsize=(4, 4))
	contrail_mask = np.ma.masked_equal(image['human_pixel_masks'][:,:,0],0)
	ax.imshow(contrail_mask, cmap='Greys_r')
	ax.set_aspect(1)
	ax.set_axis_off()
	image_url_mask = plt_to_image_url(fig)


	# Build map
	# Browse maps here: https://leaflet-extras.github.io/leaflet-providers/preview/
	xyz_stadia_api_key = 'e0e223ba-0cc3-4abc-b863-79e82937beff'
	tile_provider = xyz.Stadia.StamenToner
	tile_url = tile_provider.build_url() + f"?api_key={xyz_stadia_api_key}"

	# Base map
	f = folium.Figure(width=600, height=400)
	m = folium.Map(location=[np.mean(lats), np.mean(lons)],
					zoom_start=6, control_scale=True).add_to(f)
	minimap = plugins.MiniMap(toggle_display=True, height=75, width=75)
	m.add_child(minimap)

	# Add custom layer
	folium.TileLayer(
		tiles=tile_url,
		attr=tile_provider.attribution,
		name="Stamen Toner"  # Shorter name in layer control
	).add_to(m)

	# Add satellite image
	layer1 = ImageOverlay(
		name="False-colour Satellite",
		image=image_url_fc,
		bounds=bounds,
		opacity=0.6,  # Adjust transparency
		interactive=True,
		cross_origin=False
	)
	layer1.add_to(m)

	# Add tagged contrails
	layer2 = ImageOverlay(
		name="Tagged contrails",
		image=image_url_mask,
		bounds=bounds,
		opacity=0.6,  # Adjust transparency
		interactive=True,
		cross_origin=False
	)
	layer2.add_to(m)

	# Add layer controls
	#m.fit_bounds(map.get_bounds(), padding=(30, 30))
	folium.LayerControl().add_to(m)

	#m.save("index.html")
	return m



def plot_tagged_comparison(geodata):
	n_instances = geodata['human_individual_instance_masks'].shape[0]
	n_markers = geodata['human_individual_instance_masks'].shape[-1]

	bound_pad = 0.25
	bounds = np.array([geodata['grid'][...,1].min()-bound_pad,
			  geodata['grid'][...,1].max()+bound_pad,
			  geodata['grid'][...,0].min()-bound_pad,
			  geodata['grid'][...,0].max()+bound_pad])

	fig = plt.figure(figsize=(4, 1.5))
	axs = gs.GridSpec(1, 2, figure=fig)
	ax1 = fig.add_subplot(axs[0])
	ax2 = fig.add_subplot(axs[1], projection=ccrs.PlateCarree())

	# SUBPLOT 1: False colour image (x-y coordinates)
	false_color_images = open_contrails.false_color_image(geodata)
	ax1.imshow(false_color_images[..., 0, :], alpha=0.5)
	for marker in range(n_markers):				# Individual contrail lines
		for line in geodata['individual_instance_lines'][marker,...]:
			ax1.plot(line[:,0], line[:,1], c='0.5', alpha=0.5, marker='o', mfc='0.6', ls='-', ms=3)

	for line in geodata['instance_lines']:		# Clustered contrail lines
			ax1.plot(line[:,0], line[:,1], c='C0', marker='o', ls='-', lw=0.75, ms=2)

	ax1.set_aspect(1)
	ax1.set_xlim(0,256)
	ax1.set_ylim(256,0)


	# SUBPLOT 2: Geographic projection (lat-lon coordinates)
	stacked_instances = np.sum(geodata['human_individual_instance_masks'], axis=(0,-1))
	ax2.pcolormesh(geodata['grid'][...,1], geodata['grid'][...,0], stacked_instances.squeeze(),
							cmap='cubehelix_r', vmin=0, vmax=n_instances, transform=ccrs.PlateCarree())
	for line in geodata['instance_lines_latlon']:
			ax2.plot(line[:,1], line[:,0], c='C0', marker='o', ls='-', lw=0.5, ms=2, transform=ccrs.PlateCarree())

	aesthetics.add_cartopy_features(ax2)
	gl = ax2.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, ls=':')
	gl.xlabel_style = {'color':'0.25', 'fontsize':8}
	gl.ylabel_style = {'color':'0.25', 'fontsize':8}
	ax2.set_extent(bounds, crs=ccrs.PlateCarree())

	plt.show()



def plot_contrail_climate_extraction(geotagged_data,
		matched_climate_ds,
		extracted_climate,
		contrail_limits,
		contrail_dist_bounds,
		layout: str,
		bound_pad: float = 0.25		
	):
	"""
    Plot a multi-panel figure showing contrail, climate, and cross-section data.

    Parameters
    ----------
    geotagged_data : dict
        Geotagged image and contrail data.
    matched_climate_ds : xarray.Dataset
        Climate dataset matched to the image.
    extracted_climate : xarray.Dataset
        Climate data interpolated along the contrail.
    contrail_limits : np.ndarray
        Array of shape (2, 2) with start and end [lat, lon] of the contrail.
    contrail_dist_bounds : np.ndarray
        Array with the start and end distances along the contrail.
	layout : {'flat', 'grid'},
        Layout of the figure.
    bound_pad : float, optional
        Padding for map bounds (default 0.25).


    Returns
    -------
    fig : matplotlib.figure.Figure
        The matplotlib figure object.
    """
	if layout not in ['flat', 'grid']:
		raise ValueError("Figure layout must be either 'flat' or 'grid'")
	
	cmap_rh = sns.cubehelix_palette(start=.5, rot=-.75, light=1, as_cmap=True)

	if layout == 'flat':
		fig = plt.figure(figsize=(15, 2.5))
		axs = gs.GridSpec(1, 5, figure=fig, wspace=0.4)
		ax1 = fig.add_subplot(axs[0], projection=ccrs.PlateCarree())
		ax2 = fig.add_subplot(axs[1], projection=ccrs.PlateCarree())
		ax3 = fig.add_subplot(axs[2])
		ax4 = fig.add_subplot(axs[4])
		ax5 = fig.add_subplot(axs[3])

	elif layout == 'grid':
		fig = plt.figure(figsize=(7, 10))
		axs = gs.GridSpec(3, 4, figure=fig, wspace=0.8, hspace=0.45)
		ax1 = fig.add_subplot(axs[0,1:-1], projection=ccrs.PlateCarree())
		ax2 = fig.add_subplot(axs[1,:2], projection=ccrs.PlateCarree())
		ax3 = fig.add_subplot(axs[1,-2:])
		ax4 = fig.add_subplot(axs[2,:2])
		ax5 = fig.add_subplot(axs[2,-2:])

	bounds = np.array([
		geotagged_data['lon'].min()-bound_pad,
		geotagged_data['lon'].max()+bound_pad,
		geotagged_data['lat'].min()-bound_pad,
		geotagged_data['lat'].max()+bound_pad
		])

	# SUBPLOT 1: FALSE COLOUR IMAGE
	false_colour_image = open_contrails.false_color_image(geotagged_data)
	ax1.pcolormesh(geotagged_data['lon'], geotagged_data['lat'], false_colour_image[..., 0, :], 
		alpha=0.7, transform=ccrs.PlateCarree())
	ax1.set_title('False Colour Image', fontsize=9)

	# SUBPLOT 2: ERA-5 DATA
	plev = 200
	c = matched_climate_ds.sel(press=plev).r.plot(ax=ax2, 
		transform=ccrs.PlateCarree(),
		levels=np.arange(50,121,5), 
		extend='both',
		cmap=cmap_rh,
		cbar_kwargs={"location": "top", 'label': f'RH (%) @ {plev} hPa'})
	ax2.set_title('')

	# FORMATTING FOR SUBPLOT 1 & 2
	ax1.plot(extracted_climate['lon'], extracted_climate['lat'], c='0.25', ls=':', lw=1.0)
	ax1.plot(contrail_limits[:,1], contrail_limits[:,0], marker='o', c='0.15', ms=3, zorder=3)
	ax2.plot(extracted_climate['lon'], extracted_climate['lat'], c='0.85', ls=':', lw=1.0)
	ax2.plot(contrail_limits[:,1], contrail_limits[:,0], marker='o', c='0.95', ms=3, zorder=3)

	# SUBPLOT 3: ATMOSPHERIC CROSS-SECTION
	extracted_climate.r.sel(press=slice(600,100)).plot(ax=ax3, 
		yincrease=False, 
		x='distance', 
		levels=np.arange(50,121,5), 
		extend='both',
		cmap=cmap_rh,
		cbar_kwargs={"location": "top", 'label': 'RH (%)'})

	# SUBPLOT 4: VERTICAL BOUNDARY PROFILES
	extracted_climate.sel(distance=contrail_dist_bounds[0]).r.plot(ax=ax4, yincrease=False, y='press', lw=1, ls='--', c='0.25')
	extracted_climate.sel(distance=contrail_dist_bounds[1]).r.plot(ax=ax4, yincrease=False, y='press', lw=1, ls='-', c='0.25')

	# SUBPLOT 5: CROSS-SECTION PROFILES
	#for plev in [175,200,225,250,300]:
	#	extracted_climate.r.sel(press=plev).plot(ax=ax5, label=f'{plev}hPa', ls=':')
	extracted_climate.r.sel(press=175).plot(ax=ax5, label='175hPa', ls=':')
	extracted_climate.r.sel(press=200).plot(ax=ax5, label='200hPa', ls='-.')
	extracted_climate.r.sel(press=225).plot(ax=ax5, label='225hPa', ls='--')
	extracted_climate.r.sel(press=250).plot(ax=ax5, label='250hPa', ls='-')
	extracted_climate.r.sel(press=300).plot(ax=ax5, label='300hPa', ls=':')

	
	for ax in (ax1, ax2):
		try:
			for line in geotagged_data['instance_lines_latlon']:
				ax.plot(line[:,1], line[:,0], c='0.5', marker='o', ls='-', lw=0.5, ms=2)
		except KeyError:
			print("Warning: 'instance_lines_latlon' not found in data. Skipping plotting of instance lines.")

		ax.set_extent(bounds, crs=ccrs.PlateCarree())
		aesthetics.add_cartopy_features(ax)
		gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, ls=':')
		gl.xlabel_style = {'color':'0.25', 'fontsize':8}
		gl.ylabel_style = {'color':'0.25', 'fontsize':8}
		gl.top_labels = False
		gl.right_labels = False
		
	ax3.set_ylabel('Pressure (hPa)')



	# FORMATTING FOR SUBPLOTS 3 & 4
	for ax in (ax3,ax5):
		ax.axvspan(contrail_dist_bounds[0], contrail_dist_bounds[1], fc='0.8', alpha=0.1)
		for distance in contrail_dist_bounds:
			ax.axvline(distance, c='0.75', lw=1, ls='--', zorder=2)
		ax.set_xlim(0,extracted_climate['distance'].max())
		ax.set_xlabel('Distance (km)')
		ax.set_title('')

	ax4.set_xlim(0,120)
	ax4.set_ylim(600,100)
	ax4.set_ylabel('Pressure (hPa)')
	ax4.set_title('Vert. Profiles at\nContrail Start/End', fontsize=9)

	ax5.set_ylim(0,120)
	ax5.set_ylabel('Relative Humidity (%)')
	ax5.legend(frameon=False, fontsize=7)
	ax5.set_title('Horz. Profiles at\nPressure Levels', fontsize=9)

	return fig



def plot_contrail_climate_extraction_paper(geotagged_data,
		matched_climate_ds,
		extracted_climate,
		contrail_limits,
		contrail_dist_bounds,
		layout: str,
		bound_pad: float = 0.25		
	):
	"""
    Plot a multi-panel figure showing contrail, climate, and cross-section data.

    Parameters
    ----------
    geotagged_data : dict
        Geotagged image and contrail data.
    matched_climate_ds : xarray.Dataset
        Climate dataset matched to the image.
    extracted_climate : xarray.Dataset
        Climate data interpolated along the contrail.
    contrail_limits : np.ndarray
        Array of shape (2, 2) with start and end [lat, lon] of the contrail.
    contrail_dist_bounds : np.ndarray
        Array with the start and end distances along the contrail.
	layout : {'flat', 'grid'},
        Layout of the figure.
    bound_pad : float, optional
        Padding for map bounds (default 0.25).


    Returns
    -------
    fig : matplotlib.figure.Figure
        The matplotlib figure object.
    """
	if layout not in ['flat', 'grid']:
		raise ValueError("Figure layout must be either 'flat' or 'grid'")
	
	cmap_rh = sns.cubehelix_palette(start=.5, rot=-.75, light=1, as_cmap=True)

	if layout == 'flat':
		fig = plt.figure(figsize=(15, 2.5))
		axs = gs.GridSpec(1, 5, figure=fig, wspace=0.4)
		ax1 = fig.add_subplot(axs[0], projection=ccrs.PlateCarree())
		ax2 = fig.add_subplot(axs[1], projection=ccrs.PlateCarree())
		ax3 = fig.add_subplot(axs[2])
		ax4 = fig.add_subplot(axs[4])
		ax5 = fig.add_subplot(axs[3])

	elif layout == 'grid':
		fig = plt.figure(figsize=(7, 7))
		axs = gs.GridSpec(2, 2, figure=fig, wspace=0.4, hspace=0.35)
		ax2 = fig.add_subplot(axs[0,0], projection=ccrs.PlateCarree())
		ax3 = fig.add_subplot(axs[0,1])
		ax4 = fig.add_subplot(axs[1,0])
		ax5 = fig.add_subplot(axs[1,1])

	bounds = np.array([
		geotagged_data['lon'].min()-bound_pad,
		geotagged_data['lon'].max()+bound_pad,
		geotagged_data['lat'].min()-bound_pad,
		geotagged_data['lat'].max()+bound_pad
		])

	# SUBPLOT 1: FALSE COLOUR IMAGE
	#false_colour_image = open_contrails.false_color_image(geotagged_data)
	#ax1.pcolormesh(geotagged_data['lon'], geotagged_data['lat'], false_colour_image[..., 0, :], 
	#	alpha=0.7, transform=ccrs.PlateCarree())
	#ax1.set_title('False Colour Image', fontsize=9)

	# SUBPLOT 2: ERA-5 DATA
	plev = 200
	c = matched_climate_ds.sel(press=plev).r.plot(ax=ax2, 
		transform=ccrs.PlateCarree(),
		levels=np.arange(50,121,5), 
		extend='both',
		cmap=cmap_rh,
		cbar_kwargs={"location": "top", 'label': r'$\text{RH}_i$ (%) at '+f'{plev} hPa'})
	ax2.set_title('')

	# FORMATTING FOR SUBPLOT 1 & 2
	#ax1.plot(extracted_climate['lon'], extracted_climate['lat'], c='0.25', ls=':', lw=1.0)
	#ax1.plot(contrail_limits[:,1], contrail_limits[:,0], marker='o', c='0.15', ms=3, zorder=3)
	ax2.plot(extracted_climate['lon'], extracted_climate['lat'], lw=1.25, c='1.0', ls=':')
	ax2.plot(contrail_limits[:,1], contrail_limits[:,0], lw=1.25, marker='o', c='1.0', ms=4, zorder=3)

	try:
		for line in geotagged_data['instance_lines_latlon']:
			ax2.plot(line[:,1], line[:,0], c='1.0', marker='o', ls='-', lw=0.5, ms=2)
	except KeyError:
		print("Warning: 'instance_lines_latlon' not found in data. Skipping plotting of instance lines.")

	# SUBPLOT 3: ATMOSPHERIC CROSS-SECTION
	extracted_climate.r.sel(press=slice(600,100)).plot(ax=ax3, 
		yincrease=False, 
		x='distance', 
		levels=np.arange(50,121,5), 
		extend='both',
		cmap=cmap_rh,
		cbar_kwargs={"location": "top", 'label': r'$\text{RH}_i$ (%)'})

	# SUBPLOT 4: VERTICAL BOUNDARY PROFILES
	extracted_climate.sel(distance=contrail_dist_bounds[0]).r.plot(ax=ax4, yincrease=False, y='press', lw=1, ls='--', c='0.25')
	extracted_climate.sel(distance=contrail_dist_bounds[1]).r.plot(ax=ax4, yincrease=False, y='press', lw=1, ls='-', c='0.25')

	# SUBPLOT 5: CROSS-SECTION PROFILES
	#for plev in [175,200,225,250,300]:
	#	extracted_climate.r.sel(press=plev).plot(ax=ax5, label=f'{plev}hPa', ls=':')
	extracted_climate.r.sel(press=175).plot(ax=ax5, label='175hPa', ls=':')
	extracted_climate.r.sel(press=200).plot(ax=ax5, label='200hPa', ls='-.')
	extracted_climate.r.sel(press=225).plot(ax=ax5, label='225hPa', ls='--')
	extracted_climate.r.sel(press=250).plot(ax=ax5, label='250hPa', ls='-')
	extracted_climate.r.sel(press=300).plot(ax=ax5, label='300hPa', ls=(0, (3, 1, 1, 1)))

	


	ax2.set_extent([-123.5,-116, 43.5, 49.5], crs=ccrs.PlateCarree())
	#ax2.set_extent(bounds, crs=ccrs.PlateCarree())
	aesthetics.add_cartopy_features(ax2)
	gl = ax2.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, ls=':')
	gl.xlabel_style = {'color':'0.25', 'fontsize':8}
	gl.ylabel_style = {'color':'0.25', 'fontsize':8}
	gl.top_labels = False
	gl.right_labels = False
		
	ax3.set_ylabel('Pressure (hPa)')

	# Let's add an arrow to point to the centre of the contrail region in subplot 3, with accommpanying text 'Contrail region'
	ax3.annotate('Contrail region', xy=(np.mean(contrail_dist_bounds), 500), xytext=(200, 500),
				arrowprops=dict(arrowstyle='->', color='C0', lw=1.0),
				ha='right',fontsize=8, color='C0')

	# FORMATTING FOR SUBPLOTS 3 & 4
	for ax in (ax3,ax5):
		ax.axvspan(contrail_dist_bounds[0], contrail_dist_bounds[1], fc='0.8', alpha=0.1)
		for distance in contrail_dist_bounds:
			ax.axvline(distance, c='0.75', lw=1, ls='--', zorder=2)
		ax.set_xlim(0,extracted_climate['distance'].max())
		ax.set_xlabel('Distance (km)')
		ax.set_title('')

	ax4.set_xlim(0,120)
	ax4.set_ylim(600,100)
	ax4.set_xlabel(r'$\text{RH}_i$ (%)')
	ax4.set_ylabel('Pressure (hPa)')
	ax4.set_title('')
	#ax4.set_title('Vert. Profiles at\nContrail Start/End', fontsize=9)

	ax5.set_ylim(0,120)
	ax5.set_xlabel('Distance (km)')
	ax5.set_ylabel(r'$\text{RH}_i$ (%)')
	ax5.legend(frameon=False, fontsize=7)
	ax5.set_title('')
	#ax5.set_title('Horz. Profiles at\nPressure Levels', fontsize=9)
	
	ax2.text(-0.17,1.13,'(a)', fontsize=10, fontweight='bold', transform=ax2.transAxes)
	ax3.text(-0.17,1.13,'(b)', fontsize=10, fontweight='bold', transform=ax3.transAxes)
	ax4.text(-0.17,1.13,'(c)', fontsize=10, fontweight='bold', transform=ax4.transAxes)
	ax5.text(-0.17,1.13,'(d)', fontsize=10, fontweight='bold', transform=ax5.transAxes)

	return fig