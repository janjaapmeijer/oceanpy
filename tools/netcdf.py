import os
from netCDF4 import Dataset, date2num
import xml.etree.ElementTree as ElementTree
from datetime import datetime
import numpy as np
try:
    from urllib.request import urlopen
except ImportError:
    from urllib import urlopen

__all__ = ['createNetCDF', 'retrieve_attrs']

# ---------------------------------------------------------------------
# Variable attributes
# ---------------------------------------------------------------------
# standard_name is only given where the quantity is in the CF standard name
# table (https://cfconventions.org/Data/cf-standard-names/current/build/cf-standard-name-table.html).
# units are explicit, because the CF canonical units are not always the
# units the data are stored in (e.g. K vs degC).
# Only generic quantities belong here. Attributes of outputs of a specific
# oceanpy function are set by that function (e.g. obs.advection, obs.omega);
# project-specific variables belong to the project (e.g. velagem/src/var_attrs.py).
var_attrs = {
    # hydrography (TEOS-10)
    'SA': {'standard_name': 'sea_water_absolute_salinity',
           'long_name': 'Absolute Salinity', 'units': 'g kg-1'},
    'CT': {'standard_name': 'sea_water_conservative_temperature',
           'long_name': 'Conservative Temperature', 'units': 'degC'},
    'pt': {'standard_name': 'sea_water_potential_temperature',
           'long_name': 'Potential temperature', 'units': 'degC'},
    'DOX': {'standard_name': 'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water',
            'long_name': 'Dissolved oxygen', 'units': 'umol L-1'},
    'rho': {'standard_name': 'sea_water_density',
            'long_name': 'In-situ density', 'units': 'kg m-3'},
    'sigma0': {'standard_name': 'sea_water_sigma_theta',
               'long_name': 'Potential density anomaly referenced to 0 dbar', 'units': 'kg m-3'},
    'spiciness0': {'long_name': 'Spiciness referenced to 0 dbar', 'units': 'kg m-3'},
    'gamman': {'standard_name': 'sea_water_neutral_density',
               'long_name': 'Neutral density (Jackett and McDougall, 1997)', 'units': 'kg m-3'},
    'N2': {'standard_name': 'square_of_brunt_vaisala_frequency_in_sea_water',
           'long_name': 'Buoyancy frequency squared', 'units': 's-2'},

    # sea surface height, dynamic height and gravity
    'z': {'standard_name': 'height', 'long_name': 'Height', 'units': 'm'},
    'ADT': {'standard_name': 'sea_surface_height_above_geoid',
            'long_name': 'Absolute dynamic topography', 'units': 'm'},
    'D': {'long_name': 'Dynamic height at the sea surface relative to the GEM reference pressure, '
                       'from linear regression on absolute dynamic topography',
          'units': 'm'},
    'deltaD': {'long_name': 'Dynamic height anomaly (geostrophic stream function) relative to the sea surface',
               'units': 'm2 s-2'},
    'g': {'long_name': 'Gravitational acceleration', 'units': 'm s-2'},
    'H': {'standard_name': 'height_above_mean_sea_level',
          'long_name': 'Sea floor elevation relative to mean sea level (negative below sea level)',
          'units': 'm'},

    # geostrophic and gradient wind velocities
    'ug': {'standard_name': 'geostrophic_eastward_sea_water_velocity',
           'long_name': 'Eastward geostrophic velocity', 'units': 'm s-1'},
    'vg': {'standard_name': 'geostrophic_northward_sea_water_velocity',
           'long_name': 'Northward geostrophic velocity', 'units': 'm s-1'},
    'ugw': {'standard_name': 'eastward_sea_water_velocity',
            'long_name': 'Eastward gradient wind velocity', 'units': 'm s-1'},
    'vgw': {'standard_name': 'northward_sea_water_velocity',
            'long_name': 'Northward gradient wind velocity', 'units': 'm s-1'},
    'wgw': {'standard_name': 'upward_sea_water_velocity',
            'long_name': 'Vertical velocity from continuity applied to the gradient wind velocity',
            'units': 'm s-1', 'positive': 'up'},

    # quasi-geostrophic omega equation
    'w': {'standard_name': 'upward_sea_water_velocity',
          'long_name': 'Vertical velocity from the quasi-geostrophic omega equation',
          'units': 'm s-1', 'positive': 'up'},
    'uag': {'long_name': 'Eastward ageostrophic velocity from the quasi-geostrophic omega equation',
            'units': 'm s-1'},
    'vag': {'long_name': 'Northward ageostrophic velocity from the quasi-geostrophic omega equation',
            'units': 'm s-1'},
    }

class createNetCDF(object):

    def __init__(self, output_file):
        self.output_file = output_file
        if os.path.isfile(output_file):
            self.dataset = Dataset(output_file, 'r+')
        else:
            self.dataset = Dataset(output_file, 'w')

    def add_dims(self, dims):
        ''' Create dimensions of variables to store in NetCDF '''
        for dimname, size in dims.items():
            self.dataset.createDimension(dimname=dimname, size=size)
        # TODO: let function work inside netcdf

    def add_glob_attr(self, glob_attr):
        ''' Add global attributes '''
        time_now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        attr = {'Conventions': 'CF-1.6',
                'Metadata_Conventions': 'Unidata Dataset Discovery v1.0',
                'history': 'Created on %s with %s' % (time_now, os.path.basename(__file__))
                }
        for key in attr.keys():
            if not hasattr(self.dataset, 'Conventions') and key not in glob_attr.keys():
                setattr(self.dataset, key, attr[key])

        for key in glob_attr.keys():
            setattr(self.dataset, key, glob_attr[key])

    def create_vars(self, vars):

        # open cf conventions standard names xml file
        root = ElementTree.parse(
            urlopen('http://cfconventions.org/Data/cf-standard-names/current/src/cf-standard-name-table.xml'))

        # check if var_name is in standard names xml file and if so save in dict with according unit and description
        standard_names = {}
        for child in root.findall('entry'):
            standard_names[child.get('id')] = (child.findtext('canonical_units'), child.findtext('description'))

        for varname, values in vars.items():
            standard_name, datatype, dimensions, data = values

            # if '/' in varname:
            #     group = os.path.dirname(varname)
            #     self.dataset.createGroup(group)

            # create variables
            var = self.dataset.createVariable(varname, datatype, dimensions)

            # add variable attributes
            if standard_name.split()[-1] in standard_names.keys():
                var.standard_name = standard_name.split()[-1]
                if standard_name.split()[-1].lower() == 'time':
                    calendar = 'standard'
                    var.units = 'seconds since 1970-01-01 00:00'
                    try:
                        data = date2num(data, units=var.units, calendar=calendar)
                    except AttributeError: # else:
                        pass
                else:
                    var.units = standard_names[standard_name.split()[-1]][0]
            var.long_name = standard_name
            # var.description = standard_names[varname.split()[-1]][1]

            # add data to variables
            var[:] = np.ma.filled(data.astype(float), np.nan) # data

    def delete_vars(self, vars):
        # https://stackoverflow.com/questions/15141563/python-netcdf-making-a-copy-of-all-variables-and-attributes-but-one/32002401
        pass

    def close(self):
        self.dataset.close()

# ---------------------------------------------------------------------
# retrieve meta data
# ---------------------------------------------------------------------
CF_TABLE_URL = 'https://cfconventions.org/Data/cf-standard-names/current/src/cf-standard-name-table.xml'

def _cf_canonical_units(timeout=10):
    """{standard_name: canonical_units} from the CF table, or {} when offline."""
    try:
        root = ElementTree.parse(urlopen(CF_TABLE_URL, timeout=timeout))
    except OSError:
        return {}
    return {child.get('id'): child.findtext('canonical_units') for child in root.findall('entry')}

def retrieve_attrs(variables):
    """
    Variable attributes (standard_name, long_name, units, ...) from `var_attrs`.

    Units are taken from `var_attrs`, so no internet connection is needed.
    Only for an entry without units are the CF canonical units looked up
    (online). Variables not in `var_attrs` get an empty dict.

    Returns
    -------
    dict
        {variable: {attribute: value}}
    """
    attrs = {var: dict(var_attrs.get(var, {})) for var in variables}

    missing_units = [var for var, a in attrs.items() if 'standard_name' in a and 'units' not in a]
    if missing_units:
        canonical = _cf_canonical_units()
        for var in missing_units:
            units = canonical.get(attrs[var]['standard_name'])
            if units is not None:
                attrs[var]['units'] = units

    return attrs
