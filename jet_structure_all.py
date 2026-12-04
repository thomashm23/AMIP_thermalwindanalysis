"""
DJF zonal-mean zonal wind cross-sections -- raw climatology, one panel per
source.  No difference fields, no significance testing.

Conventions match the temperature script: pressure in hPa, month-length
weighted DJF means, 1979-2014, cos-weighted meridional means, pressure
weighted vertical means over STRAT_LEVS.

Panel geometry (FIG_W, LEFT, RIGHT, WSPACE) is duplicated in the temperature
script.  If you change it here, change it there -- the two figures only stack
cleanly when both use the same numbers.
"""

from glob import glob
import warnings

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
import matplotlib.colors as mcolors
from config import RAW_DIR, DATA_DIR, OUT_DIR

warnings.filterwarnings('ignore', category=FutureWarning)


# ==========================================================================
# Settings
# ==========================================================================

YEARS = (1979, 2014)
ERA_YEAR_END = 2014
LAT_RANGE = (0, 90)          # degrees, equatorward first
PLEV_RANGE = (1000, 10)      # hPa, bottom first

# Index definitions -- keep identical to the temperature script.
WARM_BAND = (45, 55)
POLAR_BAND = (75, 85)
U_BAND = (60, 65)
STRAT_LEVS = [70, 50, 30, 20, 10]
VMAX = 40
UNORM = mcolors.TwoSlopeNorm(vmin=-15, vcenter=0.0, vmax=VMAX)

ERA5_U_DIR = RAW_DIR + '/reanalysis/ERA5/monthly/u/'

MODELS = {
    'CESM2-WACCM': {
        'path': RAW_DIR + '/CMIP6/CMIP6/CESM2-WACCM/',
        'members': ['r1i1p1f1', 'r2i1p1f1', 'r3i1p1f1'],
    },
    'CESM2': {
        'path': RAW_DIR + '/CMIP6/CMIP6/CESM2/',
        'members': ['r1i1p1f1', 'r2i1p1f1', 'r3i1p1f1'],
    },
}

# Panel order and displayed titles -- must match the temperature figure.
PANELS = [
    ('ERA5', 'ERA5'),
    ('CESM2-WACCM', 'CESM2-WACCM6'),
    ('CESM2', 'CESM2-CAM6'),
]

# Shared horizontal geometry -- duplicated in the temperature script.
FIG_W = 11.0
FIG_H = 4.6
LEFT, RIGHT, WSPACE = 0.075, 0.88, 0.12
BOTTOM, TOP = 0.10, 0.92

ULEVELS = np.arange(-15, 42.5, 2.5)
XTICKS = [0, 20, 40, 60, 80]
YTICKS = [1000, 500, 250, 100, 50, 20, 10, 5, 3, 1]

OUTFILE = OUT_DIR + '/thermal_wind/CAMWACJet.png'


# ==========================================================================
# Helpers
# ==========================================================================

def prep(ds, varname):
    """Shared preparation for ERA5 and model data.

    Sorts both axes into a known order first -- latitude ascending, pressure
    descending -- so every slice below reads in the obvious direction.
    """
    # Pa to hPa if needed
    if float(ds['plev'].max()) > 1100:
        ds = ds.assign_coords(plev=ds['plev'] / 100.0)

    ds = ds.sortby('lat').sortby('plev', ascending=False)
    ds = ds.mean(dim='lon')
    ds = ds.sel(lat=slice(LAT_RANGE[0], LAT_RANGE[1]))
    ds = ds.sel(plev=slice(PLEV_RANGE[0], PLEV_RANGE[1]))
    ds = ds.where((ds.time.dt.year >= YEARS[0]) &
                  (ds.time.dt.year <= YEARS[1]), drop=True)

    return djf(ds[varname])



def djf(da):
    """Month-length weighted DJF seasonal means (complete DJF seasons only)."""
    month_length = da.time.dt.days_in_month
    seas = ((da * month_length).resample(time='QS-DEC').sum() /
            month_length.resample(time='QS-DEC').sum())
    # keep only bins built from all three months (drops the trailing
    # December-only and any leading Jan–Feb partial season)
    n_months = month_length.resample(time='QS-DEC').count()
    seas = seas.where(n_months == 3, drop=True)
    seas = seas.sel(time=seas.time.dt.month == 12)
    return seas.sel(time=seas.time.dt.year >= YEARS[0])


def core_lat(band):
    """cos(lat)-weighted centre of a latitude band, in degrees.

    Closed form of int(phi cos phi) / int(cos phi).  This is where the u
    index actually places its weight, so it is where the vertical line goes
    -- 62.47 deg for a 60-65 band, not 60.
    """
    a, b = np.deg2rad(band)
    num = (b * np.sin(b) + np.cos(b)) - (a * np.sin(a) + np.cos(a))
    return float(np.rad2deg(num / (np.sin(b) - np.sin(a))))


U_CORE = core_lat(U_BAND)


def _era5_files_through(subdir, last_year):
    """ERA5 monthly files (t.plev.mon.ERA5.YYYY-MM.nc) with year <= last_year."""
    keep, drop = [], []
    for f in sorted(glob(f'{subdir}/*.nc')):
        stem = f.split('/')[-1].rsplit('.nc', 1)[0]     # ...ERA5.2024-12
        year = int(stem.split('.')[-1].split('-')[0])   # 2024
        (keep if year <= last_year else drop).append(f)
    if drop:
        print(f'  [ERA5] excluding {len(drop)} file(s) after {last_year} '
              f'({drop[0].split("/")[-1]} … {drop[-1].split("/")[-1]})')
    return keep

# ==========================================================================
# Load
# ==========================================================================

clim = {}

print('Loading ERA5...')
files = _era5_files_through(ERA5_U_DIR, ERA_YEAR_END)
if not files:
    raise FileNotFoundError(f'ERA5: no files <= {ERA_YEAR_END} in {ERA5_U_DIR}')

ds = xr.open_mfdataset(files, combine='by_coords',
                       drop_variables=['expver', 'number'], parallel=False)
if 'valid_time' in ds.coords or 'valid_time' in ds.dims:
    ds = ds.rename({'valid_time': 'time'})
ds['time'] = ds['time'].astype('datetime64[ns]')
ds = ds.rename({'latitude': 'lat', 'longitude': 'lon', 'level': 'plev'})
clim['ERA5'] = prep(ds, 'u').mean('time')


for name, cfg in MODELS.items():
    print(f'Loading {name}...')
    members = []
    for member in cfg['members']:
        dpath = f"{cfg['path']}amip/{member}/Amon/ua/gn/"
        dfile = sorted(glob(f'{dpath}*.nc'))
        if not dfile:
            print(f'  no ua files at {dpath}')
            continue
        ds = xr.open_mfdataset(dfile, combine='by_coords')
        members.append(prep(ds, 'ua'))

    if members:
        clim[name] = xr.concat(members, dim='member').mean(dim=('member', 'time'))

panels = [(k, t) for k, t in PANELS if k in clim]


# ==========================================================================
# Report vertical coverage and the u index
# ==========================================================================

print(f'\nvortex core line at {U_CORE:.2f} deg\n')

for key, title in panels:
    da = clim[key]

    p = da['plev'].values
    strat = da.sel(plev=STRAT_LEVS, method='nearest')

    # pressure weighted vertical mean over the stratospheric levels
    ubar = strat.integrate('plev') / xr.ones_like(strat['plev']).integrate('plev')

    # cos weighted meridional mean over the u band
    sub = ubar.sel(lat=slice(U_BAND[0], U_BAND[1]))
    w = np.cos(np.deg2rad(sub['lat']))
    u_index = float((sub * w).sum('lat') / w.sum('lat'))

    print(f'{title:>14s}  plev {p.max():6.0f} to {p.min():4.0f} hPa  '
          f'({p.size:2d} levels)  u index {u_index:6.2f} m/s')
print()


# ==========================================================================
# Plot
# ==========================================================================

fig, axes = plt.subplots(1, len(panels), figsize=(FIG_W, FIG_H), sharey=True)
fig.subplots_adjust(left=LEFT, right=RIGHT, wspace=WSPACE,
                    bottom=BOTTOM, top=TOP)

for i, (ax, (key, title)) in enumerate(zip(axes, panels)):
    da = clim[key].transpose('plev', 'lat')

    cf = ax.contourf(da['lat'].values, da['plev'].values, da.values,
                     levels=ULEVELS, cmap='RdBu_r', norm = UNORM, extend='both')

    ax.contour(da['lat'].values, da['plev'].values, da.values,
           levels=0, colors='k',
           linewidths=0.7, alpha=0.45, zorder=2)

    # index band edges, dotted so they do not tint the filled contours
    for edge in (*WARM_BAND, *POLAR_BAND):
        ax.axvline(edge, color='k', lw=0.65, ls=':', alpha=0.85)

    # vortex core -- same value as the dashed line in the temperature figure
    # ax.axvline(U_CORE, color='k', lw=1.2)
 
    ax.axhline(70, color='#5b7c6d', lw=1.2)

    ax.set_yscale('log')
    ax.set_ylim(PLEV_RANGE[0], PLEV_RANGE[1])
    yt = [t for t in YTICKS if PLEV_RANGE[1] <= t <= PLEV_RANGE[0]]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FixedFormatter([f'{t:g}' for t in yt]))
    ax.yaxis.set_minor_locator(FixedLocator([]))


    ax.set_xlim(LAT_RANGE[0], LAT_RANGE[1])
    ax.set_xticks(XTICKS)
    ax.set_xticklabels([])   # the temperature row underneath carries the axis

    ax.set_title(title, fontsize=10)
    ax.text(0.04, 0.05, 'abc'[i], transform=ax.transAxes,
            fontsize=13, fontweight='bold', va='bottom', ha='left')

axes[0].set_ylabel('Pressure (hPa)', fontsize=10)

# colorbar in the strip to the right of the panels, so panel widths are
# unaffected and match the temperature figure exactly
cax = fig.add_axes([RIGHT + 0.018, BOTTOM, 0.014, TOP - BOTTOM])
cb = fig.colorbar(cf, cax=cax, ticks=np.arange(-10, 41, 10))
cb.set_label(r'$\bar{u}$ (m s$^{-1}$)', fontsize=10)

fig.set_facecolor('white')
fig.savefig(OUTFILE, dpi=300, bbox_inches=None, facecolor='white')
plt.show()