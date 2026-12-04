"""
Stratospheric DJF temperature profiles with the bulk meridional gradient
index drawn explicitly as a secant between the two band means.

Every index definition lives in the CONFIG block below.  Nothing downstream
hardcodes a latitude or a pressure level: the band shading, the plotted band
points, the secant, the vortex-core line, and the axis labels are all derived
from those constants.  Change a band edge in one place and the figure, the
numbers, and the labels all follow.

Geometry is pinned so this figure stacks under the u-wind figure.  In the
u-wind script use the same FIG_W / LEFT / RIGHT / WSPACE, put the colorbar in
the RIGHT..1.0 strip, drop the x tick labels, and draw the vortex line at
u_core_latitude(U_BAND) -- not at U_BAND[0].
"""

import warnings
from glob import glob

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from config import RAW_DIR, DATA_DIR, OUT_DIR

warnings.filterwarnings('ignore', category=FutureWarning)


# ==========================================================================
# CONFIG -- the only place index definitions appear
# ==========================================================================

# Vertical: pressure-weighted mean is taken over these levels (hPa).
STRAT_LEVS = [70, 50, 30, 20, 10]

# Meridional index bands (degrees latitude, signed).
WARM_BAND = (45.0, 55.0)     # subtropical / warm band
POLAR_BAND = (75.0, 85.0)    # polar cap band
U_BAND = (60.0, 65.0)        # vortex core band for the u index

# Domain loaded and plotted.
LAT_DOMAIN = (0.0, 90.0)

# Analysis period.
YEAR0, YEAR1 = 1979, 2014

# Where the band points sit on the x axis:
#   'grid'     -- cos-weighted centroid of the model's own grid cells in the
#                 band.  Matches what the index actually computes; varies by
#                 <0.2 deg between grids.
#   'analytic' -- cos-weighted centroid of the continuous band.  Identical
#                 across all panels, so the dots line up column to column.
CENTROID_MODE = 'grid'

# Draw the +/- 1.96 SE ribbon around each profile.
SHOW_CI = False

MODELS = {
    'CESM2': {
        'path': RAW_DIR + '/CMIP6/CMIP6/CESM2/',
        'members': ['r1i1p1f1', 'r2i1p1f1', 'r3i1p1f1'],
        'complexity': 'low',
    },
    'CESM2-WACCM': {
        'path': RAW_DIR + '/CMIP6/CMIP6/CESM2-WACCM/',
        'members': ['r1i1p1f1', 'r2i1p1f1', 'r3i1p1f1'],
        'complexity': 'high',
    },
}

ERA5_ROOT = RAW_DIR + '/reanalysis/ERA5/monthly'

# Panel order and displayed names -- must match the u-wind figure exactly.
PANEL_ORDER = ['ERA5', 'CESM2-WACCM', 'CESM2']
PANEL_TITLES = {
    'ERA5': 'ERA5',
    'CESM2-WACCM': 'CESM2-WACCM6',
    'CESM2': 'CESM2-CAM6',
}

# Shared horizontal geometry -- must be identical in the u-wind script.
FIG_W = 11
FIG_H = 3
LEFT, RIGHT, WSPACE = 0.075, 0.88, 0.12

LINE_COLOR = '#040404'
REF_COLOR = '#9a9a9a'
SECANT_COLOR = '#c0442a'
BAND_COLOR = 'k'
BAND_ALPHA = 0.09

YLIM = (190, 225)
XTICKS = [0, 20, 40, 60, 80]

OUTDIR = OUT_DIR + '/thermal_wind/'


# ==========================================================================
# Derived labels -- generated, never typed
# ==========================================================================

def level_range_label(levs=STRAT_LEVS):
    return f'{max(levs):g}\u2013{min(levs):g} hPa'


def band_label(band):
    lo, hi = min(band), max(band)
    hem = 'N' if lo >= 0 else 'S'
    return f'{abs(lo):g}\u2013{abs(hi):g}\u00b0{hem}'


YLABEL = f'Temperature ({level_range_label()}, DJF)'
XLABEL = 'Latitude (deg)'


# ==========================================================================
# Helpers
# ==========================================================================

def lat_sel(da, band):
    """Select a latitude band regardless of whether lat runs up or down."""
    lat = np.asarray(da['lat'].values)
    lo, hi = min(band), max(band)
    if lat.size > 1 and lat[0] > lat[-1]:
        return da.sel(lat=slice(hi, lo))
    return da.sel(lat=slice(lo, hi))


def p_weighted_mean_integrate(T, p_dim='plev'):
    """Pressure-weighted vertical mean by trapezoidal integration in p."""
    p = T[p_dim]
    if not (p.diff(p_dim) > 0).all() and not (p.diff(p_dim) < 0).all():
        T = T.sortby(p_dim)
        p = T[p_dim]
    num = T.integrate(p_dim)
    den = xr.ones_like(p).integrate(p_dim)
    return num / den


def cosw_centroid_analytic(band):
    """cos(lat)-weighted centroid of a continuous latitude band, in degrees.

    Closed form of int(phi cos phi) / int(cos phi) over the band.  Sits
    equatorward of the arithmetic midpoint, increasingly so at high latitude.
    """
    a, b = np.deg2rad([min(band), max(band)])
    num = (b * np.sin(b) + np.cos(b)) - (a * np.sin(a) + np.cos(a))
    den = np.sin(b) - np.sin(a)
    return float(np.rad2deg(num / den))


def cosw_band_point(da, band, mode=CENTROID_MODE):
    """Return (centroid_latitude, cos-weighted band mean) for a 1-D lat field."""
    sub = lat_sel(da, band)
    if sub['lat'].size == 0:
        raise ValueError(
            f'No grid cells inside band {band}; check lat orientation or edges.'
        )
    w = np.cos(np.deg2rad(sub['lat']))
    value = float((sub * w).sum('lat') / w.sum('lat'))
    if mode == 'analytic':
        return cosw_centroid_analytic(band), value
    lat_c = float((sub['lat'] * w).sum('lat') / w.sum('lat'))
    return lat_c, value


def u_core_latitude(band=U_BAND, mode=CENTROID_MODE):
    """Latitude of the vortex-core line: cos-weighted centre of the u band.

    Always analytic so the same single value is drawn on every panel and in
    the u-wind figure, independent of any model grid.
    """
    return cosw_centroid_analytic(band)


def djf_pweighted(da, field_name=None):
    """Month-length-weighted DJF mean, then pressure-weighted vertical mean."""
    month_length = da.time.dt.days_in_month
    seas = ((da * month_length).resample(time='QS-DEC').sum()
            / month_length.resample(time='QS-DEC').sum())
    seas = seas.sel(time=seas.time.dt.month == 12)
    out = p_weighted_mean_integrate(seas, p_dim='plev')
    return out.sel(time=out.time.dt.year >= YEAR0)


# ==========================================================================
# Loading
# ==========================================================================

def load_and_process(model_name, member, field, model_path):
    """Load one member, return the DJF pressure-weighted T(lat, time)."""
    if 'CESM2' in model_name:
        dpath = f'{model_path}amip/{member}/Amon/{field}/gn/'
    else:
        dpath = f'{model_path}{member}/{field}/'

    dfile = sorted(glob(f'{dpath}*.nc'))
    if not dfile:
        print(f'No files found at {dpath}')
        return None

    ds = xr.open_mfdataset(dfile, combine='by_coords')

    if ds['plev'].values.max() > 1000:
        ds['plev'] = ds['plev'] / 100

    ds = ds.sel(plev=STRAT_LEVS, method='nearest')
    ds = lat_sel(ds, LAT_DOMAIN)
    ds = ds.mean(dim='lon')
    ds = ds.where(
        (ds.time.dt.year >= YEAR0) & (ds.time.dt.year <= YEAR1),
        drop=True,
    )

    print(f'{model_name} {member} plev: {ds["plev"].values}')
    print(f'{model_name} {member} T range: '
          f'{float(ds[field].min()):.1f} - {float(ds[field].max()):.1f}')

    return djf_pweighted(ds[field])


def load_era5(field='t'):
    files = sorted(glob(f'{ERA5_ROOT}/{field}/*.nc'))
    if not files:
        raise FileNotFoundError(f'No ERA5 files under {ERA5_ROOT}/{field}/')

    ds = xr.open_mfdataset(
        files,
        combine='by_coords',
        drop_variables=['expver', 'number'],
        parallel=False,
    )

    ds['time'] = ds['time'].astype('datetime64[ns]')
    ds = ds.where(
        (ds.time.dt.year >= YEAR0) & (ds.time.dt.year <= YEAR1),
        drop=True,
    )

    rename = {}
    if 'latitude' in ds.dims or 'latitude' in ds.coords:
        rename['latitude'] = 'lat'
    if 'longitude' in ds.dims or 'longitude' in ds.coords:
        rename['longitude'] = 'lon'
    if 'level' in ds.dims or 'level' in ds.coords:
        rename['level'] = 'plev'
    ds = ds.rename(rename).sortby('lat')

    ds = ds.mean(dim='lon')
    ds = lat_sel(ds, LAT_DOMAIN)
    ds = ds.sel(plev=STRAT_LEVS, method='nearest')

    print(f'ERA5 plev: {ds["plev"].values}')
    return djf_pweighted(ds[field])


# ==========================================================================
# Build results
# ==========================================================================

results = {}

era5 = load_era5('t')
results['ERA5'] = {
    'mean': era5,
    'std': era5.std(dim='time'),
    'n': 1,
}

for model_name, config in MODELS.items():
    member_tas = []
    for member in config['members']:
        ts = load_and_process(model_name, member, 'ta', config['path'])
        if ts is not None:
            member_tas.append(ts)

    if not member_tas:
        print(f'No data for {model_name}')
        continue

    if len(member_tas) == 1:
        results[model_name] = {
            'mean': member_tas[0],
            'std': member_tas[0].std(dim='time'),
            'n': 1,
        }
    else:
        ensemble = xr.concat(member_tas, dim='member')
        pooled = ensemble.stack(sample=('member', 'time'))
        results[model_name] = {
            'mean': ensemble.mean(dim='member'),
            'std': pooled.std(dim='sample'),
            'n': len(member_tas),
        }


# ==========================================================================
# Index table -- print the numbers the figure is drawing
# ==========================================================================

U_CORE = u_core_latitude()

print()
print(f'warm band   {band_label(WARM_BAND):>12s}  '
      f'centroid {cosw_centroid_analytic(WARM_BAND):6.2f}')
print(f'polar band  {band_label(POLAR_BAND):>12s}  '
      f'centroid {cosw_centroid_analytic(POLAR_BAND):6.2f}')
print(f'u band      {band_label(U_BAND):>12s}  '
      f'centroid {U_CORE:6.2f}')
print()

index_table = {}
for name in PANEL_ORDER:
    if name not in results:
        continue
    mu = results[name]['mean'].mean('time')
    lat_w, t_w = cosw_band_point(mu, WARM_BAND)
    lat_p, t_p = cosw_band_point(mu, POLAR_BAND)
    index_table[name] = dict(
        lat_w=lat_w, t_w=t_w, lat_p=lat_p, t_p=t_p, dT=t_w - t_p,
    )
    print(f'{name:>14s}  T_warm {t_w:7.2f}  T_polar {t_p:7.2f}  '
          f'dT {t_w - t_p:6.2f} K')
print()


# ==========================================================================
# Figure
# ==========================================================================

panels = [m for m in PANEL_ORDER if m in results]

fig, axes = plt.subplots(1, len(panels), figsize=(FIG_W, FIG_H), sharey=True)
axes = np.atleast_1d(axes)
fig.subplots_adjust(left=LEFT, right=RIGHT, wspace=WSPACE, bottom=0.20, top=0.90)

ref = results['ERA5']['mean'].mean('time') if 'ERA5' in results else None

for ax, name in zip(axes, panels):
    data = results[name]
    mu = data['mean'].mean('time')
    lat = mu['lat'].values
    pt = index_table[name]

    # index bands
    ax.axvspan(*sorted(WARM_BAND), color=BAND_COLOR, alpha=BAND_ALPHA,
               zorder=0, lw=0)
    ax.axvspan(*sorted(POLAR_BAND), color=BAND_COLOR, alpha=BAND_ALPHA,
               zorder=0, lw=0)

    # vortex core line -- cos-weighted centre of U_BAND
    ax.axvline(U_CORE, color='k', lw=1.0, ls=(0, (4, 3)), alpha=0.7, zorder=1)

    # ERA5 reference behind each model curve
    if ref is not None and name != 'ERA5':
        ax.plot(ref['lat'].values, ref.values, color=REF_COLOR, lw=1.4,
                zorder=2)

    if SHOW_CI:
        n_eff = data['mean'].sizes['time'] * data['n']
        se = data['std'] / np.sqrt(n_eff)
        ax.fill_between(lat, (mu - 1.96 * se).values, (mu + 1.96 * se).values,
                        color=LINE_COLOR, alpha=0.12, lw=0, zorder=2)

    # the profile
    ax.plot(lat, mu.values, color=LINE_COLOR, lw=2.4, zorder=3)

    # the secant and its two endpoints
    xs = [pt['lat_w'], pt['lat_p']]
    ys = [pt['t_w'], pt['t_p']]
    ax.plot(xs, ys, color=SECANT_COLOR, lw=2.2, solid_capstyle='round',
            zorder=4)
    ax.plot(xs, ys, 'o', color=SECANT_COLOR, ms=6, mec='white', mew=1.0,
            zorder=5)

    ax.text(0.075, 0.95, r'$\Delta T$ = ' + f'{pt["dT"]:.1f} K',
            transform=ax.transAxes, ha='left', va='top',
            fontsize=11, color=SECANT_COLOR, zorder=6, alpha = 0.9)

    ax.set_title(PANEL_TITLES.get(name, name), fontsize=10)
    ax.set_xlim(*sorted(LAT_DOMAIN))
    ax.set_ylim(*YLIM)
    ax.set_xticks([t for t in XTICKS
                   if min(LAT_DOMAIN) <= t <= max(LAT_DOMAIN)])
    ax.grid(axis='y', color='black', linewidth=0.6, alpha=0.25)
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1)

axes[0].set_ylabel(YLABEL, fontsize=9)
fig.text(0.5 * (LEFT + RIGHT), -0.02, XLABEL, ha='center', fontsize=10)
fig.set_facecolor('white')

fig.savefig(f'{OUTDIR}/strat_temp_secant.png', dpi=300, bbox_inches=None,
            facecolor='white')
plt.show()


# ==========================================================================
# Separate legend for assembly
# ==========================================================================

legend_handles = [
    Line2D([], [], color=LINE_COLOR, lw=1.8, label='Model / reanalysis'),
    Line2D([], [], color=REF_COLOR, lw=1.0, label='ERA5 reference'),
    Line2D([], [], color=SECANT_COLOR, lw=1.6, marker='o', ms=5, mec='white',
           mew=0.8,
           label=f'Bulk gradient ({band_label(WARM_BAND)} \u2212 '
                 f'{band_label(POLAR_BAND)})'),
    Line2D([], [], color='k', lw=1.0, ls=(0, (4, 3)), alpha=0.7,
           label=f'Vortex core (~{U_CORE:.1f}°N)'),
]

fig_leg, ax_leg = plt.subplots(figsize=(4.5, 1.6))

ax_leg.axis('off')
ax_leg.legend(handles=legend_handles, loc='center', frameon=False, ncol=1,
              fontsize=9)
fig_leg.set_facecolor('white')
fig_leg.savefig(f'{OUTDIR}/strat_temp_secant_legend.png', dpi=300,
                bbox_inches='tight', facecolor='white')
plt.show()