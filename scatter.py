"""
Thermal wind scatter: DJF Delta-u against Delta-T, per model and pooled.

Delta-T : pressure-weighted mean over STRAT_LEVS, cos-weighted mean over
          WARM_BAND minus cos-weighted mean over POLAR_BAND.
Delta-u : u at U_PLEV_TOP minus u at U_PLEV_BOT, cos-weighted over U_BAND.

Standard errors are inflated for residual autocorrelation via an effective
sample size.  Output is one scatter figure with a stats table beneath it,
plus the same table printed and written to CSV.
"""
"""
Thermal wind scatter: DJF Delta-u against Delta-T, per model and pooled.

Delta-T : pressure-weighted mean over STRAT_LEVS, cos-weighted mean over
          WARM_BAND minus cos-weighted mean over POLAR_BAND.
Delta-u : u at U_PLEV_TOP minus u at U_PLEV_BOT, cos-weighted over U_BAND.

Standard errors are inflated for residual autocorrelation via an effective
sample size.  Output is one scatter figure with a stats table beneath it,
plus the same table printed and written to CSV.
"""

from glob import glob
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.stats import linregress, pearsonr

warnings.filterwarnings('ignore', category=FutureWarning)


# ==========================================================================
# Settings
# ==========================================================================

YEARS = (1979, 2014)
ERA_YEAR_END = YEARS[1]

STRAT_LEVS = [70, 50, 30, 20, 10]     # hPa, for the Delta-T vertical mean

WARM_BAND = (45, 55)                  # degrees N
POLAR_BAND = (75, 85)
U_BAND = (60, 70)
U_PLEV_TOP, U_PLEV_BOT = 10, 70       # hPa, Delta-u = u(top) - u(bot)
COMMON_WINDOW_MODE = 'minmax'   # 'minmax' or 'p5p95'
DRAW_COMMON_LINES  = False    

ERA5_ROOT = '/data/REPO/reanalysis/ERA5/monthly'

# Directory layout below each model path.  The REPO tree is
#   <path>amip/<member>/Amon/<field>/gn/*.nc
# If you point at the flat tree instead, use '{member}/{field}'.
MEMBER_SUBDIR = 'amip/{member}/Amon/{field}/gn'

MODELS = {
    'CESM2-WACCM': {
        'path': '/home/hollythomas/REPO/CMIP6/CMIP6/CESM2-WACCM/',
        'members': ['r1i1p1f1', 'r2i1p1f1', 'r3i1p1f1'],
    },
    'CESM2-CAM6': {
        'path': '/home/hollythomas/REPO/CMIP6/CMIP6/CESM2/',
        'members': ['r1i1p1f1', 'r2i1p1f1', 'r3i1p1f1'],
    },
}

COLORS = {
    'ERA5': '#000000',
    'CESM2-CAM6': '#3269a8',
    'CESM2-WACCM': '#a83232',
    'ALL': 'gray',
}

OUTDIR = '/home/hollythomas/data/figures/thermal_wind'


# ==========================================================================
# Helpers
# ==========================================================================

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


def p_weighted_mean(da, p_dim='plev'):
    """Pressure-weighted vertical mean by trapezoidal integration in p."""
    if not (da[p_dim].diff(p_dim) > 0).all() and \
       not (da[p_dim].diff(p_dim) < 0).all():
        da = da.sortby(p_dim)
    return da.integrate(p_dim) / xr.ones_like(da[p_dim]).integrate(p_dim)


def cosw_mean(da, band):
    """cos(lat)-weighted mean over a latitude band."""
    sub = da.sel(lat=slice(band[0], band[1]))
    if sub['lat'].size == 0:
        raise ValueError(f'No grid cells in band {band}')
    return sub.weighted(np.cos(np.deg2rad(sub['lat']))).mean('lat')


def prep(ds, varname):
    """Common preparation: hPa, sorted lat, zonal mean, year range, DJF."""
    if float(ds['plev'].max()) > 1100:
        ds = ds.assign_coords(plev=ds['plev'] / 100.0)
    ds = ds.sortby('lat').mean(dim='lon')
    ds = ds.where((ds.time.dt.year >= YEARS[0]) &
                  (ds.time.dt.year <= YEARS[1]), drop=True)
    return djf(ds[varname])


def era5_files_through(subdir, last_year):
    """ERA5 monthly files with year <= last_year, from the YYYY-MM stem.

    Needed because post-2024 CDS downloads use a different time coordinate
    name, and open_mfdataset must align coordinates before any time-based
    filtering can happen.  So the exclusion has to be at the file level.
    """
    keep, drop = [], []
    for f in sorted(glob(f'{subdir}/*.nc')):
        stem = f.split('/')[-1].rsplit('.nc', 1)[0]
        year = int(stem.split('.')[-1].split('-')[0])
        (keep if year <= last_year else drop).append(f)
    if drop:
        print(f'  [ERA5] excluding {len(drop)} file(s) after {last_year}')
    return keep


# ==========================================================================
# Loading
# ==========================================================================

def load_era5(field):
    """field is 't' or 'u'; returns DJF (time, plev, lat)."""
    subdir = f'{ERA5_ROOT}/{field}'
    files = era5_files_through(subdir, ERA_YEAR_END)
    if not files:
        raise FileNotFoundError(f'ERA5: no files <= {ERA_YEAR_END} in {subdir}')

    ds = xr.open_mfdataset(files, combine='by_coords',
                           drop_variables=['expver', 'number'], parallel=False)
    if 'valid_time' in ds.coords:
        ds = ds.rename({'valid_time': 'time'})
    ds['time'] = ds['time'].astype('datetime64[ns]')
    ds = ds.rename({'latitude': 'lat', 'longitude': 'lon', 'level': 'plev'})
    return prep(ds, field)


def load_model(model_path, member, field):
    """field is 'ta' or 'ua'; returns DJF (time, plev, lat), or None."""
    dpath = model_path + MEMBER_SUBDIR.format(member=member, field=field)
    dfile = sorted(glob(f'{dpath}/*.nc'))
    if not dfile:
        print(f'  no {field} files at {dpath}/')
        return None
    ds = xr.open_mfdataset(dfile, combine='by_coords')
    return prep(ds, field)


# ==========================================================================
# Indices
# ==========================================================================

def delta_t(ta):
    """Pressure-weighted over STRAT_LEVS, then warm band minus polar band."""
    ta = ta.sel(plev=STRAT_LEVS, method='nearest')
    ta = p_weighted_mean(ta)
    return cosw_mean(ta, WARM_BAND) - cosw_mean(ta, POLAR_BAND)


def delta_u(ua):
    """u(U_PLEV_TOP) minus u(U_PLEV_BOT), cos-weighted over U_BAND."""
    ua = cosw_mean(ua, U_BAND)
    return (ua.sel(plev=U_PLEV_TOP, method='nearest') -
            ua.sel(plev=U_PLEV_BOT, method='nearest'))


def neff(residuals):
    """Effective sample size from residual autocorrelation.

    n_eff = n / (1 + 2 * sum(rho_k)), summing lags until the ACF falls
    below the ~95% noise threshold 2/sqrt(n).
    """
    n = len(residuals)
    threshold = 2.0 / np.sqrt(n)
    acf_sum = 0.0
    for lag in range(1, n):
        r, _ = pearsonr(residuals[:-lag], residuals[lag:])
        if abs(r) < threshold:
            break
        acf_sum += r
    return min(max(float(n / (1 + 2 * acf_sum)), 2.0), float(n))


# ==========================================================================
# Build the sample
# ==========================================================================

rows = []

print('Loading ERA5...')
dt = delta_t(load_era5('t')).values
du = delta_u(load_era5('u')).values
rows += [{'Model': 'ERA5', 'Member': 'ERA5', 'dT': a, 'dU': b}
         for a, b in zip(dt, du) if np.isfinite(a) and np.isfinite(b)]

for name, cfg in MODELS.items():
    print(f'Loading {name}...')
    for member in cfg['members']:
        ta = load_model(cfg['path'], member, 'ta')
        ua = load_model(cfg['path'], member, 'ua')
        if ta is None or ua is None:
            continue
        dt = delta_t(ta).values
        du = delta_u(ua).values
        rows += [{'Model': name, 'Member': member, 'dT': a, 'dU': b}
                 for a, b in zip(dt, du) if np.isfinite(a) and np.isfinite(b)]

df = pd.DataFrame(rows)
df['Group'] = df['Model'] + '/' + df['Member']

print('\nsamples per member:')
print(df.groupby(['Model', 'Member']).size().to_string())


# ==========================================================================
# Stats
# ==========================================================================

def fit(x, y, groups):
    """Least squares fit, standard error inflated for autocorrelation.

    Residual autocorrelation is estimated separately within each group --
    one ensemble member, i.e. one continuous DJF time series -- and the
    effective sample sizes are summed.  Estimating it on the concatenated
    residuals instead would let lag-k pairs straddle member boundaries,
    where successive values are independent.  That understates the ACF,
    overstates n_eff, and so understates the standard error.
    """
    slope, intercept, r, p, stderr = linregress(x, y)
    resid = y - (slope * x + intercept)

    groups = np.asarray(groups)
    ne = 0.0
    for g in pd.unique(groups):
        rg = resid[groups == g]
        ne += neff(rg) if len(rg) >= 3 else float(len(rg))
    ne = min(max(ne, 2.0), float(len(x)))

    return dict(slope=slope, intercept=intercept, r2=r ** 2, p=p,
                n=len(x), neff=ne, stderr=stderr)


stats = {}
for name in ['ERA5'] + list(MODELS):
    sub = df[df['Model'] == name]
    if len(sub) >= 3:
        stats[name] = fit(sub['dT'].values, sub['dU'].values,
                          sub['Group'].values)

# Pooled fit.  n_eff corrects for serial autocorrelation within each member
# but not for dependence between members of the same model, nor between the
# two models, which share components.
stats['ALL'] = fit(df['dT'].values, df['dU'].values, df['Group'].values)

def common_window(df, sources, mode='minmax'):
    los, his = [], []
    for s in sources:
        d = df.loc[df['Model'] == s, 'dT']
        if mode == 'p5p95':
            los.append(d.quantile(0.05)); his.append(d.quantile(0.95))
        else:
            los.append(d.min()); his.append(d.max())
    return max(los), min(his)

src_list = ['ERA5'] + list(MODELS)
lo_mm, hi_mm = common_window(df, src_list, 'minmax')
lo_pp, hi_pp = common_window(df, src_list, 'p5p95')

LO, HI = (lo_mm, hi_mm) if COMMON_WINDOW_MODE == 'minmax' else (lo_pp, hi_pp)
if HI <= LO:
    raise ValueError(f'empty common window [{LO:.2f}, {HI:.2f}] — sources barely overlap')

print(f'\ncommon window  min/max : [{lo_mm:.2f}, {hi_mm:.2f}] K  (width {hi_mm - lo_mm:.2f})')
print(f'common window  p5/p95  : [{lo_pp:.2f}, {hi_pp:.2f}] K  (width {hi_pp - lo_pp:.2f})')
print(f'primary window ({COMMON_WINDOW_MODE}): using [{LO:.2f}, {HI:.2f}] K')

win = df[(df['dT'] >= LO) & (df['dT'] <= HI)]
for name in src_list:
    sub = win[win['Model'] == name]
    if len(sub) >= 3:
        stats[f'{name} (common)'] = fit(sub['dT'].values, sub['dU'].values,
                                        sub['Group'].values)
stats['ALL (common)'] = fit(win['dT'].values, win['dU'].values,
                            win['Group'].values)
THIN_NEFF = 25
for name in src_list + ['ALL']:
    s = stats.get(f'{name} (common)')
    if s and s['neff'] < THIN_NEFF:
        print(f'  [warn] {name} (common) n_eff={s["neff"]:.1f} < {THIN_NEFF} '
              f'-- interval wide, treat slope as weakly constrained')

print('\ndropped n in common window:')
for name in src_list:
    full = (df['Model'] == name).sum()
    kept = (win['Model'] == name).sum()
    print(f'  {name:<12} {full:>4} -> {kept:>4}  ({full - kept} dropped)')


table = pd.DataFrame([
    {'Source': k,
     'n': s['n'],
     'n_eff': round(s['neff'], 1),
     'slope': round(s['slope'], 3),
     '2 SE': round(2 * s['stderr'], 3),
     'r2': round(s['r2'], 3)}
    for k, s in stats.items()
])

print()
print(table.to_string(index=False))
print('\nn_eff is estimated within each ensemble member and summed. It does '
      'not account for\ndependence between members of the same model, or '
      'between models sharing components.')
table.to_csv(f'{OUTDIR}/thermal_wind_stats.csv', index=False)

# ==========================================================================
# Vortex-core wind values 
# ==========================================================================
# DJF-mean zonal-mean zonal wind at the canonical core (60 N, 10 hPa),
# with season-to-season std as the +/-.  Models pool their 3 members before
# the mean/std, matching how the ensemble climatology is reported.

def vortex_core(ua_djf, band=(60, 65), plev0=10):
    """DJF-mean +/- season-to-season std of u, cos-lat mean over `band` at plev0."""
    u = cosw_mean(ua_djf.sel(plev=plev0, method='nearest'), band)
    return float(u.mean('time')), float(u.std('time'))

core = {}
# ERA5
core['ERA5'] = vortex_core(load_era5('u'))
# models: concat members along time so mean/std pool all seasons
for name, cfg in MODELS.items():
    members = [load_model(cfg['path'], m, 'ua') for m in cfg['members']]
    members = [m for m in members if m is not None]
    ua_all = xr.concat(members, dim='time')
    core[name] = vortex_core(ua_all)

print('\n=== vortex core u(60N, 10 hPa), DJF mean +/- season std ===')
for name in ['CESM2-CAM6', 'ERA5', 'CESM2-WACCM']:
    m, s = core[name]
    print(f'  {name:14s} {m:5.1f} +/- {s:4.2f} m/s')
cam6, era5 = core['CESM2-CAM6'][0], core['ERA5'][0]
print(f'  CAM6 vs ERA5: {(cam6 - era5)/era5*100:.0f}% stronger')

# ==========================================================================
# Robustness: does detrending change the slope?
# ==========================================================================
# Detrend each member's dT and dU over its own DJF series (removing that
# realization's linear drift), then pool and refit a SINGLE slope per source --
# mirroring how the raw slope is built (pooled, not a mean of per-member fits).
# Checks the thermal-wind relationship is not an artifact of shared trends.

from scipy.signal import detrend as _detrend

def detrend_r(sub):
    """Pooled Pearson r after detrending each member (Group) independently."""
    dt_parts, du_parts = [], []
    for _, g in sub.groupby('Group', sort=False):
        if len(g) < 3:
            dt_parts.append(g['dT'].values)
            du_parts.append(g['dU'].values)
        else:
            dt_parts.append(_detrend(g['dT'].values))
            du_parts.append(_detrend(g['dU'].values))
    return np.corrcoef(np.concatenate(dt_parts),
                       np.concatenate(du_parts))[0, 1]

detrend_rows = []
for name in ['ERA5'] + list(MODELS):
    sub = df[df['Model'] == name]
    if len(sub) < 3:
        continue
    raw_r = np.sqrt(stats[name]['r2'])
    det_r = detrend_r(sub)
    detrend_rows.append({'Source': name,
                         'r_raw': round(raw_r, 3),
                         'r_detrend': round(det_r, 3),
                         'delta_r': round(det_r - raw_r, 3)})

detrend_table = pd.DataFrame(detrend_rows)
print('\n=== detrend robustness (pooled Pearson r, per-member detrend) ===')
print(detrend_table.to_string(index=False))
print(f"max |delta r| across sources: "
      f"{detrend_table['delta_r'].abs().max():.3f}")

# rank preservation: does the ordering of r across sources survive detrending?
raw_order = detrend_table.sort_values('r_raw', ascending=False)['Source'].tolist()
det_order = detrend_table.sort_values('r_detrend', ascending=False)['Source'].tolist()
print(f"r ranking raw:      {raw_order}")
print(f"r ranking detrend:  {det_order}")
print(f"ordering preserved: {raw_order == det_order}")

detrend_table.to_csv(f'{OUTDIR}/thermal_wind_detrend_check.csv', index=False)

# ==========================================================================
# Figure: scatter with the stats table beneath
# ==========================================================================

from matplotlib.gridspec import GridSpec

def band_label(b):
    return f'{b[0]}\u2013{b[1]}\u00b0N'


XLABEL = (f'$\\Delta T$ ({band_label(WARM_BAND)} \u2212 '
          f'{band_label(POLAR_BAND)}, {max(STRAT_LEVS)}\u2013'
          f'{min(STRAT_LEVS)} hPa) [K]')
YLABEL = (f'$\\Delta u$ ($u_{{{U_PLEV_TOP}}} - u_{{{U_PLEV_BOT}}}$, '
          f'{band_label(U_BAND)}) [m s$^{{-1}}$]')

 
SRC = ['ERA5'] + list(MODELS)   # ERA5, CESM2-WACCM, CESM2
 
# --- shared x-range for BOTH forest panels (explicit, not left to autoscale) ---
# Span every slope +/- 2 SE across full and common rows, then pad slightly.
_lo, _hi = [], []
for name in SRC:
    for suf in ('', ' (common)'):
        s = stats[name + suf]
        _lo.append(s['slope'] - 2 * s['stderr'])
        _hi.append(s['slope'] + 2 * s['stderr'])
FOREST_XLIM = (min(_lo) - 0.03, max(_hi) + 0.03)
 
fig = plt.figure(figsize=(11, 6.5))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.9, 1],
              hspace=0.18, wspace=0.28)
 
ax    = fig.add_subplot(gs[:, 0])                     # scatter, both rows
ax_ff = fig.add_subplot(gs[0, 1])                     # forest: full range
ax_fc = fig.add_subplot(gs[1, 1], sharex=ax_ff)       # forest: shared range
 
 
# ----------------------------- LEFT: scatter ------------------------------
for name in SRC:
    sub = df[df['Model'] == name]
    if sub.empty:
        continue
    x, y = sub['dT'].values, sub['dU'].values
    color = COLORS.get(name, 'gray')
    ax.scatter(x, y, s=20, color=color, alpha=0.4, edgecolors='none', zorder=2)
    ax.scatter(np.median(x), np.median(y), s=120, color=color,
               edgecolors='black', linewidths=0.8, zorder=5, label=name)
    s = stats[name]
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, s['slope'] * xs + s['intercept'], color=color,
            linewidth=2 if name == 'ERA5' else 1.5, zorder=3)
 
# shared-range window (hatched, to distinguish from the ERA5 CI band at right)
ax.axvspan(LO, HI, facecolor='none', edgecolor='gray', hatch='///',
           alpha=0.25, zorder=0, linewidth=0.0)
ax.axvline(LO, color='gray', lw=0.6, ls=':', alpha=0.5, zorder=1)
ax.axvline(HI, color='gray', lw=0.6, ls=':', alpha=0.5, zorder=1)
 
ax.axhline(0, color='black', linewidth=0.6, linestyle='--', alpha=0.3)
ax.axvline(0, color='black', linewidth=0.6, linestyle='--', alpha=0.3)
ax.set_xlabel(XLABEL, fontsize=10)
ax.set_ylabel(YLABEL, fontsize=10)
ax.set_xlim(0, 30)
ax.set_ylim(0, 40)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, fontsize=11, loc='upper left')
ax.set_facecolor('white')
 
 
# ----------------------------- RIGHT: forest ------------------------------
def draw_forest(axf, suffix, title):
    """suffix='' for full-range rows, ' (common)' for shared-range rows."""
    era = stats['ERA5' + suffix]
    e_s, e_se = era['slope'], era['stderr']
    axf.axvspan(e_s - 2 * e_se, e_s + 2 * e_se, color='gray', alpha=0.13, zorder=0)
    axf.axvline(e_s, color='black', ls='--', lw=1, zorder=1)
 
    ys = list(range(len(SRC), 0, -1))
    for name, y in zip(SRC, ys):
        s = stats[name + suffix]
        c = COLORS.get(name, 'gray')
        axf.errorbar(s['slope'], y, xerr=2 * s['stderr'], fmt='o',
                     color=c, mfc=c, mec='black', ms=11, mew=0.8,
                     capsize=4, elinewidth=2, zorder=3)
 
    axf.set_yticks(ys)
    axf.set_yticklabels(SRC, fontsize=11)
    axf.set_ylim(0.4, len(SRC) + 0.6)
    axf.tick_params(axis='y', length=0)
    axf.spines['top'].set_visible(False)
    axf.spines['right'].set_visible(False)
    axf.text(0.03, 0.9, title, transform=axf.transAxes,
             fontsize=11, style='italic')
 
 
draw_forest(ax_ff, '',          'Full range')
draw_forest(ax_fc, ' (common)', 'Shared range')
 
# lock BOTH forest panels to the identical x-range (explicit; do not rely on
# sharex alone, which can drift if a panel autoscales)
ax_ff.set_xlim(*FOREST_XLIM)
ax_fc.set_xlim(*FOREST_XLIM)
 
ax_fc.set_xlabel(r'Slope  $\Delta u\,/\,\Delta T$   [m s$^{-1}$ K$^{-1}$]',
                 fontsize=10)
plt.setp(ax_ff.get_xticklabels(), visible=False)   # hide top x labels (shared)
 
fig.patch.set_facecolor('white')
plt.savefig(f'{OUTDIR}/thermal_wind_scatter_forest.png', dpi=300,
            bbox_inches='tight', facecolor='white')
plt.show()
exit(1)

def band_label(b):
    return f'{b[0]}\u2013{b[1]}\u00b0N'


XLABEL = (f'$\\Delta T$ ({band_label(WARM_BAND)} \u2212 '
          f'{band_label(POLAR_BAND)}, {max(STRAT_LEVS)}\u2013'
          f'{min(STRAT_LEVS)} hPa) [K]')
YLABEL = (f'$\\Delta u$ ($u_{{{U_PLEV_TOP}}} - u_{{{U_PLEV_BOT}}}$, '
          f'{band_label(U_BAND)}) [m s$^{{-1}}$]')

table.to_csv(f'{OUTDIR}/thermal_wind_stats.csv', index=False)

fig, ax = plt.subplots(figsize=(7, 6.5))

for name in ['ERA5'] + list(MODELS):
    sub = df[df['Model'] == name]
    if sub.empty:
        continue
    x, y = sub['dT'].values, sub['dU'].values
    color = COLORS.get(name, 'gray')

    ax.scatter(x, y, s=20, color=color, alpha=0.4, edgecolors='none', zorder=2)
    ax.scatter(np.median(x), np.median(y), s=120, color=color,
               edgecolors='black', linewidths=0.8, zorder=5, label=name)

    s = stats[name]
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, s['slope'] * xs + s['intercept'], color=color,
            linewidth=2 if name == 'ERA5' else 1.5, zorder=3)

ax.axvspan(LO, HI, color='gray', alpha=0.07, zorder=0)
ax.axvline(LO, color='gray', lw=0.6, ls=':', alpha=0.5, zorder=1)
ax.axvline(HI, color='gray', lw=0.6, ls=':', alpha=0.5, zorder=1)

if DRAW_COMMON_LINES:
    xs = np.linspace(LO, HI, 50)
    for name in src_list:
        s = stats.get(f'{name} (common)')
        if s:
            ax.plot(xs, s['slope'] * xs + s['intercept'],
                    color=COLORS.get(name, 'gray'), lw=1.5, ls='--',
                    alpha=0.9, zorder=4)

ax.axhline(0, color='black', linewidth=0.6, linestyle='--', alpha=0.3)
ax.axvline(0, color='black', linewidth=0.6, linestyle='--', alpha=0.3)
ax.set_xlabel(XLABEL, fontsize=10)
ax.set_ylabel(YLABEL, fontsize=10)
ax.set_xlim(-7, 30)
ax.set_ylim(-10, 40)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, fontsize=11, loc='upper left')
ax.set_facecolor('white')


fig.patch.set_facecolor('white')
plt.tight_layout()
plt.savefig(f'{OUTDIR}/thermal_wind_scatter.png', dpi=300,
            bbox_inches='tight', facecolor='white')
plt.show()

SRC = ['ERA5'] + list(MODELS)   # ERA5, CESM2-WACCM, CESM2
 
fig_f, (ax_ff, ax_fc) = plt.subplots(
    2, 1, figsize=(4, 6.5), sharex=True,
    gridspec_kw={'hspace': 0.18})
 
 
def draw_forest(axf, suffix, title):
    """suffix='' for full-range rows, ' (common)' for shared-range rows."""
    era = stats['ERA5' + suffix]
    e_s, e_se = era['slope'], era['stderr']
    # ERA5 reference: dashed slope line + light 2 SE band, for THIS regime
    axf.axvspan(e_s - 2 * e_se, e_s + 2 * e_se, color='gray', alpha=0.13, zorder=0)
    axf.axvline(e_s, color='black', ls='--', lw=1, zorder=1)
 
    ys = list(range(len(SRC), 0, -1))          # SRC order, top to bottom
    for name, y in zip(SRC, ys):
        s = stats[name + suffix]
        c = COLORS.get(name, 'gray')
        axf.errorbar(s['slope'], y, xerr=2 * s['stderr'], fmt='o',
                     color=c, mfc=c, mec='black', ms=11, mew=0.8,
                     capsize=4, elinewidth=2, zorder=3)
 
    axf.set_yticks(ys)
    axf.set_yticklabels(SRC, fontsize=11)
    axf.set_ylim(0.4, len(SRC) + 0.6)
    axf.tick_params(axis='y', length=0)
    axf.spines['top'].set_visible(False)
    axf.spines['right'].set_visible(False)
    axf.text(0.03, 0.9, title, transform=axf.transAxes,
             fontsize=11, style='italic')
 
 
draw_forest(ax_ff, '',          'Full range')
draw_forest(ax_fc, ' (common)', 'Shared range')
 
ax_fc.set_xlabel(r'Slope  $\Delta u\,/\,\Delta T$   [m s$^{-1}$ K$^{-1}$]',
                 fontsize=10)
# ax_fc.set_xlim(0.85, 1.75)   # uncomment if autoscale clips the wide bars
 
fig_f.patch.set_facecolor('white')
plt.savefig(f'{OUTDIR}/thermal_wind_forest.png', dpi=300,
            bbox_inches='tight', facecolor='white')
plt.show()

