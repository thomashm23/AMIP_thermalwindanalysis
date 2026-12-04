# AMIP Thermal Wind Analysis

Analysis scripts for:

> Thomas, H., Russell, J., Stouffer, R., & Lofverstrom, M. Stratospheric
> temperature-gradient bias organizes polar vortex bias via thermal wind
> balance in low- and high-top CESM2 configurations. *Geophysical Research
> Letters*, in review.

The scripts compare the winter (DJF) stratospheric polar vortex in two CESM2
configurations, low-top CAM6 and high-top WACCM6, run in AMIP mode with
observed sea surface temperatures and sea ice, against ERA5. They show that
both configurations' vortex biases fall on a shared relationship with the
stratospheric meridional temperature gradient, as expected from thermal wind
balance.

## Scripts

### `scatter.py`

The main analysis script. Builds the per-season (ΔT, Δu) sample for ERA5,
CESM2-CAM6 and CESM2-WACCM6, fits the thermal-wind regressions, and produces
Figure 2, Table 1 and the reported vortex-core wind values.

For each DJF season it computes ΔT (pressure-weighted over 70–10 hPa,
cosine-weighted 45–55°N mean minus 75–85°N mean) and Δu (u at 10 hPa minus
70 hPa, cosine-weighted over the 60–65°N vortex band). It fits a least-squares
slope per source and pooled, with standard errors inflated for residual
autocorrelation via an effective sample size estimated within each ensemble
member, and re-fits over the ΔT interval common to all three sources. It also
computes the vortex-core wind (DJF mean ± season-to-season standard deviation
at 60–65°N, 10 hPa) and a detrending robustness check (pooled correlation
before and after per-member linear detrending). Writes the regression table,
detrend check and vortex-core values to CSV, prints them, and saves the
combined scatter-and-forest figure (Figure 2).

### `all_horizonal.py`

Generates the stratospheric temperature-gradient panels (Figure 1d–f) and
their legend. For each source it computes the month-length-weighted DJF mean,
takes a pressure-weighted vertical mean over 70–10 hPa, and reduces it to a
zonal-mean temperature profile in latitude. The bulk meridional gradient ΔT is
the difference between cosine-latitude-weighted means over the midlatitude
(45–55°N) and polar (75–85°N) bands, drawn as a secant on each panel. All band
and level definitions are set in the `CONFIG` block at the top of the file;
changing a band edge there updates the shading, points, secant, vortex-core
line and axis labels together. Prints the ΔT index table and saves the panel
figure and a standalone legend.

### `jet_structure_all.py`

Generates the zonal-mean zonal-wind cross-sections (Figure 1a–c): filled
latitude–pressure contours of the DJF climatological zonal wind for ERA5,
CESM2-CAM6 and CESM2-WACCM6, averaged over complete seasons and across the
three ensemble members, over 0–90°N and 1000–10 hPa. The zero-wind contour is
outlined, the 45–55°N and 75–85°N band edges are marked with dotted lines, and
a horizontal line at 70 hPa marks the bottom of the layer over which the
zonal-wind index is averaged. Uses a diverging colour map centred on zero. Panel geometry matches the
temperature-gradient figure so the two rows stack. Saves the figure and prints
the vortex-core wind index for each source.

## Setup

Data locations are set once in `config.py`, either by editing the defaults or
with environment variables:

```bash
export AMIP_RAW_DIR=/path/to/raw_data   # contains CMIP6/... and reanalysis/ERA5/...
export AMIP_OUT_DIR=/path/to/figures
```

Then run each script with Python, for example `python scatter.py`.

## Requirements

Python 3.8.5 with:

```
numpy==1.21.5
pandas==1.3.5
scipy==1.7.3
xarray==0.20.2
matplotlib==3.2.0
netCDF4==1.5.8
dask==2021.11.2
```

## Data

The scripts read CESM2 AMIP output (CAM6 and WACCM6, members r1i1p1f1–r3i1p1f1)
and ERA5 reanalysis, 1979–2014, on the standard CMIP6 pressure levels.

- CESM2-CAM6: NCAR GDEX, https://doi.org/10.26024/800d-nj44
- CESM2-WACCM6: ESGF, https://esgf-node.llnl.gov/search/cmip6/
- ERA5: [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)

## License

MIT. See [LICENSE](LICENSE).
