# AMIP Thermal Wind Analysis

Analysis scripts for the manuscript on stratospheric temperature-gradient and polar vortex biases in low- and high-top CESM2 configurations.

## Scripts
## 'All_horizonal.py:'
Generates the stratospheric temperature-gradient panels (Figure 1d–f) and their
legend. For each source (ERA5, CESM2-CAM6, CESM2-WACCM6) it computes the
month-length-weighted DJF seasonal mean, takes a pressure-weighted vertical mean
over 70–10 hPa, and reduces to a zonal-mean temperature profile in latitude. The
bulk meridional gradient ΔT is defined as the difference between cosine-latitude-
weighted means over the midlatitude (45–55°N) and polar (75–85°N) bands, drawn as
a secant on each panel. All band and level definitions are set in the CONFIG block
at the top of the file; changing a band edge there updates the shading, the plotted
points, the secant, the vortex-core line, and the axis labels together. Prints the
ΔT index table to stdout and saves the panel figure and a standalone legend.

###'jet_structure_all.py:' 
Generates the zonal-mean zonal-wind cross-sections (Figure 1a–c): filled
latitude–pressure contours of the DJF climatological zonal wind ū for ERA5,
CESM2-CAM6, and CESM2-WACCM6. For each source it computes the month-length-
weighted DJF seasonal mean (complete seasons only) and the ensemble mean across
the three members, over 0–90°N and 1000–10 hPa. The zero-wind contour is outlined,
the 45–55°N and 75–85°N index-band edges are marked with dotted verticals, and a
horizontal line at 70 hPa marks the top of the layer over which the zonal-wind
index is averaged. Colour scaling is a diverging map centred on zero (TwoSlopeNorm).
Panel geometry matches the temperature-gradient figure so the two rows stack. Saves
the cross-section figure and prints the per-source vortex-core (u) index to stdout.

'scatter.py:'
The main analysis script. Builds the per-season (ΔT, Δu) sample for ERA5,
CESM2-CAM6, and CESM2-WACCM6, fits the thermal-wind regressions, and produces
Figure 2, Table 1, and the reported vortex-core wind values. For each DJF season
it computes ΔT (pressure-weighted over 70–10 hPa, cosine-weighted 45–55°N mean
minus 75–85°N mean) and Δu (u at 10 hPa minus 70 hPa, cosine-weighted over the
60–65°N vortex band). Fits a least-squares slope per source and pooled, with
standard errors inflated for residual autocorrelation via an effective sample size
estimated within each ensemble member, and re-fits over the shared ΔT interval
common to all three sources. Also computes the vortex-core wind (DJF mean ±
season-to-season standard deviation at 60–65°N, 10 hPa) and a detrending
robustness check (pooled correlation before and after per-member linear
detrending). Writes the regression table, detrend check, and vortex-core values to
CSV, prints them to stdout, and saves the combined scatter-and-forest figure
(Figure 2).

## Requirements
OBPython 3.8.5
numpy==1.21.5
pandas==1.3.5
scipy==1.7.3
xarray==0.20.2
matplotlib==3.2.0
netCDF4==1.5.8
dask==2021.11.2

## Data
The scripts read CESM2 AMIP output (CAM6 and WACCM6, members r1i1p1f1–r3i1p1f1)
and ERA5 reanalysis, 1979–2014, on the standard CMIP6 pressure levels.
- CESM2-CAM6: NCAR GDEX, https://doi.org/10.26024/800d-nj44
- CESM2-WACCM6: ESGF, https://esgf-node.llnl.gov/search/cmip6/
- ERA5: Copernicus Climate Data Store
Data and output paths are hardcoded near the top of each script (MODELS, ERA5_ROOT,
OUTDIR / OUTFILE) and must be edited to local locations.