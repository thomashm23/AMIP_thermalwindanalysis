"""Data locations for the scripts in this repository.

Set these three folders once, either by editing the defaults below or with
environment variables, e.g.  export AMIP_RAW_DIR=/path/to/archive
"""
import os

# Raw model output and reanalysis archive (CMIP6/..., reanalysis/ERA5/...)
RAW_DIR = os.environ.get("AMIP_RAW_DIR", "/path/to/raw_data")
# Intermediate files the scripts write and read back (pickles, netCDF)
DATA_DIR = os.environ.get("AMIP_DATA_DIR", "/path/to/processed_data")
# Figures
OUT_DIR = os.environ.get("AMIP_OUT_DIR", "/path/to/figures")
