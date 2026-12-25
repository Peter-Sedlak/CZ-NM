"""
CZ-NM Regional Historic Reanalysis Simulation Suite (`Regional/Historic/`).

Supports arbitrary relocatable domains anywhere on Earth driven by:
  - CERRA   (Europe, 5.5 km, 3-hourly, 1984-09-01 .. 2021-06-30 via Copernicus CDS API)
  - ERA5    (Global, 0.25 deg, 1h/3h,  1940-01-01 .. present via Google Cloud ARCO-ERA5 HTTPS or CDS)
  - 20CRv3  (Global, 1.0 deg, 3-hourly, 1836-01-01 .. 2015-12-31 [1806+ exp.] via NOAA PSL THREDDS NCSS)

Output NetCDFs feed directly into Regional/LES/run_les.py (--lbc_source cznm_nest) for 400 m historic LES zooms.
"""
