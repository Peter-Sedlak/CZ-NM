"""
CZ-NM Regional - Pan-European Data Assimilation Suite (`src.da`)
Includes:
- Pan-European Observation Ingestor (`PanEuropeanObsIngestor`, `ObsBundle`):
  Weather stations (DWD International SYNOP BUFR + NOAA AWC METAR),
  Radiosondes (DWD TEMP BUFR + NOAA IGRA2 fallback),
  Radar Composites (DWD ODIM_H5 dmax + RainViewer pan-European mosaic).
- GPU Matrix-Free 3DVar Solver (`GPU3DVarEngine`):
  Control-variable U-transform (dx = B^{1/2} v) with terrain-aware
  self-adjoint horizontal diffusion, vertical correlation, hydrostatic
  pressure balance, and Davies lateral-rim preservation.
"""

from src.da.obs_ingestor import PanEuropeanObsIngestor, ObsBundle, LambertProjector
from src.da.var3d import GPU3DVarEngine
from src.da.radar_lhn import RadarLHNEngine

__all__ = [
    "PanEuropeanObsIngestor",
    "ObsBundle",
    "LambertProjector",
    "GPU3DVarEngine",
    "RadarLHNEngine",
]
