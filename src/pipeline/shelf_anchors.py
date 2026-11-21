"""Legacy evidence record for reading historical anchor-based snapshots.

There is no marker detection, calibration, file loader or distance path here.
New live observations use shelf_surfaces.SurfaceMatch instead.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ShelfAnchor:
    shelf_id: int
    marker_id: int
    device_id: str
    point_3d_mm: tuple[float, float, float]
    sample_count: int
    rms_spread_mm: float
    updated_at_unix_milliseconds: int
    source: str
