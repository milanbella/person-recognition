"""Bounded shelf surfaces from the calibrated polygon/depth grid, never markers."""
from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.shelf_regions import ShelfRegion


@dataclass(frozen=True)
class SurfaceMatch:
    distance_mm: float
    point_3d_mm: tuple[float, float, float]
    surface_index: int
    cell_column: int
    cell_row: int


class ShelfSurface:
    def __init__(self, region: ShelfRegion) -> None:
        self.region = region
        self.patches = []
        model = region.depth_model
        if model is None:
            raise ValueError(f"Shelf {region.shelf_id} requires calibrated depth.")
        width, height = model.aligned_depth_width, model.aligned_depth_height
        for surface_index, polygon in enumerate(region.polygons):
            mask = np.zeros((height, width), dtype=np.uint8)
            vertices = np.array([
                (round(p.x * (width - 1)), round(p.y * (height - 1)))
                for p in polygon
            ], dtype=np.int32)
            cv2.fillPoly(mask, [vertices], 1)
            for cell in model.cells:
                z = cell.median_depth_mm
                if (not np.isfinite(z) or z <= 0 or cell.valid_sample_count <= 0
                        or cell.valid_fraction < model.minimum_valid_fraction):
                    continue
                x1, x2 = round(cell.column * width / model.columns), round((cell.column + 1) * width / model.columns)
                y1, y2 = round(cell.row * height / model.rows), round((cell.row + 1) * height / model.rows)
                contours, _ = cv2.findContours(mask[y1:y2, x1:x2], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if len(contour) < 3:
                        continue
                    xy = contour[:, 0, :].astype(np.float64)
                    xy[:, 0] = (xy[:, 0] + x1 - model.intrinsics_cx) * z / model.intrinsics_fx
                    xy[:, 1] = (xy[:, 1] + y1 - model.intrinsics_cy) * z / model.intrinsics_fy
                    self.patches.append((xy, z, surface_index, cell.column, cell.row))
        if not self.patches:
            raise ValueError(f"Shelf {region.shelf_id} has no usable calibrated surface patches.")

    def nearest(self, point: tuple[float, float, float]) -> SurfaceMatch | None:
        person = np.asarray(point, dtype=np.float64)
        if person.shape != (3,) or not np.all(np.isfinite(person)) or person[2] <= 0:
            return None
        best = None
        # Each grid cell supplies a constant-depth bounded patch. Never bridge
        # missing cells or extrapolate a shelf plane outside its drawn polygon.
        for xy, z, surface_index, column, row in self.patches:
            if cv2.pointPolygonTest(xy.astype(np.float32), tuple(person[:2]), False) >= 0:
                closest = person[:2]
            else:
                edges = np.roll(xy, -1, axis=0) - xy
                lengths = np.sum(edges * edges, axis=1)
                t = np.clip(np.sum((person[:2] - xy) * edges, axis=1) / np.maximum(lengths, 1e-12), 0, 1)
                candidates = xy + t[:, None] * edges
                closest = candidates[np.argmin(np.sum((candidates - person[:2]) ** 2, axis=1))]
            target = (float(closest[0]), float(closest[1]), float(z))
            distance = float(np.linalg.norm(person - target))
            if best is None or distance < best.distance_mm:
                best = SurfaceMatch(distance, target, surface_index, column, row)
        return best
