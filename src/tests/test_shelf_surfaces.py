import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipeline.depth import CameraIntrinsics, DepthSample
from pipeline.shelf_config import ShelfPersonDepthConfig, load_shelf_config
from pipeline.shelf_person_depth import sample_shelf_person_depth
from pipeline.shelf_regions import NormalizedPoint, ShelfDepthCell, ShelfDepthModel, ShelfRegion
from pipeline.shelf_surfaces import ShelfSurface
from pipeline.tracking import Track


def region():
    model = ShelfDepthModel(2, 1, 100, 100, .5,
        (ShelfDepthCell(0, 0, 2000, 0, 100, 1), ShelfDepthCell(1, 0, 2000, 0, 100, 1)),
        60, 1000, 100, 100, 50, 50, 'test')
    return ShelfRegion(1, tuple(NormalizedPoint(x, y) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]), depth_model=model)


class ShelfSurfaceTests(unittest.TestCase):
    def test_perpendicular_distance_inside_surface(self):
        match = ShelfSurface(region()).nearest((200, 0, 1500))
        self.assertAlmostEqual(match.distance_mm, 500)
        self.assertEqual(match.point_3d_mm, (200, 0, 2000))

    def test_outside_polygon_not_infinite_plane(self):
        match = ShelfSurface(region()).nearest((1500, 0, 2000))
        self.assertAlmostEqual(match.distance_mm, 520)

    def test_missing_cell_not_bridged(self):
        r = region()
        r = replace(r, depth_model=replace(r.depth_model, cells=r.depth_model.cells[:1]))
        match = ShelfSurface(r).nearest((500, 0, 2000))
        self.assertAlmostEqual(match.distance_mm, 520)

    def test_multiple_surfaces_and_concave_polygon(self):
        r = region()
        left = tuple(NormalizedPoint(x, y) for x, y in [(0, 0), (.3, 0), (.3, 1), (0, 1)])
        right = tuple(NormalizedPoint(x, y) for x, y in [(.7, 0), (1, 0), (1, 1), (.7, 1)])
        match = ShelfSurface(replace(r, polygon=left, additional_polygons=(right,))).nearest((600, 0, 1500))
        self.assertEqual(match.surface_index, 1)
        self.assertAlmostEqual(match.distance_mm, 500)
        concave = tuple(NormalizedPoint(x, y) for x, y in [(0, 0), (1, 0), (1, .3), (.3, .3), (.3, 1), (0, 1)])
        match = ShelfSurface(replace(r, polygon=concave)).nearest((500, 500, 2000))
        self.assertGreater(match.distance_mm, 800)

    def test_invalid_depth_and_invalid_person(self):
        r = region()
        self.assertIsNone(ShelfSurface(r).nearest((0, 0, float('nan'))))
        self.assertIsNone(ShelfSurface(r).nearest((0, 0, 0)))
        with self.assertRaises(ValueError):
            ShelfSurface(replace(r, depth_model=None))
        with self.assertRaises(ValueError):
            ShelfSurface(replace(r, depth_model=replace(r.depth_model, cells=())))

    def test_marker_free_config_and_live_observation(self):
        from live_synced_rgbd_streams import build_shelf_camera_observations
        from pipeline.shelf_api import build_shelf_camera_snapshot, shelf_camera_snapshot_payload
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'shelves.json'
            path.write_text(json.dumps({'schemaVersion': 3, 'shelves': [{'shelfId': 1}]}))
            config = load_shelf_config(path)
        self.assertEqual(config.shelves[0].all_marker_ids, ())
        state = SimpleNamespace(shelf_watching_config=config, shelf_surfaces={1: ShelfSurface(region())}, device_id='camera')
        track = Track(1, 20, 10, 80, 90, .9, status='TRACKED')
        sample = SimpleNamespace(point_3d_mm=(200, 0, 1500), depth_mm=1500, valid_pixel_count=100, roi=(35, 38, 65, 62), anchor_px=(50, 50))
        kwargs = dict(camera_index=0, state=state, processing_tracks=[track], shelf_person_depth_samples={1: sample}, visit_assignments={}, customer_ids_by_visit={}, host_synced_seconds=1, observed_at_unix_milliseconds=1000, rgb_sequence_number=1, depth_sequence_number=1)
        observations = build_shelf_camera_observations(**kwargs)
        self.assertEqual(len(observations), 1)
        self.assertIsNone(observations[0].anchor)
        self.assertAlmostEqual(observations[0].distance_mm, 500)
        snapshot = build_shelf_camera_snapshot(camera_index=0, device_id='camera', camera_role='observer', rgb_sequence_number=1, depth_sequence_number=1, host_synced_seconds=1, shelves=config.shelves, anchors_by_shelf={}, observations=observations, states_by_shelf={}, regions_by_shelf={1: region()})
        payload = shelf_camera_snapshot_payload(snapshot, age_milliseconds=0, status='active', include_observations=True)
        self.assertEqual(payload['shelves'][0]['distanceSource'], 'calibrated_surface')
        self.assertIsNone(payload['shelves'][0]['closest']['markerId'])
        state.shelf_surfaces = {}
        self.assertEqual(build_shelf_camera_observations(**kwargs), ())

    def test_torso_depth_preserved(self):
        intrinsics = CameraIntrinsics(fx=100, fy=100, cx=50, cy=50)
        track = Track(1, 20, 10, 80, 90, .9, status='TRACKED')
        depth = np.zeros((100, 100), dtype=np.uint16)
        depth[38:62, 35:65] = 2000
        config = ShelfPersonDepthConfig(min_valid_pixels=10, fallback_center_y_fractions=(.35,))
        sample = sample_shelf_person_depth(depth, track, intrinsics=intrinsics, config=config)
        self.assertEqual(sample.depth_mm, 2000)
        depth[:] = 0
        depth[28:36, 35:65] = 1750
        sample = sample_shelf_person_depth(depth, track, intrinsics=intrinsics, config=config)
        self.assertEqual(sample.depth_mm, 1750)
