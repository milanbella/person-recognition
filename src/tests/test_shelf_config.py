import json
import tempfile
import unittest
from pathlib import Path

from pipeline.shelf_config import (
    config_for_calibrated_shelves,
    load_shelf_config,
    validate_shelf_config_for_live_cameras,
)


def _payload() -> dict:
    return {
        "schemaVersion": 2,
        "arucoDictionary": "DICT_4X4_50",
        "markerSizeMm": 80,
        "defaults": {
            "approachDistanceMm": 900,
            "departureDistanceMm": 1100,
        },
        "shelves": [
            {
                "shelfId": 1,
                "label": "Drinks",
                "markerId": 10,
            }
        ],
    }


class ShelfConfigTests(unittest.TestCase):
    def test_polygons_define_shelves_and_preserve_optional_tuning(self):
        payload = _payload()
        config = self._load(payload)
        resolved = config_for_calibrated_shelves(config, [7, 1])
        self.assertEqual([s.shelf_id for s in resolved.shelves], [7, 1])
        self.assertEqual(resolved.shelves[0].label, "Shelf 7")
        self.assertEqual(resolved.shelves[0].departure_distance_mm, 1100)
        self.assertEqual(resolved.shelves[1].label, "Drinks")
        self.assertEqual(resolved.shelves[1].marker_id, -1)
        self.assertEqual(len(config_for_calibrated_shelves(config, [7]).shelves), 1)

    def test_optional_missing_catalog_and_empty_schema_three(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "missing.json"
            config = load_shelf_config(path, optional=True)
            self.assertEqual(config_for_calibrated_shelves(config, [7]).shelves[0].label, "Shelf 7")
            with self.assertRaises(FileNotFoundError):
                load_shelf_config(path)
            path.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid shelf configuration"):
                load_shelf_config(path, optional=True)
        self.assertEqual(self._load({"schemaVersion": 3}).shelves, ())

    def test_invalid_calibrated_ids_rejected(self):
        config = self._load({"schemaVersion": 3})
        for ids in ([7, 7], [-1], [True], [1.5]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                config_for_calibrated_shelves(config, ids)

    def _load(self, payload: dict):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "shelves.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            return load_shelf_config(path)

    def test_loads_defaults_and_torso_depth_settings(self) -> None:
        config = self._load(_payload())
        self.assertEqual(config.shelves[0].approach_distance_mm, 900)
        self.assertEqual(config.person_depth.center_y_fraction, 0.5)
        self.assertEqual(config.person_depth.width_fraction, 0.3)

    def test_label_is_optional(self) -> None:
        payload = _payload()
        del payload["shelves"][0]["label"]

        config = self._load(payload)

        self.assertEqual(config.shelves[0].label, "Shelf 1")

    def test_loads_multiple_markers_for_one_shelf(self) -> None:
        payload = _payload()
        del payload["shelves"][0]["markerId"]
        payload["shelves"][0]["markerIds"] = [10, 13]

        config = self._load(payload)

        self.assertEqual(config.shelves[0].marker_id, 10)
        self.assertEqual(config.shelves[0].all_marker_ids, (10, 13))

    def test_rejects_both_marker_fields(self) -> None:
        payload = _payload()
        payload["shelves"][0]["markerIds"] = [10, 13]

        with self.assertRaisesRegex(ValueError, "both markerId and markerIds"):
            self._load(payload)

    def test_rejects_marker_reused_by_another_shelf(self) -> None:
        payload = _payload()
        payload["shelves"].append({"shelfId": 2, "markerIds": [11, 10]})

        with self.assertRaisesRegex(ValueError, "Duplicate markerId"):
            self._load(payload)

    def test_rejects_reserved_door_marker(self) -> None:
        payload = _payload()
        payload["shelves"][0]["markerId"] = 3
        with self.assertRaisesRegex(ValueError, "reserved door"):
            self._load(payload)

    def test_rejects_unknown_fields(self) -> None:
        payload = _payload()
        payload["shelves"][0]["typoThreshold"] = 100
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            self._load(payload)

    def test_rejects_invalid_threshold_order(self) -> None:
        payload = _payload()
        payload["shelves"][0]["approachDistanceMm"] = 1200
        with self.assertRaisesRegex(ValueError, "departureDistanceMm"):
            self._load(payload)

    def test_validates_live_camera_and_role(self) -> None:
        config = self._load(_payload())
        with self.assertRaisesRegex(ValueError, "at least one observer-capable"):
            validate_shelf_config_for_live_cameras(
                config,
                camera_device_ids=["camera-a"],
                observer_capable_device_ids=set(),
            )

    def test_loads_legacy_camera_assignments_without_retaining_them(self) -> None:
        payload = _payload()
        payload["schemaVersion"] = 1
        payload["shelves"][0]["cameraDeviceIds"] = ["camera-a"]

        config = self._load(payload)

        self.assertEqual(config.schema_version, 1)
        self.assertFalse(hasattr(config.shelves[0], "camera_device_ids"))

    def test_schema_two_rejects_camera_assignments(self) -> None:
        payload = _payload()
        payload["shelves"][0]["cameraDeviceIds"] = ["camera-a"]

        with self.assertRaisesRegex(ValueError, "unknown fields"):
            self._load(payload)


if __name__ == "__main__":
    unittest.main()
