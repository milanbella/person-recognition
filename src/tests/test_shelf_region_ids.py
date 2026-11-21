import tempfile
import unittest
from pathlib import Path

from calibrate_shelf_regions import resolve_calibration_shelf_ids


class ShelfRegionIdTests(unittest.TestCase):
    def test_explicit_ids_do_not_require_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                resolve_calibration_shelf_ids([7, 1, 2, 3], Path(directory) / "absent.json"),
                [7, 1, 2, 3],
            )

    def test_invalid_or_missing_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for ids in (None, [], [7, 7], [-1]):
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    resolve_calibration_shelf_ids(ids, Path(directory) / "absent.json")
