import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils


class ProjectionRoundTripTests(unittest.TestCase):
    def test_frame_point_projection_is_not_mirrored(self) -> None:
        left_x, _ = utils.frame_point_to_equirectangular(
            20,
            60,
            200,
            120,
            yaw=0.0,
            pitch=0.0,
            fov=90.0,
            panorama_width=360,
            panorama_height=180,
        )
        right_x, _ = utils.frame_point_to_equirectangular(
            180,
            60,
            200,
            120,
            yaw=0.0,
            pitch=0.0,
            fov=90.0,
            panorama_width=360,
            panorama_height=180,
        )
        self.assertLess(left_x, 180)
        self.assertGreater(right_x, 180)

    def test_left_side_mask_stays_on_left_after_round_trip(self) -> None:
        mask = np.zeros((120, 200), dtype=np.uint8)
        mask[30:90, 12:62] = 255
        panorama = utils.perspective_mask_to_equirectangular(
            mask,
            yaw=0.0,
            pitch=0.0,
            fov=90.0,
            panorama_width=360,
            panorama_height=180,
        )
        remapped = utils.equirectangular_to_perspective(
            panorama,
            yaw=0.0,
            pitch=0.0,
            fov=90.0,
            width=200,
            height=120,
        )
        left_total = int(remapped[:, :100].sum())
        right_total = int(remapped[:, 100:].sum())
        self.assertGreater(left_total, right_total)
        self.assertGreater(int(remapped.sum()), 0)

    def test_top_side_mask_stays_on_top_after_round_trip(self) -> None:
        mask = np.zeros((120, 200), dtype=np.uint8)
        mask[12:42, 50:150] = 255
        panorama = utils.perspective_mask_to_equirectangular(
            mask,
            yaw=15.0,
            pitch=-10.0,
            fov=80.0,
            panorama_width=360,
            panorama_height=180,
        )
        remapped = utils.equirectangular_to_perspective(
            panorama,
            yaw=15.0,
            pitch=-10.0,
            fov=80.0,
            width=200,
            height=120,
        )
        top_total = int(remapped[:60, :].sum())
        bottom_total = int(remapped[60:, :].sum())
        self.assertGreater(top_total, bottom_total)
        self.assertGreater(int(remapped.sum()), 0)


if __name__ == "__main__":
    unittest.main()
