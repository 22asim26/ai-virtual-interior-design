import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import image_module


class RemoveBgIntegrationTests(unittest.TestCase):
    def test_prepare_asset_image_uses_remove_bg_when_configured(self) -> None:
        source = Image.new("RGB", (64, 64), (245, 245, 245))
        for x in range(20, 44):
            for y in range(20, 44):
                source.putpixel((x, y), (200, 40, 40))

        response_image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        for x in range(18, 46):
            for y in range(18, 46):
                response_image.putpixel((x, y), (200, 40, 40, 255))
        payload = BytesIO()
        response_image.save(payload, format="PNG")

        fake_response = Mock()
        fake_response.content = payload.getvalue()
        fake_response.raise_for_status = Mock()

        with patch.object(image_module.config, "USE_REMOVE_BG", True), patch.object(
            image_module.config, "REMOVE_BG_API_KEY", "test-key"
        ), patch("image_module.requests.post", return_value=fake_response) as post:
            result = image_module.prepare_asset_image(source)

        self.assertTrue(post.called)
        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.getpixel((0, 0))[3], 0)
        self.assertGreater(result.getbbox()[2], result.getbbox()[0])

    def test_prepare_asset_image_falls_back_to_local_heuristic(self) -> None:
        source = Image.new("RGB", (64, 64), (240, 240, 240))
        for x in range(20, 44):
            for y in range(20, 44):
                source.putpixel((x, y), (45, 70, 110))

        with patch.object(image_module.config, "USE_REMOVE_BG", True), patch.object(
            image_module.config, "REMOVE_BG_API_KEY", "test-key"
        ), patch("image_module.requests.post", side_effect=RuntimeError("network down")):
            result = image_module.prepare_asset_image(source)

        self.assertEqual(result.mode, "RGBA")
        self.assertLess(result.size[0], source.size[0])
        self.assertLess(result.size[1], source.size[1])
        self.assertGreater(int(np.count_nonzero(np.array(result.getchannel("A")) > 0)), 0)

    def test_prepare_asset_image_checks_backup_keys_in_order(self) -> None:
        source = Image.new("RGB", (48, 48), (250, 250, 250))
        response_image = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
        for x in range(14, 34):
            for y in range(14, 34):
                response_image.putpixel((x, y), (40, 120, 180, 255))
        payload = BytesIO()
        response_image.save(payload, format="PNG")
        calls = []

        def fake_post(url, headers=None, files=None, data=None, timeout=None):  # type: ignore[no-untyped-def]
            calls.append(headers["X-Api-Key"])
            if len(calls) == 1:
                raise RuntimeError("first key failed")
            fake_response = Mock()
            fake_response.content = payload.getvalue()
            fake_response.raise_for_status = Mock()
            return fake_response

        with patch.object(image_module.config, "USE_REMOVE_BG", True), patch.object(
            image_module.config, "REMOVE_BG_API_KEYS", ("key-1", "key-2")
        ), patch.object(image_module.config, "REMOVE_BG_API_KEY", "key-1"), patch("image_module.requests.post", side_effect=fake_post):
            result = image_module.prepare_asset_image(source)

        self.assertEqual(calls[:2], ["key-1", "key-2"])
        self.assertGreater(int(np.count_nonzero(np.array(result.getchannel("A")) > 0)), 0)


if __name__ == "__main__":
    unittest.main()
