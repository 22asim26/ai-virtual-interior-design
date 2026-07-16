import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import image_module
from backend.services.workflow import WorkflowService


class RedesignQualityTests(unittest.TestCase):
    def test_quality_enhancement_reduces_flat_area_noise_and_keeps_edges(self) -> None:
        rng = np.random.default_rng(7)
        base = np.zeros((128, 256, 3), dtype=np.uint8)
        base[:, :128] = (184, 166, 145)
        base[:, 128:] = (92, 74, 58)
        noise = rng.normal(0, 18, size=(128, 128, 3))
        base[:, :128] = np.clip(base[:, :128].astype(np.float32) + noise, 0, 255).astype(np.uint8)

        service = WorkflowService.__new__(WorkflowService)
        enhanced = np.array(service._enhance_redesign_image_quality(Image.fromarray(base, mode="RGB")))

        before_patch = base[:, :110].astype(np.float32)
        after_patch = enhanced[:, :110].astype(np.float32)
        before_std = float((before_patch - before_patch.mean(axis=(0, 1), keepdims=True)).std())
        after_std = float((after_patch - after_patch.mean(axis=(0, 1), keepdims=True)).std())
        before_edge = abs(float(base[:, 126].mean()) - float(base[:, 129].mean()))
        after_edge = abs(float(enhanced[:, 126].mean()) - float(enhanced[:, 129].mean()))

        self.assertLess(after_std, before_std * 0.85)
        self.assertGreater(after_edge, before_edge * 0.8)

    def test_remote_edit_save_can_preserve_two_to_one_aspect(self) -> None:
        image = Image.new("RGB", (2048, 1024), (120, 110, 100))
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "edit.png"
            image_module._save_remote_image(
                image,
                str(output_path),
                target_width=image.width,
                target_height=image.height,
            )
            with Image.open(output_path) as saved:
                self.assertEqual(saved.size, image.size)

    def test_reference_preserving_variant_writes_clean_output_and_provider(self) -> None:
        image = Image.new("RGB", (256, 128), (184, 166, 145))
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "source.png"
            output_path = Path(temp_dir) / "variant.png"
            image.save(source_path)
            service = WorkflowService.__new__(WorkflowService)

            result_path = service._build_reference_preserving_redesign_variant(source_path, output_path)

            self.assertEqual(result_path, output_path)
            with Image.open(output_path) as saved:
                self.assertEqual(saved.size, image.size)
            self.assertEqual(output_path.with_name("variant.png.provider").read_text(encoding="utf-8"), "reference-preserved")

    def test_corrupted_redesign_variant_is_rejected(self) -> None:
        source = np.zeros((128, 256, 3), dtype=np.uint8)
        source[:, :128] = (184, 166, 145)
        source[:, 128:] = (92, 74, 58)
        generated = source.copy()
        yy, xx = np.indices((128, 128))
        checker = ((xx // 3 + yy // 3) % 2) * 46 - 23
        generated[:, :128] = np.clip(generated[:, :128].astype(np.int16) + checker[..., None], 0, 255).astype(np.uint8)

        service = WorkflowService.__new__(WorkflowService)

        self.assertTrue(
            service._is_unusable_redesign_variant(
                Image.fromarray(source, mode="RGB"),
                Image.fromarray(generated, mode="RGB"),
            )
        )


if __name__ == "__main__":
    unittest.main()
