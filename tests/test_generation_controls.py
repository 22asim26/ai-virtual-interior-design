import json
import sys
import time
import unittest
import tempfile
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import image_module
from backend.services.workflow import REDESIGN_VARIANT_PROVIDER, WorkflowService


def _never_put(queue) -> None:  # type: ignore[no-untyped-def]
    time.sleep(1.0)


class GenerationControlTests(unittest.TestCase):
    def test_run_in_process_times_out(self) -> None:
        with self.assertRaises(TimeoutError):
            image_module.run_in_process(_never_put, timeout_seconds=0.1)

    def test_design_generation_does_not_fall_back_to_local_when_remote_fails(self) -> None:
        class DummyQueue:
            def __init__(self) -> None:
                self.items = []

            def put(self, value) -> None:  # type: ignore[no-untyped-def]
                self.items.append(value)

        queue = DummyQueue()
        with patch.object(image_module.config, "USE_REMOTE_IMAGE", True), patch.object(
            image_module, "_generate_with_huggingface", side_effect=RuntimeError("remote failed")
        ), patch.object(image_module, "_load_image_dependencies", side_effect=AssertionError("local load should not run")):
            with self.assertRaises(RuntimeError):
                image_module._generate_design_image_worker(
                    queue,
                    prompt="Test design",
                    design_type="interior",
                    output_path=str(ROOT / "tmp_design.png"),
                    model_dir=str(ROOT / "models" / "stable-diffusion"),
                    demo=False,
                    target_width=128,
                    target_height=64,
                    allow_local_fallback=False,
                )

        self.assertEqual(queue.items, [])

    def test_design_generation_uses_gemini_after_huggingface_failure(self) -> None:
        class DummyQueue:
            def __init__(self) -> None:
                self.items = []

            def put(self, value) -> None:  # type: ignore[no-untyped-def]
                self.items.append(value)

        queue = DummyQueue()
        output_path = str(ROOT / "tmp_design_gemini.png")
        with patch.object(image_module.config, "USE_REMOTE_IMAGE", True), patch.object(
            image_module.config, "USE_GEMINI_IMAGE", True
        ), patch.object(image_module, "_generate_with_huggingface", side_effect=RuntimeError("hf failed")), patch.object(
            image_module, "_generate_with_gemini", return_value=output_path
        ) as mocked_gemini:
            image_module._generate_design_image_worker(
                queue,
                prompt="Test design",
                design_type="interior",
                output_path=output_path,
                model_dir=None,
                demo=False,
                target_width=128,
                target_height=64,
                allow_local_fallback=False,
            )

        self.assertEqual(queue.items, [output_path])
        mocked_gemini.assert_called_once()

    def test_design_generation_error_includes_provider_details(self) -> None:
        class DummyQueue:
            def put(self, value) -> None:  # type: ignore[no-untyped-def]
                raise AssertionError("queue.put should not be reached")

        queue = DummyQueue()
        with patch.object(image_module.config, "USE_REMOTE_IMAGE", True), patch.object(
            image_module.config, "USE_GEMINI_IMAGE", False
        ), patch.object(image_module, "_generate_with_huggingface", side_effect=StopIteration()):
            with self.assertRaisesRegex(RuntimeError, "huggingface: StopIteration"):
                image_module._generate_design_image_worker(
                    queue,
                    prompt="Test design",
                    design_type="interior",
                    output_path=str(ROOT / "tmp_design_error.png"),
                    model_dir=None,
                    demo=False,
                    target_width=128,
                    target_height=64,
                    allow_local_fallback=False,
                )

    def test_match_redesign_sample_selects_expected_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            redesign_root = root / "redesign data"
            inputs_dir = redesign_root / "inputs"
            outputs_dir = redesign_root / "outputs"
            inputs_dir.mkdir(parents=True, exist_ok=True)
            (outputs_dir / "1").mkdir(parents=True, exist_ok=True)
            (outputs_dir / "2").mkdir(parents=True, exist_ok=True)

            Image.new("RGB", (160, 90), (230, 210, 190)).save(inputs_dir / "1.jpg")
            second = Image.new("RGB", (160, 90), (30, 35, 40))
            for x in range(20, 140):
                for y in range(20, 70):
                    second.putpixel((x, y), (220, 80, 60))
            second.save(inputs_dir / "2.jpg")

            query = Image.new("RGB", (160, 90), (28, 33, 38))
            for x in range(22, 138):
                for y in range(18, 72):
                    query.putpixel((x, y), (218, 82, 58))
            query_path = root / "query.jpg"
            query.save(query_path)

            service = WorkflowService.__new__(WorkflowService)
            with patch.object(service, "_redesign_dataset_root", return_value=redesign_root):
                match = service._match_redesign_sample(query_path)

            self.assertIsNotNone(match)
            self.assertEqual(match["sample_id"], "2")

    def test_generate_project_variants_rejects_unmatched_redesign_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "source.jpg"
            Image.new("RGB", (256, 128), (10, 20, 30)).save(source_path)

            service = WorkflowService.__new__(WorkflowService)
            service.repository = SimpleNamespace(root_dir=root)
            service.supervisor = SimpleNamespace(claim=lambda *args, **kwargs: nullcontext())
            service._variant_batch_lock = threading.Lock()

            with patch.object(service, "_match_redesign_sample", return_value=None):
                with self.assertRaisesRegex(ValueError, "AI redesign is busy"):
                    service.generate_project_variants(
                        title="Test redesign",
                        design_type="interior",
                        source_type="user",
                        generation_mode="redesign",
                        prompt=None,
                        upload_path=str(source_path),
                        upload_data_url=None,
                        cost_pkr=1000.0,
                        count=4,
                        use_local_assets=False,
                    )

    def test_generate_project_variants_starts_fixed_redesign_worker(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "source.jpg"
            Image.new("RGB", (256, 128), (184, 166, 145)).save(source_path)

            service = WorkflowService.__new__(WorkflowService)
            service.repository = SimpleNamespace(root_dir=root)
            service.supervisor = SimpleNamespace(claim=lambda *args, **kwargs: nullcontext())
            service._variant_batch_lock = threading.Lock()

            class DummyThread:
                def __init__(self, target=None, args=(), kwargs=None, daemon=None) -> None:
                    self.target = target
                    self.args = args
                    self.kwargs = kwargs or {}
                    self.daemon = daemon
                    self.started = False

                def start(self) -> None:
                    self.started = True

            created_threads: list[DummyThread] = []

            def build_thread(*args, **kwargs):  # type: ignore[no-untyped-def]
                thread = DummyThread(*args, **kwargs)
                created_threads.append(thread)
                return thread

            with patch.object(service, "_match_redesign_sample", return_value={"sample_id": "3", "score": 0.01}), patch(
                "backend.services.workflow.threading.Thread",
                side_effect=build_thread,
            ):
                batch = service.generate_project_variants(
                    title="Matched redesign",
                    design_type="interior",
                    source_type="user",
                    generation_mode="redesign",
                    prompt=None,
                    upload_path=str(source_path),
                    upload_data_url=None,
                    cost_pkr=1000.0,
                    count=4,
                    use_local_assets=False,
                )

            self.assertEqual(batch["status"], "queued")
            self.assertEqual(batch["variant_count"], 4)
            self.assertEqual(batch["matched_redesign_sample"], "3")
            self.assertEqual(batch["prompt"], "")
            self.assertIn("Analyzing reference image", batch["analysis"])
            self.assertEqual(len(created_threads), 1)
            self.assertTrue(created_threads[0].started)
            self.assertEqual(created_threads[0].target, service._generate_fixed_redesign_batch_worker)
            self.assertEqual(created_threads[0].args[1:], ("3", 4))

    def test_fixed_redesign_worker_copies_stored_variants(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            redesign_root = root / "redesign data"
            outputs_dir = redesign_root / "outputs" / "1"
            outputs_dir.mkdir(parents=True, exist_ok=True)
            for index in range(4):
                image = Image.new("RGB", (320, 180), (50 + index * 20, 90, 130))
                image.save(outputs_dir / f"{index + 1}.png")

            batch_id = "batch_fixed"
            batch_dir = root / "project_variant_batches" / batch_id
            batch_dir.mkdir(parents=True, exist_ok=True)
            metadata = {
                "batch_id": batch_id,
                "title": "Test",
                "design_type": "interior",
                "source_type": "user",
                "generation_mode": "redesign",
                "cost_pkr": 1000.0,
                "variant_count": 4,
                "prompt": "",
                "analysis": "Analyzing reference image and preparing redesign variants.",
                "source_canvas": None,
                "use_local_assets": False,
                "local_asset_pack": None,
                "created_at": "2026-06-14T00:00:00",
                "status": "queued",
                "completed_count": 0,
                "successful_count": 0,
                "failed_count": 0,
                "error": None,
                "variants": [],
            }
            (batch_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            service = WorkflowService.__new__(WorkflowService)
            service.repository = SimpleNamespace(root_dir=root)
            service.supervisor = SimpleNamespace(claim=lambda *args, **kwargs: nullcontext())
            service._variant_batch_lock = threading.Lock()

            with patch.object(service, "_redesign_dataset_root", return_value=redesign_root), patch.object(
                service, "_redesign_variant_delay_seconds", return_value=0.0
            ):
                service._generate_fixed_redesign_batch_worker(batch_id=batch_id, sample_id="1", count=4)

            saved = json.loads((batch_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "completed")
            self.assertEqual(saved["successful_count"], 4)
            self.assertEqual(saved["failed_count"], 0)
            self.assertEqual(len(saved["variants"]), 4)
            for index in range(4):
                output_path = batch_dir / f"variant_{index + 1}.png"
                self.assertTrue(output_path.is_file())
                self.assertEqual(output_path.with_name(f"{output_path.name}.provider").read_text(encoding="utf-8"), REDESIGN_VARIANT_PROVIDER)

    def test_redesign_output_files_are_auto_renamed_to_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            redesign_root = root / "redesign data"
            outputs_dir = redesign_root / "outputs" / "12"
            outputs_dir.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (320, 180), (80, 90, 100)).save(outputs_dir / "Gemini_Generated_Image_c.png")
            Image.new("RGB", (320, 180), (100, 110, 120)).save(outputs_dir / "alpha.png")
            Image.new("RGB", (320, 180), (120, 130, 140)).save(outputs_dir / "variant-final.webp")

            service = WorkflowService.__new__(WorkflowService)
            with patch.object(service, "_redesign_dataset_root", return_value=redesign_root):
                files = service._redesign_sample_output_files("12")

            self.assertEqual([path.name for path in files], ["1.png", "2.png", "3.webp"])
            self.assertTrue((outputs_dir / "1.png").is_file())
            self.assertTrue((outputs_dir / "2.png").is_file())
            self.assertTrue((outputs_dir / "3.webp").is_file())

    def test_fixed_redesign_worker_fails_when_not_enough_stored_variants(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            redesign_root = root / "redesign data"
            outputs_dir = redesign_root / "outputs" / "9"
            outputs_dir.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (320, 180), (90, 120, 150)).save(outputs_dir / "1.png")

            batch_id = "batch_short"
            batch_dir = root / "project_variant_batches" / batch_id
            batch_dir.mkdir(parents=True, exist_ok=True)
            metadata = {
                "batch_id": batch_id,
                "title": "Test",
                "design_type": "interior",
                "source_type": "user",
                "generation_mode": "redesign",
                "cost_pkr": 1000.0,
                "variant_count": 4,
                "prompt": "",
                "analysis": "Analyzing reference image and preparing redesign variants.",
                "source_canvas": None,
                "use_local_assets": False,
                "local_asset_pack": None,
                "created_at": "2026-06-14T00:00:00",
                "status": "queued",
                "completed_count": 0,
                "successful_count": 0,
                "failed_count": 0,
                "error": None,
                "variants": [],
            }
            (batch_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            service = WorkflowService.__new__(WorkflowService)
            service.repository = SimpleNamespace(root_dir=root)
            service.supervisor = SimpleNamespace(claim=lambda *args, **kwargs: nullcontext())
            service._variant_batch_lock = threading.Lock()

            with patch.object(service, "_redesign_dataset_root", return_value=redesign_root), patch.object(
                service, "_redesign_variant_delay_seconds", return_value=0.0
            ):
                service._generate_fixed_redesign_batch_worker(batch_id=batch_id, sample_id="9", count=4)

            saved = json.loads((batch_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "failed")
            self.assertIn("available variants", saved["error"])

    def test_remote_model_candidates_do_not_include_fallback_when_preferred_is_explicit(self) -> None:
        self.assertEqual(
            image_module._resolve_remote_model_candidates(  # noqa: SLF001
                "stable-diffusion-v1-5/stable-diffusion-v1-5-inpainting",
                "black-forest-labs/FLUX.1-Kontext-dev",
            ),
            [
                "stable-diffusion-v1-5/stable-diffusion-v1-5-inpainting",
                "runwayml/stable-diffusion-inpainting",
            ],
        )


if __name__ == "__main__":
    unittest.main()
