import base64
import hashlib
import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import image_module
from backend.services.supervisor import ModuleSupervisor
from backend.services.workflow import INTERIOR_ASSET_CATALOG, LOCAL_ASSET_ANGLES, LOCAL_ROOM_ASSET_CATALOGS, ROOM_ASSET_CATALOGS, WorkflowService
from backend.services.storage import ProjectRepository
from tools import generate_asset_samples


def _to_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _visible_asset(color: tuple[int, int, int] = (132, 94, 61), size: tuple[int, int] = (96, 96)) -> Image.Image:
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    for x in range(size[0] // 4, size[0] * 3 // 4):
        for y in range(size[1] // 4, size[1] * 3 // 4):
            image.putpixel((x, y), (*color, 255))
    return image


def _write_mock_asset(path: str, color: tuple[int, int, int] = (80, 130, 190)) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _visible_asset(color=color).save(output_path)
    output_path.with_name(f"{output_path.name}.provider").write_text("huggingface", encoding="utf-8")


def _assert_nonblank_image(testcase: unittest.TestCase, path: Path) -> None:
    testcase.assertTrue(path.is_file())
    with Image.open(path) as image:
        alpha = image.convert("RGBA").getchannel("A")
        testcase.assertGreater(alpha.getbbox()[2] * alpha.getbbox()[3] if alpha.getbbox() else 0, 0)


class LocalAssetStorageTests(unittest.TestCase):
    def test_expanded_interior_catalog_has_sixty_unique_structured_assets(self) -> None:
        slugs = [str(asset["slug"]) for asset in INTERIOR_ASSET_CATALOG]
        self.assertEqual(len(slugs), 60)
        self.assertEqual(len(set(slugs)), 60)
        self.assertEqual(
            slugs,
            [
                "sofa",
                "sectional_sofa",
                "accent_chair",
                "lounge_chair",
                "dining_chair",
                "coffee_table",
                "side_table",
                "console_table",
                "dining_table",
                "ottoman",
                "bench",
                "bed",
                "nightstand",
                "dresser",
                "wardrobe",
                "bookshelf",
                "tv_media_unit",
                "writing_desk",
                "bar_stool",
                "shoe_cabinet",
                "wall_art",
                "framed_mirror",
                "area_rug",
                "curtains",
                "throw_pillows",
                "vase",
                "sculpture",
                "candle_set",
                "decorative_tray",
                "wall_clock",
                "room_divider",
                "picture_frames",
                "potted_plant",
                "tall_indoor_tree",
                "hanging_planter",
                "tabletop_succulent",
                "vertical_plant_stand",
                "floor_planter",
                "floor_lamp",
                "table_lamp",
                "pendant_light",
                "chandelier",
                "wall_sconce",
                "led_strip",
                "track_light",
                "smart_tv",
                "soundbar",
                "floor_speaker",
                "gaming_console",
                "projector",
                "air_conditioner",
                "ceiling_fan",
                "floating_shelves",
                "storage_basket",
                "coat_rack",
                "shoe_rack",
                "fireplace",
                "radiator_cover",
                "room_heater",
                "curtain_rod",
            ],
        )
        categories = {str(asset["category"]) for asset in INTERIOR_ASSET_CATALOG}
        self.assertTrue(
            {"furniture", "decoration", "greenery", "electronics", "lighting", "storage", "textiles", "fixtures"}.issubset(
                categories
            )
        )
        for asset in INTERIOR_ASSET_CATALOG:
            self.assertIn("display_name", asset)
            self.assertEqual(asset["room_family"], "living_room")
            self.assertIn("placement_type", asset)
            self.assertTrue(asset["preferred_angles"])
            self.assertEqual(set(asset["angle_prompts"].keys()), set(LOCAL_ASSET_ANGLES))

    def test_room_catalogs_cover_room_families_and_exterior(self) -> None:
        self.assertEqual(set(ROOM_ASSET_CATALOGS.keys()), {"living_room", "bedroom", "hall", "bathroom", "kitchen", "exterior"})
        seen_categories = set()
        for room_family, catalog in ROOM_ASSET_CATALOGS.items():
            slugs = [str(asset["slug"]) for asset in catalog]
            self.assertEqual(len(slugs), len(set(slugs)))
            self.assertGreater(len(slugs), 0)
            for asset in catalog:
                self.assertEqual(asset["room_family"], room_family)
                self.assertIn("angle_prompts", asset)
                self.assertEqual(set(asset["angle_prompts"].keys()), set(LOCAL_ASSET_ANGLES))
                seen_categories.add(str(asset["category"]))
        self.assertTrue(
            {"furniture", "decoration", "greenery", "electronics", "lighting", "storage", "textiles", "fixtures"}.issubset(
                seen_categories
            )
        )

    def test_local_room_catalogs_are_reduced_to_core_offline_assets(self) -> None:
        self.assertEqual(set(LOCAL_ROOM_ASSET_CATALOGS.keys()), set(ROOM_ASSET_CATALOGS.keys()))
        living_room_slugs = [str(asset["slug"]) for asset in LOCAL_ROOM_ASSET_CATALOGS["living_room"]]
        self.assertIn("sofa", living_room_slugs)
        self.assertIn("coffee_table", living_room_slugs)
        self.assertNotIn("wall_art", living_room_slugs)
        self.assertNotIn("potted_plant", living_room_slugs)
        bedroom_slugs = [str(asset["slug"]) for asset in LOCAL_ROOM_ASSET_CATALOGS["bedroom"]]
        self.assertEqual(bedroom_slugs, ["bedroom_bed", "nightstand", "dresser", "wardrobe", "bedroom_bench"])

    def test_local_asset_context_uses_reduced_catalog(self) -> None:
        service = WorkflowService.__new__(WorkflowService)
        context = service._local_asset_context("interior", room_family="living_room")  # noqa: SLF001
        self.assertIn("sofa", context)
        self.assertIn("coffee_table", context)
        self.assertNotIn("wall_art", context)
        self.assertNotIn("potted_plant", context)

    def test_detect_room_family_from_prompt_prefers_bedroom_for_bed_request(self) -> None:
        service = WorkflowService.__new__(WorkflowService)
        self.assertEqual(service._detect_room_family_from_prompt("add a bed and sofa", "interior"), "bedroom")  # noqa: SLF001
        self.assertEqual(service._detect_room_family_from_prompt("add a sofa and rug", "interior"), "living_room")  # noqa: SLF001

    def test_asset_pack_complete_rejects_scene_like_front_assets(self) -> None:
        service = WorkflowService.__new__(WorkflowService)
        catalog = ROOM_ASSET_CATALOGS["bedroom"][:1]
        with tempfile.TemporaryDirectory() as temp_dir:
            pack_root = Path(temp_dir) / "pack"
            for angle in LOCAL_ASSET_ANGLES:
                target = pack_root / "bedroom_bed" / angle / "transparent.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGBA", (512, 256), (140, 120, 100, 255)).save(target)
            manifest = {
                "room_family": "bedroom",
                "asset_count": 1,
                "assets": [
                    {
                        "slug": "bedroom_bed",
                        "angles": [
                            {
                                "angle": "front",
                                "source_metadata": {"title": "Bedroom interior scene"},
                            }
                        ],
                    }
                ],
            }
            (pack_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertFalse(service._asset_pack_is_complete(pack_root, catalog, "bedroom"))  # noqa: SLF001

    def test_upload_asset_library_item_stores_nested_asset_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_data_dir = Path(temp_dir) / "project_data"
            assets_dir = Path(temp_dir) / "assets"
            with patch.object(config, "PROJECT_DATA_DIR", str(project_data_dir)), patch.object(config, "ASSETS_DIR", str(assets_dir)), patch.object(
                config, "USE_REMOVE_BG", False
            ), patch.object(config, "REMOVE_BG_API_KEY", ""), patch.object(config, "USE_HUGGINGFACE_IMAGE", False), patch.object(
                config, "IMAGE_DEMO_MODE", True
            ):
                repository = ProjectRepository()
                service = WorkflowService(repository=repository, supervisor=ModuleSupervisor())
                project = repository.create_project("Test Project", "interior", "user")
                source = Image.new("RGB", (64, 64), (245, 245, 245))
                for x in range(18, 46):
                    for y in range(18, 46):
                        source.putpixel((x, y), (132, 94, 61))

                item = service.upload_asset_library_item(project.project_id, "Accent Chair", _to_data_url(source))
                project_asset_root = repository.project_dir(project.project_id) / "asset_library" / "Accent_Chair"
                global_asset_root = assets_dir / "interior" / "Accent_Chair"

                self.assertEqual(item["asset_id"], "Accent_Chair")
                for root in (project_asset_root, global_asset_root):
                    for angle in ("front", "back", "left", "right", "corner"):
                        self.assertTrue((root / angle / "transparent.png").is_file())
                    angle_hashes = {
                        hashlib.sha256((root / angle / "transparent.png").read_bytes()).hexdigest()
                        for angle in ("front", "back", "left", "right", "corner")
                    }
                    self.assertGreaterEqual(len(angle_hashes), 4)

                listed = service.list_asset_library(project.project_id)
                self.assertGreaterEqual(len(listed), 5)
                self.assertTrue(any(entry["name"] == "Accent_Chair / front" for entry in listed))

    def test_local_asset_pack_generation_creates_required_structure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_data_dir = Path(temp_dir) / "project_data"
            assets_dir = Path(temp_dir) / "assets"
            with patch.object(config, "PROJECT_DATA_DIR", str(project_data_dir)), patch.object(config, "ASSETS_DIR", str(assets_dir)), patch.object(
                config, "USE_REMOVE_BG", False
            ), patch.object(config, "REMOVE_BG_API_KEY", ""), patch.object(config, "USE_HUGGINGFACE_IMAGE", False), patch.object(
                config, "IMAGE_DEMO_MODE", True
            ):
                repository = ProjectRepository()
                service = WorkflowService(repository=repository, supervisor=ModuleSupervisor())
                batch_dir = Path(temp_dir) / "batch"
                batch_dir.mkdir(parents=True, exist_ok=True)
                with patch.object(image_module, "generate_object_asset", side_effect=RuntimeError("skip remote")), patch.object(
                    WorkflowService, "_download_commons_asset", return_value=None
                ):
                    pack_root = service._ensure_local_asset_pack(  # noqa: SLF001 - exercised for storage verification
                        batch_dir=batch_dir,
                        design_type="exterior",
                        title="Beach House",
                        prompt="Open coastal redesign",
                        analysis="",
                        source_canvas_path=None,
                    )

                self.assertTrue(pack_root.is_dir())
                self.assertTrue((pack_root / "manifest.json").is_file())
                for asset_name in ("outdoor_chair", "outdoor_sofa", "patio_table", "planter", "bench"):
                    asset_root = pack_root / asset_name
                    self.assertTrue(asset_root.is_dir())
                    for angle in ("front", "back", "left", "right", "corner"):
                        asset_path = asset_root / angle / "transparent.png"
                        self.assertTrue(asset_path.is_file())

    def test_mixed_source_pack_uses_seed_first_and_huggingface_for_missing_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_data_dir = Path(temp_dir) / "project_data"
            assets_dir = Path(temp_dir) / "assets"
            seed_dir = assets_dir / "seeds" / "interior" / "sofa"
            seed_dir.mkdir(parents=True, exist_ok=True)
            seed_path = seed_dir / "front.png"
            _visible_asset(color=(210, 80, 65)).save(seed_path)
            with patch.object(config, "PROJECT_DATA_DIR", str(project_data_dir)), patch.object(config, "ASSETS_DIR", str(assets_dir)), patch.object(
                config, "USE_REMOVE_BG", False
            ), patch.object(config, "REMOVE_BG_API_KEY", ""), patch.object(config, "USE_HUGGINGFACE_IMAGE", True), patch.object(
                config, "IMAGE_DEMO_MODE", False
            ):
                repository = ProjectRepository()
                service = WorkflowService(repository=repository, supervisor=ModuleSupervisor())
                batch_dir = Path(temp_dir) / "batch"
                batch_dir.mkdir(parents=True, exist_ok=True)

                calls: list[str] = []

                def fake_generate(prompt: str, output_path: str) -> str:
                    calls.append(prompt)
                    _write_mock_asset(output_path, color=(70, 120, 210))
                    return output_path

                with patch.object(image_module, "generate_object_asset", side_effect=fake_generate), patch.object(
                    WorkflowService, "_download_commons_asset", return_value=None
                ):
                    pack_root = service._ensure_local_asset_pack(  # noqa: SLF001 - mixed-source regression check
                        batch_dir=batch_dir,
                        design_type="interior",
                        title="Mixed Pack",
                        prompt="Modern room",
                        analysis="",
                        source_canvas_path=None,
                        asset_count=2,
                    )

                self.assertEqual(len(calls), 1)
                self.assertIn("Sectional sofa", calls[0])
                with (pack_root / "manifest.json").open("r", encoding="utf-8") as handle:
                    manifest = json.load(handle)
                sofa_angles = manifest["assets"][0]["angles"]
                sectional_angles = manifest["assets"][1]["angles"]
                self.assertEqual(sofa_angles[0]["status"], "seed")
                self.assertEqual(sectional_angles[0]["status"], "generated")
                self.assertTrue(all(angle["status"] == "derived" for angle in sectional_angles[1:]))
                for asset_slug in ("sofa", "sectional_sofa"):
                    angle_hashes = set()
                    for angle in LOCAL_ASSET_ANGLES:
                        asset_path = pack_root / asset_slug / angle / "transparent.png"
                        _assert_nonblank_image(self, asset_path)
                        self.assertTrue(asset_path.with_name("transparent.png.provider").is_file())
                        angle_hashes.add(hashlib.sha256(asset_path.read_bytes()).hexdigest())
                    self.assertGreaterEqual(len(angle_hashes), 4)

    def test_local_asset_pack_reuses_existing_pack_for_same_source_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_data_dir = Path(temp_dir) / "project_data"
            assets_dir = Path(temp_dir) / "assets"
            with patch.object(config, "PROJECT_DATA_DIR", str(project_data_dir)), patch.object(config, "ASSETS_DIR", str(assets_dir)), patch.object(
                config, "USE_REMOVE_BG", False
            ), patch.object(config, "REMOVE_BG_API_KEY", ""), patch.object(config, "USE_HUGGINGFACE_IMAGE", False), patch.object(
                config, "IMAGE_DEMO_MODE", True
            ):
                repository = ProjectRepository()
                service = WorkflowService(repository=repository, supervisor=ModuleSupervisor())
                batch_dir = Path(temp_dir) / "batch"
                batch_dir.mkdir(parents=True, exist_ok=True)

                source = Image.new("RGB", (32, 32), (250, 248, 244))
                for x in range(8, 24):
                    for y in range(8, 24):
                        source.putpixel((x, y), (180, 120, 80))
                source_path = batch_dir / "source.png"
                source.save(source_path)
                existing_pack = service._ensure_local_asset_pack(  # noqa: SLF001 - exercised for reuse verification
                    batch_dir=batch_dir,
                    design_type="interior",
                    title="existing_pack",
                    prompt="Open bedroom redesign",
                    analysis="",
                    source_canvas_path=source_path,
                    room_family="bedroom",
                )

                reused = service._ensure_local_asset_pack(  # noqa: SLF001 - exercised for reuse verification
                    batch_dir=batch_dir,
                    design_type="interior",
                    title="New Title",
                    prompt="Open living room redesign",
                    analysis="",
                    source_canvas_path=source_path,
                    room_family="bedroom",
                )

                self.assertEqual(reused, existing_pack)

    def test_online_asset_pack_does_not_store_placeholder_when_remote_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_data_dir = Path(temp_dir) / "project_data"
            assets_dir = Path(temp_dir) / "assets"
            with patch.object(config, "PROJECT_DATA_DIR", str(project_data_dir)), patch.object(config, "ASSETS_DIR", str(assets_dir)), patch.object(
                config, "USE_REMOVE_BG", False
            ), patch.object(config, "REMOVE_BG_API_KEY", ""), patch.object(config, "USE_HUGGINGFACE_IMAGE", True), patch.object(
                config, "IMAGE_DEMO_MODE", False
            ):
                repository = ProjectRepository()
                service = WorkflowService(repository=repository, supervisor=ModuleSupervisor())
                batch_dir = Path(temp_dir) / "batch"
                batch_dir.mkdir(parents=True, exist_ok=True)

                with patch.object(image_module, "generate_object_asset", side_effect=RuntimeError("remote down")), patch.object(
                    WorkflowService, "_download_commons_asset", return_value=None
                ):
                    with self.assertRaises(RuntimeError):
                        service._ensure_local_asset_pack(  # noqa: SLF001 - online failure policy regression
                            batch_dir=batch_dir,
                            design_type="interior",
                            title="Online Pack",
                            prompt="Modern redesign",
                            analysis="",
                            source_canvas_path=None,
                        )

    def test_sample_runner_creates_contact_local_ai_outputs_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_data_dir = Path(temp_dir) / "project_data"
            assets_dir = Path(temp_dir) / "assets"
            source_path = Path(temp_dir) / "room.png"
            Image.new("RGB", (320, 220), (188, 178, 160)).save(source_path)
            with patch.object(config, "PROJECT_DATA_DIR", str(project_data_dir)), patch.object(config, "ASSETS_DIR", str(assets_dir)), patch.object(
                config, "USE_REMOVE_BG", False
            ), patch.object(config, "REMOVE_BG_API_KEY", ""), patch.object(config, "USE_HUGGINGFACE_IMAGE", True), patch.object(
                config, "IMAGE_DEMO_MODE", False
            ):

                def fake_generate(prompt: str, output_path: str) -> str:
                    digest = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:2], 16)
                    _write_mock_asset(output_path, color=(40 + digest % 160, 90, 170))
                    return output_path

                def fake_inpaint(**kwargs) -> str:  # type: ignore[no-untyped-def]
                    output_path = Path(kwargs["output_path"])
                    with Image.open(kwargs["image_path"]) as image:
                        result = image.convert("RGB")
                    draw = Image.new("RGBA", result.size, (0, 0, 0, 0))
                    for x in range(result.width // 4, result.width * 3 // 4):
                        for y in range(result.height // 3, result.height * 2 // 3):
                            draw.putpixel((x, y), (82, 120, 160, 180))
                    result = Image.alpha_composite(result.convert("RGBA"), draw).convert("RGB")
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    result.save(output_path)
                    output_path.with_name(f"{output_path.name}.provider").write_text("huggingface", encoding="utf-8")
                    return str(output_path)

                with patch.object(image_module, "generate_object_asset", side_effect=fake_generate), patch.object(
                    image_module, "inpaint_image", side_effect=fake_inpaint
                ), patch.object(WorkflowService, "_download_commons_asset", return_value=None):
                    sample_root = generate_asset_samples.generate_samples(
                        image=source_path,
                        pack_name="sample_room_real_assets",
                        asset_count=60,
                    )

            for file_name in ("asset_contact_sheet.png", "local_asset_sample.png", "generated_ai_sample.png", "manifest.json"):
                self.assertTrue((sample_root / file_name).is_file())
            with (sample_root / "manifest.json").open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertEqual(manifest["asset_count"], 60)
            self.assertEqual(manifest["scene"], "living_room")
            self.assertEqual(len(manifest["local_placements"]), 8)
            self.assertEqual(manifest["generated_ai_provider"], "huggingface")
            for file_name in ("asset_contact_sheet.png", "local_asset_sample.png", "generated_ai_sample.png"):
                _assert_nonblank_image(self, sample_root / file_name)

    def test_sample_runner_creates_multiple_scene_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_data_dir = Path(temp_dir) / "project_data"
            assets_dir = Path(temp_dir) / "assets"
            source_path = Path(temp_dir) / "room.png"
            Image.new("RGB", (320, 220), (188, 178, 160)).save(source_path)
            with patch.object(config, "PROJECT_DATA_DIR", str(project_data_dir)), patch.object(config, "ASSETS_DIR", str(assets_dir)), patch.object(
                config, "USE_REMOVE_BG", False
            ), patch.object(config, "REMOVE_BG_API_KEY", ""), patch.object(config, "USE_HUGGINGFACE_IMAGE", True), patch.object(
                config, "IMAGE_DEMO_MODE", False
            ):

                def fake_generate(prompt: str, output_path: str) -> str:
                    digest = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:2], 16)
                    _write_mock_asset(output_path, color=(40 + digest % 160, 90, 170))
                    return output_path

                def fake_inpaint(**kwargs) -> str:  # type: ignore[no-untyped-def]
                    output_path = Path(kwargs["output_path"])
                    with Image.open(kwargs["image_path"]) as image:
                        result = image.convert("RGB")
                    draw = Image.new("RGBA", result.size, (0, 0, 0, 0))
                    for x in range(result.width // 4, result.width * 3 // 4):
                        for y in range(result.height // 3, result.height * 2 // 3):
                            draw.putpixel((x, y), (82, 120, 160, 180))
                    result = Image.alpha_composite(result.convert("RGBA"), draw).convert("RGB")
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    result.save(output_path)
                    output_path.with_name(f"{output_path.name}.provider").write_text("huggingface", encoding="utf-8")
                    return str(output_path)

                with patch.object(image_module, "generate_object_asset", side_effect=fake_generate), patch.object(
                    image_module, "inpaint_image", side_effect=fake_inpaint
                ), patch.object(WorkflowService, "_download_commons_asset", return_value=None):
                    output_roots = generate_asset_samples.generate_samples(
                        image=source_path,
                        pack_name="sample_room_multi_scene",
                        asset_count=12,
                        scenes=("living_room", "bedroom"),
                    )

            self.assertIsInstance(output_roots, dict)
            self.assertEqual(set(output_roots.keys()), {"living_room", "bedroom"})
            for scene, root in output_roots.items():
                self.assertTrue((root / "asset_contact_sheet.png").is_file())
                self.assertTrue((root / "local_asset_sample.png").is_file())
                self.assertTrue((root / "generated_ai_sample.png").is_file())
                with (root / "manifest.json").open("r", encoding="utf-8") as handle:
                    manifest = json.load(handle)
                self.assertEqual(manifest["scene"], scene)
                self.assertEqual(manifest["room_family"], scene)

    def test_redesign_prompt_includes_local_asset_context(self) -> None:
        service = WorkflowService.__new__(WorkflowService)

        prompt = service._build_project_generation_prompt(  # noqa: SLF001 - prompt contract regression check
            design_type="interior",
            source_type="user",
            generation_mode="redesign",
            prompt="Warm modern living room",
            cost_pkr=42000.0,
            analysis="2D reference image, balanced lighting",
            local_asset_context="accent_chair, coffee_table",
        )

        self.assertIn("Prepared local asset library: accent_chair, coffee_table.", prompt)
        self.assertIn("Warm modern living room", prompt)


if __name__ == "__main__":
    unittest.main()
