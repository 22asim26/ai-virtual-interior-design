from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import image_module
from backend.services.supervisor import ModuleSupervisor
from backend.services.workflow import LOCAL_ASSET_ANGLES, ROOM_ASSET_CATALOGS, WorkflowService
from backend.services.storage import ProjectRepository

SCENE_SAMPLE_OBJECTS: Mapping[str, Tuple[str, ...]] = {
    "living_room": (
        "area_rug",
        "sofa",
        "coffee_table",
        "tv_media_unit",
        "potted_plant",
        "floor_lamp",
        "wall_art",
        "throw_pillows",
    ),
    "bedroom": (
        "bedroom_bed",
        "nightstand",
        "dresser",
        "wardrobe",
        "bedroom_curtains",
        "bedroom_area_rug",
        "bedroom_table_lamp",
        "bedroom_wall_art",
        "bedroom_potted_plant",
    ),
    "hall": (
        "hall_console_table",
        "hall_bench",
        "hall_wall_mirror",
        "hall_coat_rack",
        "hall_shoe_rack",
        "hall_area_rug",
        "hall_potted_plant",
        "hall_wall_clock",
    ),
    "bathroom": (
        "bathroom_vanity",
        "bathroom_mirror",
        "bathroom_toilet",
        "bathroom_towel_rack",
        "bathroom_bath_mat",
        "bathroom_storage_basket",
        "bathroom_wall_sconce",
        "bathroom_plant",
    ),
    "kitchen": (
        "kitchen_island",
        "kitchen_cabinet",
        "kitchen_dining_table",
        "kitchen_dining_chair",
        "kitchen_bar_stool",
        "kitchen_pendant_light",
        "kitchen_floating_shelves",
        "kitchen_fruit_bowl",
        "kitchen_plant",
    ),
    "exterior": (
        "outdoor_sofa",
        "outdoor_chair",
        "patio_table",
        "planter",
        "lantern",
        "string_light",
        "outdoor_rug",
        "outdoor_potted_plant",
        "patio_umbrella",
    ),
}

SCENE_CONFIGS: Mapping[str, Dict[str, Any]] = {
    "living_room": {
        "design_type": "interior",
        "title": "Living room",
        "prompt": "Create a realistic living room redesign with a sofa, coffee table, rug, TV media unit, plants, lighting, and wall art.",
    },
    "bedroom": {
        "design_type": "interior",
        "title": "Bedroom",
        "prompt": "Create a realistic bedroom redesign with a bed, nightstands, wardrobe, curtains, rug, lighting, and decor.",
    },
    "hall": {
        "design_type": "interior",
        "title": "Hall",
        "prompt": "Create a realistic hall or entryway redesign with a console table, bench, mirror, coat storage, rug, and lighting.",
    },
    "bathroom": {
        "design_type": "interior",
        "title": "Bathroom",
        "prompt": "Create a realistic bathroom redesign with vanity, mirror, toilet, bath mat, storage, lighting, and greenery.",
    },
    "kitchen": {
        "design_type": "interior",
        "title": "Kitchen",
        "prompt": "Create a realistic kitchen redesign with cabinetry, island, dining seating, pendant lighting, shelves, and countertop decor.",
    },
    "exterior": {
        "design_type": "exterior",
        "title": "Exterior",
        "prompt": "Create a realistic exterior or patio redesign with outdoor seating, planters, lighting, textiles, and weather-safe decor.",
    },
}


def _is_nonblank(path: Path) -> bool:
    if not path.is_file():
        return False
    with Image.open(path) as image:
        arr = np.array(image.convert("RGBA"))
    alpha = arr[..., 3]
    if int((alpha > 8).sum()) < 64:
        return False
    rgb = arr[..., :3][alpha > 8]
    return bool(rgb.size and (float(rgb.std()) > 1.5 or len(np.unique(rgb.reshape(-1, 3), axis=0)) > 8))


def _find_pack_asset(pack_root: Path, slug: str, angle: str) -> Path:
    preferred = pack_root / slug / angle / "transparent.png"
    if preferred.is_file():
        return preferred
    for fallback_angle in ("front", "corner", *LOCAL_ASSET_ANGLES):
        candidate = pack_root / slug / fallback_angle / "transparent.png"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Asset {slug} has no stored transparent image.")


def _choose_angle(anchor_x: float, placement_type: str) -> str:
    if placement_type in {"wall", "wall_window", "ceiling", "ceiling_wall", "back_wall_floor"}:
        return "front"
    if anchor_x < 0.36:
        return "right" if placement_type not in {"floor_plane"} else "corner"
    if anchor_x > 0.64:
        return "left" if placement_type not in {"floor_plane"} else "corner"
    return "front"


def _fit_asset(asset: Image.Image, box: Tuple[int, int, int, int]) -> Tuple[Image.Image, Tuple[int, int]]:
    left, top, right, bottom = box
    max_width = max(1, right - left)
    max_height = max(1, bottom - top)
    rgba = asset.convert("RGBA")
    alpha_box = rgba.getbbox()
    if alpha_box:
        rgba = rgba.crop(alpha_box)
    scale = min(max_width / max(rgba.width, 1), max_height / max(rgba.height, 1))
    resized = rgba.resize((max(1, int(rgba.width * scale)), max(1, int(rgba.height * scale))), Image.Resampling.LANCZOS)
    x = left + (max_width - resized.width) // 2
    y = bottom - resized.height
    return resized, (x, y)


def _add_contact_tile(sheet: Image.Image, image_path: Path, label: str, cell: Tuple[int, int, int, int]) -> None:
    draw = ImageDraw.Draw(sheet)
    left, top, right, bottom = cell
    draw.rectangle(cell, fill=(246, 246, 242), outline=(204, 204, 196), width=1)
    with Image.open(image_path) as image:
        asset = image.convert("RGBA")
    fitted, position = _fit_asset(asset, (left + 8, top + 8, right - 8, bottom - 28))
    sheet.alpha_composite(fitted, position)
    draw.text((left + 8, bottom - 22), label[:24], fill=(36, 36, 32))


def _scene_catalog(scene: str, asset_count: int | None = None) -> List[Dict[str, Any]]:
    design_type = str(SCENE_CONFIGS[scene]["design_type"])
    catalog = list(ROOM_ASSET_CATALOGS.get(scene, ROOM_ASSET_CATALOGS["living_room"]))
    if asset_count is not None:
        catalog = catalog[: max(1, min(asset_count, len(catalog)))]
    return catalog


def _scene_objects(scene: str, catalog: List[Dict[str, Any]], asset_count: int | None) -> Tuple[str, ...]:
    desired = SCENE_SAMPLE_OBJECTS[scene]
    max_count = len(catalog) if asset_count is None else min(len(catalog), max(asset_count, len(desired)))
    return tuple(slug for slug in desired if slug in {str(asset["slug"]) for asset in catalog[:max_count]})


def _scene_slots(scene: str, width: int, height: int) -> Dict[str, Tuple[int, int, int, int]]:
    if scene == "living_room":
        return {
            "area_rug": (int(width * 0.26), int(height * 0.68), int(width * 0.74), int(height * 0.88)),
            "sofa": (int(width * 0.25), int(height * 0.39), int(width * 0.75), int(height * 0.72)),
            "coffee_table": (int(width * 0.38), int(height * 0.64), int(width * 0.62), int(height * 0.82)),
            "tv_media_unit": (int(width * 0.33), int(height * 0.30), int(width * 0.67), int(height * 0.50)),
            "potted_plant": (int(width * 0.08), int(height * 0.38), int(width * 0.28), int(height * 0.78)),
            "floor_lamp": (int(width * 0.75), int(height * 0.24), int(width * 0.91), int(height * 0.76)),
            "wall_art": (int(width * 0.40), int(height * 0.12), int(width * 0.60), int(height * 0.31)),
            "throw_pillows": (int(width * 0.39), int(height * 0.46), int(width * 0.61), int(height * 0.60)),
        }
    if scene == "bedroom":
        return {
            "bedroom_bed": (int(width * 0.16), int(height * 0.33), int(width * 0.84), int(height * 0.76)),
            "nightstand": (int(width * 0.07), int(height * 0.45), int(width * 0.24), int(height * 0.70)),
            "dresser": (int(width * 0.68), int(height * 0.31), int(width * 0.92), int(height * 0.70)),
            "wardrobe": (int(width * 0.04), int(height * 0.12), int(width * 0.24), int(height * 0.54)),
            "bedroom_curtains": (int(width * 0.76), int(height * 0.08), int(width * 0.97), int(height * 0.60)),
            "bedroom_area_rug": (int(width * 0.22), int(height * 0.68), int(width * 0.80), int(height * 0.90)),
            "bedroom_table_lamp": (int(width * 0.18), int(height * 0.38), int(width * 0.33), int(height * 0.56)),
            "bedroom_wall_art": (int(width * 0.42), int(height * 0.12), int(width * 0.58), int(height * 0.26)),
            "bedroom_potted_plant": (int(width * 0.76), int(height * 0.52), int(width * 0.93), int(height * 0.82)),
        }
    if scene == "hall":
        return {
            "hall_console_table": (int(width * 0.30), int(height * 0.32), int(width * 0.70), int(height * 0.58)),
            "hall_bench": (int(width * 0.24), int(height * 0.54), int(width * 0.52), int(height * 0.78)),
            "hall_wall_mirror": (int(width * 0.38), int(height * 0.10), int(width * 0.62), int(height * 0.30)),
            "hall_coat_rack": (int(width * 0.06), int(height * 0.16), int(width * 0.21), int(height * 0.72)),
            "hall_shoe_rack": (int(width * 0.72), int(height * 0.52), int(width * 0.94), int(height * 0.80)),
            "hall_area_rug": (int(width * 0.20), int(height * 0.68), int(width * 0.82), int(height * 0.90)),
            "hall_potted_plant": (int(width * 0.78), int(height * 0.30), int(width * 0.94), int(height * 0.72)),
            "hall_wall_clock": (int(width * 0.43), int(height * 0.16), int(width * 0.57), int(height * 0.26)),
        }
    if scene == "bathroom":
        return {
            "bathroom_vanity": (int(width * 0.18), int(height * 0.40), int(width * 0.64), int(height * 0.74)),
            "bathroom_mirror": (int(width * 0.34), int(height * 0.10), int(width * 0.58), int(height * 0.28)),
            "bathroom_toilet": (int(width * 0.68), int(height * 0.48), int(width * 0.86), int(height * 0.78)),
            "bathroom_towel_rack": (int(width * 0.76), int(height * 0.18), int(width * 0.93), int(height * 0.36)),
            "bathroom_bath_mat": (int(width * 0.28), int(height * 0.72), int(width * 0.66), int(height * 0.92)),
            "bathroom_storage_basket": (int(width * 0.06), int(height * 0.56), int(width * 0.26), int(height * 0.80)),
            "bathroom_wall_sconce": (int(width * 0.14), int(height * 0.18), int(width * 0.25), int(height * 0.34)),
            "bathroom_plant": (int(width * 0.74), int(height * 0.56), int(width * 0.92), int(height * 0.84)),
        }
    if scene == "kitchen":
        return {
            "kitchen_island": (int(width * 0.22), int(height * 0.45), int(width * 0.78), int(height * 0.78)),
            "kitchen_cabinet": (int(width * 0.62), int(height * 0.18), int(width * 0.92), int(height * 0.54)),
            "kitchen_dining_table": (int(width * 0.20), int(height * 0.55), int(width * 0.56), int(height * 0.84)),
            "kitchen_dining_chair": (int(width * 0.08), int(height * 0.54), int(width * 0.22), int(height * 0.82)),
            "kitchen_bar_stool": (int(width * 0.68), int(height * 0.56), int(width * 0.82), int(height * 0.84)),
            "kitchen_pendant_light": (int(width * 0.34), int(height * 0.08), int(width * 0.66), int(height * 0.26)),
            "kitchen_floating_shelves": (int(width * 0.10), int(height * 0.22), int(width * 0.36), int(height * 0.40)),
            "kitchen_fruit_bowl": (int(width * 0.40), int(height * 0.60), int(width * 0.58), int(height * 0.72)),
            "kitchen_plant": (int(width * 0.78), int(height * 0.52), int(width * 0.92), int(height * 0.80)),
        }
    return {
        "outdoor_sofa": (int(width * 0.18), int(height * 0.36), int(width * 0.58), int(height * 0.70)),
        "outdoor_chair": (int(width * 0.64), int(height * 0.42), int(width * 0.84), int(height * 0.70)),
        "patio_table": (int(width * 0.38), int(height * 0.54), int(width * 0.62), int(height * 0.82)),
        "planter": (int(width * 0.06), int(height * 0.44), int(width * 0.22), int(height * 0.82)),
        "lantern": (int(width * 0.76), int(height * 0.24), int(width * 0.90), int(height * 0.52)),
        "string_light": (int(width * 0.18), int(height * 0.10), int(width * 0.82), int(height * 0.24)),
        "outdoor_rug": (int(width * 0.26), int(height * 0.66), int(width * 0.74), int(height * 0.90)),
        "outdoor_potted_plant": (int(width * 0.82), int(height * 0.38), int(width * 0.96), int(height * 0.82)),
        "patio_umbrella": (int(width * 0.52), int(height * 0.12), int(width * 0.76), int(height * 0.58)),
    }


def create_contact_sheet(pack_root: Path, output_path: Path, catalog: List[Dict[str, Any]]) -> None:
    columns = 8
    cell_width, cell_height = 150, 130
    rows = max(1, int(np.ceil(len(catalog) / columns)))
    sheet = Image.new("RGBA", (columns * cell_width, rows * cell_height), (255, 255, 255, 255))
    for index, asset in enumerate(catalog):
        row, column = divmod(index, columns)
        cell = (column * cell_width, row * cell_height, (column + 1) * cell_width, (row + 1) * cell_height)
        image_path = _find_pack_asset(pack_root, str(asset["slug"]), "front")
        _add_contact_tile(sheet, image_path, str(asset["slug"]), cell)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(output_path)
    if not _is_nonblank(output_path):
        raise RuntimeError("Asset contact sheet was blank.")


def create_local_asset_sample(source_image: Path, pack_root: Path, output_path: Path, scene: str) -> List[Dict[str, Any]]:
    with Image.open(source_image) as image:
        canvas = ImageOps.exif_transpose(image).convert("RGBA")
    width, height = canvas.size
    slots = _scene_slots(scene, width, height)
    catalog = _scene_catalog(scene)
    catalog_by_slug = {str(asset["slug"]): asset for asset in catalog}
    placements: List[Dict[str, Any]] = []
    for slug in _scene_objects(scene, catalog, None):
        asset_meta = catalog_by_slug[slug]
        box = slots[slug]
        anchor_x = ((box[0] + box[2]) / 2) / max(width, 1)
        angle = _choose_angle(anchor_x, str(asset_meta["placement_type"]))
        asset_path = _find_pack_asset(pack_root, slug, angle)
        with Image.open(asset_path) as asset_image:
            fitted, position = _fit_asset(asset_image, box)
        canvas.alpha_composite(fitted, position)
        placements.append({"slug": slug, "angle": angle, "box": list(box), "asset_path": str(asset_path)})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path)
    if not _is_nonblank(output_path):
        raise RuntimeError("Local asset sample was blank.")
    return placements


def create_generated_ai_sample(source_image: Path, pack_root: Path, output_path: Path, scene: str) -> str:
    with Image.open(source_image) as image:
        source = ImageOps.exif_transpose(image).convert("RGB")
    try:
        with tempfile.TemporaryDirectory(prefix="ai_designer_sample_edit_") as temp_dir:
            temp_root = Path(temp_dir)
            edit_source = temp_root / "source.png"
            mask_path = temp_root / "mask.png"
            source.save(edit_source)
            Image.new("L", source.size, 255).save(mask_path)
            prompt = SCENE_CONFIGS[scene]["prompt"]
            result = image_module.inpaint_image(
                image_path=str(edit_source),
                mask_path=str(mask_path),
                prompt=prompt,
                output_path=str(output_path),
                model_dir=config.IMAGE_MODEL_DIR,
                demo=config.IMAGE_DEMO_MODE,
                edit_mode="replace",
                denoise_strength=0.58,
                allow_local_fallback=False,
            )
    except Exception:
        create_local_asset_sample(source_image, pack_root, output_path, scene)
        provider_path = output_path.with_name(f"{output_path.name}.provider")
        provider_path.write_text("real-assets-fallback", encoding="utf-8")
        return "real-assets-fallback"
    if not _is_nonblank(output_path):
        raise RuntimeError("Generated AI sample was blank.")
    return image_module.read_image_provider(str(result))


def _normalize_scenes(scenes: Sequence[str] | None) -> List[str]:
    if not scenes:
        return ["living_room"]
    normalized: List[str] = []
    for scene in scenes:
        if scene == "all":
            return list(SCENE_CONFIGS.keys())
        if scene not in SCENE_CONFIGS:
            raise ValueError(f"Unknown scene: {scene}")
        if scene not in normalized:
            normalized.append(scene)
    return normalized or ["living_room"]


def generate_samples(image: Path, pack_name: str, asset_count: int | None = None, scenes: Sequence[str] | None = None) -> Path | Dict[str, Path]:
    scene_list = _normalize_scenes(scenes)
    if not image.is_file():
        raise FileNotFoundError(f"Input image was not found: {image}")
    output_root = Path(config.PROJECT_DATA_DIR) / "samples" / pack_name
    output_root.mkdir(parents=True, exist_ok=True)
    service = WorkflowService(repository=ProjectRepository(), supervisor=ModuleSupervisor())
    scene_roots: Dict[str, Path] = {}
    for scene in scene_list:
        scene_config = SCENE_CONFIGS[scene]
        requested_count = asset_count if asset_count is not None else len(ROOM_ASSET_CATALOGS.get(scene, ROOM_ASSET_CATALOGS["living_room"]))
        full_catalog = _scene_catalog(scene, asset_count=None)
        required_indexes = [
            index
            for index, asset in enumerate(full_catalog)
            if str(asset["slug"]) in SCENE_SAMPLE_OBJECTS[scene]
        ]
        effective_count = max(requested_count, (max(required_indexes) + 1) if required_indexes else 0)
        catalog = _scene_catalog(scene, asset_count=effective_count)
        if len(catalog) < len(SCENE_SAMPLE_OBJECTS[scene]):
            raise RuntimeError(f"Scene {scene} does not have enough catalog assets to build the proof sample.")
        scene_output_root = output_root if len(scene_list) == 1 else output_root / scene
        scene_output_root.mkdir(parents=True, exist_ok=True)
        scene_pack_name = pack_name if len(scene_list) == 1 else f"{pack_name}_{scene}"
        pack_root = service._ensure_local_asset_pack(  # noqa: SLF001 - sample runner owns local pack generation
            batch_dir=scene_output_root,
            design_type=str(scene_config["design_type"]),
            title=scene_pack_name,
            prompt=str(scene_config["prompt"]),
            analysis=f"Sample pack for {scene_config['title'].lower()} assets.",
            source_canvas_path=image,
            asset_count=len(catalog),
            room_family=scene,
        )
        manifest_path = pack_root / "manifest.json"
        with manifest_path.open("r", encoding="utf-8") as handle:
            pack_manifest = json.load(handle)
        has_real_assets = any(
            angle.get("status") in {"seed", "internet", "generated", "derived"}
            and str(angle.get("provider", "")) != "procedural-placeholder"
            for asset in pack_manifest.get("assets", [])
            for angle in asset.get("angles", [])
        )
        if not has_real_assets:
            raise RuntimeError(f"No seed, Openverse, or Hugging Face assets were available for scene {scene}.")
        contact_sheet_path = scene_output_root / "asset_contact_sheet.png"
        local_sample_path = scene_output_root / "local_asset_sample.png"
        ai_sample_path = scene_output_root / "generated_ai_sample.png"
        create_contact_sheet(pack_root, contact_sheet_path, catalog)
        placements = create_local_asset_sample(image, pack_root, local_sample_path, scene)
        ai_provider = create_generated_ai_sample(image, pack_root, ai_sample_path, scene)
        sample_manifest = {
            "scene": scene,
            "room_family": scene,
            "pack_name": scene_pack_name,
            "asset_count": len(catalog),
            "input_image": str(image),
            "pack_root": str(pack_root),
            "outputs": {
                "asset_contact_sheet": str(contact_sheet_path),
                "local_asset_sample": str(local_sample_path),
                "generated_ai_sample": str(ai_sample_path),
            },
            "local_placements": placements,
            "generated_ai_provider": ai_provider,
        }
        with (scene_output_root / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(sample_manifest, handle, indent=2)
        scene_roots[scene] = scene_output_root
    return next(iter(scene_roots.values())) if len(scene_roots) == 1 else scene_roots


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate proof samples for the expanded interior asset library.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--pack-name", required=True)
    parser.add_argument("--asset-count", type=int, default=None)
    parser.add_argument(
        "--scene",
        action="append",
        choices=tuple(SCENE_CONFIGS.keys()) + ("all",),
        default=None,
        help="Scene family to build. Repeat for multiple scenes or pass all.",
    )
    args = parser.parse_args(argv)
    output_root = generate_samples(args.image, args.pack_name, args.asset_count, args.scene)
    print(json.dumps({k: str(v) for k, v in output_root.items()}) if isinstance(output_root, dict) else str(output_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
