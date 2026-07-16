from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
import time
import uuid
import threading
from dataclasses import asdict
from datetime import datetime
import hashlib
import re
import html
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2  # type: ignore
import numpy as np
import requests
from PIL import Image
from PIL import ImageDraw
from PIL import ImageEnhance
from PIL import ImageFilter
from PIL import ImageOps
import pillow_avif
import chat_module
import config
import image_module
import utils
from backend.services import backend_runtime
from backend.services.storage import FrameRecord, ProjectMetadata, ProjectRepository, VersionRecord, _timestamp
from backend.services.supervisor import ModuleSupervisor

LOCAL_ASSET_ANGLES = ("front", "back", "left", "right", "corner")
LOCAL_ASSET_ANGLE_PROMPTS = {
    "front": "straight-on front elevation view",
    "back": "straight-on rear/back view, rear surface visible",
    "left": "strict left side profile view, object depth visible",
    "right": "strict right side profile view, object depth visible",
    "corner": "three-quarter corner perspective view, front and side visible",
}

REDESIGN_DATASET_MATCH_THRESHOLD = 0.1
REDESIGN_VARIANT_DELAY_SECONDS = 15.0
REDESIGN_VARIANT_PROVIDER = "fixed-redesign-dataset"


def _room_asset(
    slug: str,
    display_name: str,
    room_family: str,
    category: str,
    placement_type: str,
    preferred_angles: Iterable[str] = ("front", "corner"),
) -> Dict[str, Any]:
    angle_prompts = {
        angle: f"{display_name}, {LOCAL_ASSET_ANGLE_PROMPTS[angle]}, realistic {room_family.replace('_', ' ')} product photo"
        for angle in LOCAL_ASSET_ANGLES
    }
    return {
        "slug": slug,
        "display_name": display_name,
        "room_family": room_family,
        "category": category,
        "placement_type": placement_type,
        "preferred_angles": list(preferred_angles),
        "angle_prompts": angle_prompts,
    }


LIVING_ROOM_ASSET_CATALOG: List[Dict[str, Any]] = [
    _room_asset("sofa", "Sofa", "living_room", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("sectional_sofa", "Sectional sofa", "living_room", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("accent_chair", "Accent chair", "living_room", "furniture", "floor_side", ("front", "corner", "left", "right")),
    _room_asset("lounge_chair", "Lounge chair", "living_room", "furniture", "floor_side", ("front", "corner", "left", "right")),
    _room_asset("dining_chair", "Dining chair", "living_room", "furniture", "floor_side", ("front", "corner")),
    _room_asset("coffee_table", "Coffee table", "living_room", "furniture", "floor_center", ("front", "corner")),
    _room_asset("side_table", "Side table", "living_room", "furniture", "floor_side", ("front", "corner")),
    _room_asset("console_table", "Console table", "living_room", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("dining_table", "Dining table", "living_room", "furniture", "floor_center", ("front", "corner")),
    _room_asset("ottoman", "Ottoman", "living_room", "furniture", "floor_center", ("front", "corner")),
    _room_asset("bench", "Bench", "living_room", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("bed", "Bed", "living_room", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("nightstand", "Nightstand", "living_room", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("dresser", "Dresser", "living_room", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("wardrobe", "Wardrobe", "living_room", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("bookshelf", "Bookshelf", "living_room", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("tv_media_unit", "TV media unit", "living_room", "electronics", "back_wall_floor", ("front", "corner")),
    _room_asset("writing_desk", "Writing desk", "living_room", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("bar_stool", "Bar stool", "living_room", "furniture", "floor_side", ("front", "corner")),
    _room_asset("shoe_cabinet", "Shoe cabinet", "living_room", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("wall_art", "Wall art", "living_room", "decoration", "wall", ("front",)),
    _room_asset("framed_mirror", "Framed mirror", "living_room", "decoration", "wall", ("front",)),
    _room_asset("area_rug", "Area rug", "living_room", "textiles", "floor_plane", ("front", "corner")),
    _room_asset("curtains", "Curtains", "living_room", "textiles", "wall_window", ("front",)),
    _room_asset("throw_pillows", "Throw pillows", "living_room", "textiles", "surface_decor", ("front", "corner")),
    _room_asset("vase", "Vase", "living_room", "decoration", "surface_decor", ("front", "corner")),
    _room_asset("sculpture", "Sculpture", "living_room", "decoration", "surface_decor", ("front", "corner")),
    _room_asset("candle_set", "Candle set", "living_room", "decoration", "surface_decor", ("front", "corner")),
    _room_asset("decorative_tray", "Decorative tray", "living_room", "decoration", "surface_decor", ("front", "corner")),
    _room_asset("wall_clock", "Wall clock", "living_room", "decoration", "wall", ("front",)),
    _room_asset("room_divider", "Room divider", "living_room", "furniture", "floor_side", ("front", "corner")),
    _room_asset("picture_frames", "Picture frames", "living_room", "decoration", "wall", ("front",)),
    _room_asset("potted_plant", "Potted plant", "living_room", "greenery", "floor_side", ("front", "corner")),
    _room_asset("tall_indoor_tree", "Tall indoor tree", "living_room", "greenery", "floor_side", ("front", "corner")),
    _room_asset("hanging_planter", "Hanging planter", "living_room", "greenery", "ceiling_wall", ("front", "corner")),
    _room_asset("tabletop_succulent", "Tabletop succulent", "living_room", "greenery", "surface_decor", ("front", "corner")),
    _room_asset("vertical_plant_stand", "Vertical plant stand", "living_room", "greenery", "floor_side", ("front", "corner")),
    _room_asset("floor_planter", "Floor planter", "living_room", "greenery", "floor_side", ("front", "corner")),
    _room_asset("floor_lamp", "Floor lamp", "living_room", "lighting", "floor_side", ("front", "corner")),
    _room_asset("table_lamp", "Table lamp", "living_room", "lighting", "surface_decor", ("front", "corner")),
    _room_asset("pendant_light", "Pendant light", "living_room", "lighting", "ceiling", ("front", "corner")),
    _room_asset("chandelier", "Chandelier", "living_room", "lighting", "ceiling", ("front", "corner")),
    _room_asset("wall_sconce", "Wall sconce", "living_room", "lighting", "wall", ("front",)),
    _room_asset("led_strip", "LED strip", "living_room", "lighting", "wall", ("front",)),
    _room_asset("track_light", "Track light", "living_room", "lighting", "ceiling", ("front", "corner")),
    _room_asset("smart_tv", "Smart TV", "living_room", "electronics", "wall", ("front",)),
    _room_asset("soundbar", "Soundbar", "living_room", "electronics", "back_wall_floor", ("front",)),
    _room_asset("floor_speaker", "Floor speaker", "living_room", "electronics", "floor_side", ("front", "corner")),
    _room_asset("gaming_console", "Gaming console", "living_room", "electronics", "surface_decor", ("front", "corner")),
    _room_asset("projector", "Projector", "living_room", "electronics", "ceiling", ("front", "corner")),
    _room_asset("air_conditioner", "Air conditioner", "living_room", "fixtures", "wall", ("front",)),
    _room_asset("ceiling_fan", "Ceiling fan", "living_room", "fixtures", "ceiling", ("front",)),
    _room_asset("floating_shelves", "Floating shelves", "living_room", "storage", "wall", ("front", "corner")),
    _room_asset("storage_basket", "Storage basket", "living_room", "storage", "floor_side", ("front", "corner")),
    _room_asset("coat_rack", "Coat rack", "living_room", "storage", "floor_side", ("front", "corner")),
    _room_asset("shoe_rack", "Shoe rack", "living_room", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("fireplace", "Fireplace", "living_room", "fixtures", "back_wall_floor", ("front",)),
    _room_asset("radiator_cover", "Radiator cover", "living_room", "fixtures", "back_wall_floor", ("front",)),
    _room_asset("room_heater", "Room heater", "living_room", "fixtures", "floor_side", ("front", "corner")),
    _room_asset("curtain_rod", "Curtain rod", "living_room", "fixtures", "wall_window", ("front",)),
]

BEDROOM_ASSET_CATALOG: List[Dict[str, Any]] = [
    _room_asset("bedroom_bed", "Bed", "bedroom", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("nightstand", "Nightstand", "bedroom", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("dresser", "Dresser", "bedroom", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("wardrobe", "Wardrobe", "bedroom", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("bedroom_bench", "Bedroom bench", "bedroom", "furniture", "floor_side", ("front", "corner")),
    _room_asset("bedroom_area_rug", "Area rug", "bedroom", "textiles", "floor_plane", ("front", "corner")),
    _room_asset("bedroom_curtains", "Curtains", "bedroom", "textiles", "wall_window", ("front",)),
    _room_asset("bedroom_throw_pillows", "Throw pillows", "bedroom", "textiles", "surface_decor", ("front", "corner")),
    _room_asset("bedroom_table_lamp", "Table lamp", "bedroom", "lighting", "surface_decor", ("front", "corner")),
    _room_asset("bedroom_wall_art", "Wall art", "bedroom", "decoration", "wall", ("front",)),
    _room_asset("bedroom_mirror", "Framed mirror", "bedroom", "decoration", "wall", ("front",)),
    _room_asset("bedroom_potted_plant", "Potted plant", "bedroom", "greenery", "floor_side", ("front", "corner")),
]

HALL_ASSET_CATALOG: List[Dict[str, Any]] = [
    _room_asset("hall_console_table", "Console table", "hall", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("hall_bench", "Bench", "hall", "furniture", "floor_side", ("front", "corner")),
    _room_asset("hall_wall_mirror", "Wall mirror", "hall", "decoration", "wall", ("front",)),
    _room_asset("hall_coat_rack", "Coat rack", "hall", "storage", "floor_side", ("front", "corner")),
    _room_asset("hall_shoe_rack", "Shoe rack", "hall", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("hall_area_rug", "Area rug", "hall", "textiles", "floor_plane", ("front", "corner")),
    _room_asset("hall_wall_art", "Wall art", "hall", "decoration", "wall", ("front",)),
    _room_asset("hall_wall_clock", "Wall clock", "hall", "decoration", "wall", ("front",)),
    _room_asset("hall_potted_plant", "Potted plant", "hall", "greenery", "floor_side", ("front", "corner")),
    _room_asset("hall_floor_lamp", "Floor lamp", "hall", "lighting", "floor_side", ("front", "corner")),
    _room_asset("hall_storage_basket", "Storage basket", "hall", "storage", "floor_side", ("front", "corner")),
    _room_asset("hall_pendant_light", "Pendant light", "hall", "lighting", "ceiling", ("front", "corner")),
]

BATHROOM_ASSET_CATALOG: List[Dict[str, Any]] = [
    _room_asset("bathroom_vanity", "Vanity cabinet", "bathroom", "fixtures", "back_wall_floor", ("front", "corner")),
    _room_asset("bathroom_sink", "Sink", "bathroom", "fixtures", "back_wall_floor", ("front",)),
    _room_asset("bathroom_toilet", "Toilet", "bathroom", "fixtures", "floor_side", ("front",)),
    _room_asset("bathroom_mirror", "Mirror", "bathroom", "decoration", "wall", ("front",)),
    _room_asset("bathroom_bathtub", "Bathtub", "bathroom", "fixtures", "back_wall_floor", ("front", "corner")),
    _room_asset("bathroom_shower_curtain", "Shower curtain", "bathroom", "textiles", "wall", ("front",)),
    _room_asset("bathroom_towel_rack", "Towel rack", "bathroom", "fixtures", "wall", ("front",)),
    _room_asset("bathroom_bath_mat", "Bath mat", "bathroom", "textiles", "floor_plane", ("front", "corner")),
    _room_asset("bathroom_soap_dispenser", "Soap dispenser", "bathroom", "decoration", "surface_decor", ("front", "corner")),
    _room_asset("bathroom_storage_basket", "Storage basket", "bathroom", "storage", "floor_side", ("front", "corner")),
    _room_asset("bathroom_wall_sconce", "Wall sconce", "bathroom", "lighting", "wall", ("front",)),
    _room_asset("bathroom_plant", "Potted plant", "bathroom", "greenery", "surface_decor", ("front", "corner")),
]

KITCHEN_ASSET_CATALOG: List[Dict[str, Any]] = [
    _room_asset("kitchen_cabinet", "Kitchen cabinet", "kitchen", "storage", "back_wall_floor", ("front", "corner")),
    _room_asset("kitchen_island", "Kitchen island", "kitchen", "furniture", "floor_center", ("front", "corner")),
    _room_asset("kitchen_dining_table", "Dining table", "kitchen", "furniture", "floor_center", ("front", "corner")),
    _room_asset("kitchen_dining_chair", "Dining chair", "kitchen", "furniture", "floor_side", ("front", "corner")),
    _room_asset("kitchen_bar_stool", "Bar stool", "kitchen", "furniture", "floor_side", ("front", "corner")),
    _room_asset("kitchen_fridge", "Fridge", "kitchen", "fixtures", "back_wall_floor", ("front", "corner")),
    _room_asset("kitchen_oven", "Oven", "kitchen", "fixtures", "back_wall_floor", ("front",)),
    _room_asset("kitchen_sink", "Sink", "kitchen", "fixtures", "back_wall_floor", ("front",)),
    _room_asset("kitchen_range_hood", "Range hood", "kitchen", "fixtures", "wall", ("front",)),
    _room_asset("kitchen_pendant_light", "Pendant light", "kitchen", "lighting", "ceiling", ("front", "corner")),
    _room_asset("kitchen_floating_shelves", "Floating shelves", "kitchen", "storage", "wall", ("front", "corner")),
    _room_asset("kitchen_spice_rack", "Spice rack", "kitchen", "storage", "surface_decor", ("front", "corner")),
    _room_asset("kitchen_fruit_bowl", "Fruit bowl", "kitchen", "decoration", "surface_decor", ("front", "corner")),
    _room_asset("kitchen_dish_rack", "Dish rack", "kitchen", "storage", "surface_decor", ("front", "corner")),
    _room_asset("kitchen_plant", "Potted plant", "kitchen", "greenery", "surface_decor", ("front", "corner")),
]

EXTERIOR_ASSET_CATALOG: List[Dict[str, Any]] = [
    _room_asset("outdoor_chair", "Outdoor chair", "exterior", "furniture", "floor_side", ("front", "corner")),
    _room_asset("outdoor_sofa", "Outdoor sofa", "exterior", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("patio_table", "Patio table", "exterior", "furniture", "floor_center", ("front", "corner")),
    _room_asset("planter", "Planter", "exterior", "greenery", "floor_side", ("front", "corner")),
    _room_asset("bench", "Bench", "exterior", "furniture", "back_wall_floor", ("front", "corner")),
    _room_asset("lantern", "Lantern", "exterior", "lighting", "surface_decor", ("front", "corner")),
    _room_asset("string_light", "String light", "exterior", "lighting", "ceiling_wall", ("front", "corner")),
    _room_asset("patio_umbrella", "Patio umbrella", "exterior", "fixtures", "floor_side", ("front", "corner")),
    _room_asset("outdoor_rug", "Outdoor rug", "exterior", "textiles", "floor_plane", ("front", "corner")),
    _room_asset("outdoor_potted_plant", "Potted plant", "exterior", "greenery", "floor_side", ("front", "corner")),
    _room_asset("outdoor_firepit", "Fire pit", "exterior", "fixtures", "floor_center", ("front", "corner")),
    _room_asset("outdoor_wall_sconce", "Wall sconce", "exterior", "lighting", "wall", ("front",)),
]

ROOM_ASSET_CATALOGS = {
    "living_room": LIVING_ROOM_ASSET_CATALOG,
    "bedroom": BEDROOM_ASSET_CATALOG,
    "hall": HALL_ASSET_CATALOG,
    "bathroom": BATHROOM_ASSET_CATALOG,
    "kitchen": KITCHEN_ASSET_CATALOG,
    "exterior": EXTERIOR_ASSET_CATALOG,
}
LOCAL_ROOM_ASSET_SLUGS = {
    "living_room": {
        "sofa",
        "sectional_sofa",
        "accent_chair",
        "lounge_chair",
        "coffee_table",
        "side_table",
        "console_table",
        "dining_table",
        "ottoman",
        "bench",
        "tv_media_unit",
        "writing_desk",
        "bar_stool",
        "bookshelf",
    },
    "bedroom": {
        "bedroom_bed",
        "nightstand",
        "dresser",
        "wardrobe",
        "bedroom_bench",
    },
    "hall": {
        "hall_console_table",
        "hall_bench",
        "hall_coat_rack",
        "hall_shoe_rack",
    },
    "bathroom": {
        "bathroom_vanity",
        "bathroom_sink",
        "bathroom_toilet",
        "bathroom_bathtub",
    },
    "kitchen": {
        "kitchen_cabinet",
        "kitchen_island",
        "kitchen_dining_table",
        "kitchen_dining_chair",
        "kitchen_bar_stool",
        "kitchen_fridge",
        "kitchen_oven",
        "kitchen_sink",
    },
    "exterior": {
        "outdoor_chair",
        "outdoor_sofa",
        "patio_table",
        "bench",
        "patio_umbrella",
    },
}
LOCAL_ROOM_ASSET_CATALOGS = {
    room_family: [asset for asset in catalog if str(asset["slug"]) in LOCAL_ROOM_ASSET_SLUGS.get(room_family, set())]
    for room_family, catalog in ROOM_ASSET_CATALOGS.items()
}
INTERIOR_ASSET_CATALOG = LIVING_ROOM_ASSET_CATALOG
DEFAULT_INTERIOR_ROOM_FAMILY = "living_room"


class WorkflowService:
    def __init__(self, repository: ProjectRepository, supervisor: ModuleSupervisor) -> None:
        self.repository = repository
        self.supervisor = supervisor
        self.chat_sessions: Dict[str, List[Dict[str, str]]] = {}
        self._chat_model_lock = threading.Lock()
        self._chat_model_ready: Optional[str] = None
        self._chat_model_loading = False
        self._chat_model_error: Optional[str] = None
        self._variant_batch_lock = threading.Lock()

    def get_app_status(self) -> Dict[str, Any]:
        snapshot = self.supervisor.snapshot()
        runtime_snapshot = backend_runtime.current_snapshot()
        runtime_state = asdict(runtime_snapshot) if runtime_snapshot is not None else (backend_runtime.read_runtime_state() or {})
        gemini_keys = len(config.GEMINI_API_KEYS)
        image_priority = [
            provider
            for provider in (
                "gemini" if config.USE_GEMINI_IMAGE else None,
                "huggingface" if config.USE_HUGGINGFACE_IMAGE else None,
                "local" if config.IMAGE_MODEL_DIR else None,
            )
            if provider
        ]
        chat_provider = (
            "gemini"
            if config.USE_GEMINI_CHAT
            else "openrouter free"
            if config.USE_OPENROUTER_CHAT
            else "chat unavailable"
        )
        chat_model_candidates = [*config.GEMINI_CHAT_MODELS, *config.OPENROUTER_CHAT_MODELS]
        return {
            **asdict(snapshot),
            "demo_mode": config.DEMO_MODE,
            "chat_demo_mode": False,
            "image_demo_mode": config.IMAGE_DEMO_MODE,
            "chat_provider": chat_provider,
            "chat_model_candidates": chat_model_candidates,
            "chat_model_ready": self._chat_model_ready,
            "chat_model_loading": self._chat_model_loading,
            "chat_model_error": self._chat_model_error,
            "image_provider": image_module.preferred_image_provider(),
            "inpaint_provider": image_module.preferred_image_provider(),
            "image_provider_priority": image_priority,
            "gemini_available": config.USE_GEMINI_IMAGE,
            "gemini_key_count": gemini_keys,
            "remove_bg_available": config.USE_REMOVE_BG,
            "models_dir": config.MODELS_DIR,
            "chat_model_dir": config.CHAT_MODEL_DIR,
            "image_model_dir": config.IMAGE_MODEL_DIR,
            "remote_chat_model": chat_model_candidates[0] if chat_model_candidates else None,
            "remote_chat_models": chat_model_candidates,
            "gemini_chat_model": config.GEMINI_CHAT_MODELS[0] if config.GEMINI_CHAT_MODELS else None,
            "gemini_chat_models": list(config.GEMINI_CHAT_MODELS),
            "gemini_image_model": config.GEMINI_IMAGE_MODEL,
            "gemini_pro_image_model": config.GEMINI_PRO_IMAGE_MODEL,
            "remote_image_model": config.HUGGINGFACE_IMAGE_MODEL,
            "remote_inpaint_model": config.HUGGINGFACE_INPAINT_MODEL,
            "remote_image_provider": config.HUGGINGFACE_IMAGE_PROVIDER,
            "remote_inpaint_provider": config.HUGGINGFACE_INPAINT_PROVIDER,
            "remote_image_fallback_model": config.DEFAULT_HUGGINGFACE_IMAGE_MODEL,
            "remote_inpaint_fallback_model": config.DEFAULT_HUGGINGFACE_INPAINT_MODEL,
            "projects_root": str(self.repository.designs_dir),
            "backend_instance_id": str(runtime_state.get("instance_id", "") or ""),
            "backend_launch_source": str(runtime_state.get("launch_source", "direct") or "direct"),
            "backend_boot_mode": str(runtime_state.get("boot_mode", "unknown") or "unknown"),
            "backend_pid": int(runtime_state.get("pid", 0) or 0),
            "backend_host": str(runtime_state.get("host", "") or ""),
            "backend_port": int(runtime_state.get("port", 0) or 0),
            "backend_state_path": str(runtime_state.get("state_path", "") or ""),
            "backend_started_at": str(runtime_state.get("created_at", "") or ""),
        }

    def list_projects(self, search: Optional[str] = None) -> List[ProjectMetadata]:
        return self.repository.list_projects(search=search)

    def get_project(self, project_id: str) -> ProjectMetadata:
        project = self.repository.get_project(project_id)
        if project is None:
            raise FileNotFoundError(f"Project {project_id} was not found.")
        return project

    def list_asset_library(self, project_id: str) -> List[Dict[str, Any]]:
        project = self.get_project(project_id)
        asset_dir = self.repository.project_dir(project.project_id) / "asset_library"
        if not asset_dir.is_dir():
            return []
        items: List[Dict[str, Any]] = []
        angle_order = {angle: index for index, angle in enumerate(LOCAL_ASSET_ANGLES)}
        asset_paths = [path for path in asset_dir.rglob("*") if path.is_file() and path.suffix.lower() in {".png", ".webp", ".jpg", ".jpeg"}]
        def _logical_parts(path: Path) -> Tuple[str, ...]:
            relative_parts = Path(self.repository._relative_to_project(project.project_id, path)).parts
            return relative_parts[1:] if relative_parts and relative_parts[0] == "asset_library" else relative_parts

        asset_paths.sort(
            key=lambda path: (
                (_logical_parts(path)[0] if _logical_parts(path) else ""),
                angle_order.get((_logical_parts(path)[1] if len(_logical_parts(path)) > 1 else "front"), 99),
                path.name,
            )
        )
        for path in asset_paths:
            if not path.is_file() or path.suffix.lower() not in {".png", ".webp", ".jpg", ".jpeg"}:
                continue
            relative_path = self.repository._relative_to_project(project.project_id, path)
            logical_parts = _logical_parts(path)
            asset_name = logical_parts[0] if logical_parts else path.stem
            angle_name = logical_parts[1] if len(logical_parts) > 1 else "front"
            items.append(
                {
                    "asset_id": "_".join(logical_parts) if logical_parts else path.stem,
                    "name": f"{asset_name} / {angle_name}",
                    "asset_path": relative_path,
                    "asset_url": f"/projects/{project.project_id}/assets/{relative_path}",
                    "created_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                    "source_type": "local_asset",
                }
            )
        return items

    def upload_asset_library_item(self, project_id: str, name: str, asset_data_url: str) -> Dict[str, Any]:
        project = self.get_project(project_id)
        safe_name = self._sanitize_asset_name(name)
        with Image.open(BytesIO(self._decode_data_url(asset_data_url))) as uploaded_image:
            prepared = image_module.prepare_asset_image(uploaded_image)
        project_asset_root = self.repository.project_dir(project.project_id) / "asset_library" / safe_name
        global_asset_root = self._asset_pack_root(project.design_type, safe_name)
        project_asset_root.mkdir(parents=True, exist_ok=True)
        global_asset_root.mkdir(parents=True, exist_ok=True)
        representative_path = self._materialize_asset_pack(prepared, project_asset_root, safe_name, variant_prompt=name)
        self._materialize_asset_pack(prepared, global_asset_root, safe_name, variant_prompt=name)
        relative_path = self.repository._relative_to_project(project.project_id, representative_path)
        return {
            "asset_id": safe_name,
            "name": f"{safe_name} / front",
            "asset_path": relative_path,
            "asset_url": f"/projects/{project.project_id}/assets/{relative_path}",
            "created_at": _timestamp(),
            "source_type": "upload",
        }

    def _sanitize_asset_name(self, value: str) -> str:
        safe_name = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value).strip("_")
        return safe_name or "asset"

    def _decode_data_url(self, value: str) -> bytes:
        if "," in value:
            _, encoded = value.split(",", 1)
        else:
            encoded = value
        return base64.b64decode(encoded)

    def _assets_root(self) -> Path:
        return Path(config.ASSETS_DIR)

    def _asset_pack_root(self, design_type: str, asset_name: str) -> Path:
        return self._assets_root() / design_type / asset_name

    def _local_asset_pack_root(self, design_type: str, pack_name: str) -> Path:
        return self._assets_root() / design_type / pack_name

    def _local_asset_context(self, design_type: str, room_family: Optional[str] = None) -> str:
        catalog = self._asset_catalog(design_type, room_family=room_family, local_only=True)
        return ", ".join(str(asset["slug"]) for asset in catalog)

    def _asset_catalog(
        self,
        design_type: str,
        room_family: Optional[str] = None,
        asset_count: Optional[int] = None,
        local_only: bool = False,
    ) -> List[Dict[str, Any]]:
        if room_family is None:
            room_family = DEFAULT_INTERIOR_ROOM_FAMILY if design_type == "interior" else "exterior"
        source_catalogs = LOCAL_ROOM_ASSET_CATALOGS if local_only else ROOM_ASSET_CATALOGS
        fallback_catalog = LOCAL_ROOM_ASSET_CATALOGS.get(DEFAULT_INTERIOR_ROOM_FAMILY, []) if local_only else INTERIOR_ASSET_CATALOG
        catalog = list(source_catalogs.get(room_family, fallback_catalog))
        if asset_count is not None:
            if asset_count < 1:
                raise ValueError("asset_count must be at least 1.")
            catalog = catalog[:asset_count]
        return catalog

    def _find_local_pack_asset(self, pack_root: Path, slug: str, angle: str) -> Path:
        preferred = pack_root / slug / angle / "transparent.png"
        if preferred.is_file():
            return preferred
        for fallback_angle in ("front", "corner", *LOCAL_ASSET_ANGLES):
            candidate = pack_root / slug / fallback_angle / "transparent.png"
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Asset {slug} has no stored transparent image.")

    def _choose_local_asset_angle(self, anchor_x: float, placement_type: str) -> str:
        if placement_type in {"wall", "wall_window", "ceiling", "ceiling_wall", "back_wall_floor"}:
            return "front"
        if anchor_x < 0.36:
            return "right" if placement_type != "floor_plane" else "corner"
        if anchor_x > 0.64:
            return "left" if placement_type != "floor_plane" else "corner"
        return "front"

    def _fit_asset_into_box(self, asset: Image.Image, box: Tuple[int, int, int, int]) -> Tuple[Image.Image, Tuple[int, int]]:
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

    def _analyze_reference_layout(self, image: Image.Image) -> Dict[str, Any]:
        rgb = np.asarray(image.convert("RGB"))
        gray = np.asarray(image.convert("L"))
        height, width = gray.shape
        top_limit = max(1, int(height * 0.7))
        side_width = max(1, int(width * 0.24))
        left_strip = gray[:top_limit, :side_width]
        right_strip = gray[:top_limit, width - side_width :]
        left_brightness = float(left_strip.mean())
        right_brightness = float(right_strip.mean())
        saturation = rgb.max(axis=2) - rgb.min(axis=2)
        left_low_sat = float(np.mean(saturation[:top_limit, :side_width] < 18))
        right_low_sat = float(np.mean(saturation[:top_limit, width - side_width :] < 18))
        window_side: Optional[str] = None
        if left_brightness > right_brightness + 18 and left_low_sat > 0.55:
            window_side = "left"
        elif right_brightness > left_brightness + 18 and right_low_sat > 0.55:
            window_side = "right"
        edge_band = cv2.Canny(gray, 60, 180)
        row_strength = edge_band.sum(axis=1)
        floor_search_top = int(height * 0.45)
        floor_search_bottom = int(height * 0.88)
        if floor_search_bottom <= floor_search_top:
            floor_search_top, floor_search_bottom = 0, height
        floor_top = int(np.argmax(row_strength[floor_search_top:floor_search_bottom]) + floor_search_top)
        floor_top = max(int(height * 0.48), min(int(height * 0.82), floor_top))
        return {
            "window_side": window_side,
            "floor_top": floor_top,
            "left_brightness": left_brightness,
            "right_brightness": right_brightness,
        }

    def _adjust_local_slot(
        self,
        slug: str,
        box: Tuple[int, int, int, int],
        asset_meta: Dict[str, Any],
        layout: Dict[str, Any],
        width: int,
        height: int,
    ) -> Tuple[int, int, int, int]:
        left, top, right, bottom = box
        placement_type = str(asset_meta.get("placement_type") or "")
        category = str(asset_meta.get("category") or "")
        window_side = layout.get("window_side")
        floor_top = int(layout.get("floor_top") or int(height * 0.66))
        if placement_type in {"floor_side", "back_wall_floor", "floor_center", "floor_plane"}:
            object_height = bottom - top
            bottom = min(int(height * 0.93), max(bottom, floor_top + int(height * 0.10)))
            top = max(0, bottom - object_height)
        if window_side == "left" and category != "greenery" and right <= int(width * 0.32):
            span = right - left
            margin = int(width * 0.06)
            right = min(width, width - margin)
            left = max(0, right - span)
        elif window_side == "right" and category != "greenery" and left >= int(width * 0.68):
            span = right - left
            left = int(width * 0.06)
            right = min(width, left + span)
        if slug in {"bedroom_bed", "sofa", "sectional_sofa", "outdoor_sofa"}:
            left = max(int(width * 0.16), left)
            right = min(int(width * 0.84), right)
        return left, top, right, bottom

    def _detect_room_family_from_prompt(self, prompt: str, design_type: str) -> str:
        normalized = (prompt or "").lower()
        if design_type == "exterior":
            return "exterior"
        if any(word in normalized for word in ("bed", "wardrobe", "nightstand", "dresser", "bedroom")):
            return "bedroom"
        if any(word in normalized for word in ("hall", "entry", "entryway", "foyer", "console table", "coat rack")):
            return "hall"
        if any(word in normalized for word in ("bathroom", "toilet", "vanity", "shower", "bath tub", "bathtub")):
            return "bathroom"
        if any(word in normalized for word in ("kitchen", "island", "cabinet", "fridge", "oven", "bar stool")):
            return "kitchen"
        return DEFAULT_INTERIOR_ROOM_FAMILY

    def _local_asset_slots(self, width: int, height: int) -> Dict[str, Tuple[int, int, int, int]]:
        return {
            "sofa": (int(width * 0.24), int(height * 0.42), int(width * 0.76), int(height * 0.76)),
            "sectional_sofa": (int(width * 0.20), int(height * 0.40), int(width * 0.80), int(height * 0.78)),
            "accent_chair": (int(width * 0.72), int(height * 0.48), int(width * 0.90), int(height * 0.80)),
            "lounge_chair": (int(width * 0.10), int(height * 0.48), int(width * 0.28), int(height * 0.80)),
            "coffee_table": (int(width * 0.38), int(height * 0.66), int(width * 0.62), int(height * 0.84)),
            "area_rug": (int(width * 0.24), int(height * 0.70), int(width * 0.76), int(height * 0.92)),
            "tv_media_unit": (int(width * 0.34), int(height * 0.30), int(width * 0.66), int(height * 0.52)),
            "wall_art": (int(width * 0.38), int(height * 0.10), int(width * 0.62), int(height * 0.30)),
            "framed_mirror": (int(width * 0.40), int(height * 0.12), int(width * 0.60), int(height * 0.30)),
            "potted_plant": (int(width * 0.06), int(height * 0.42), int(width * 0.24), int(height * 0.82)),
            "tall_indoor_tree": (int(width * 0.06), int(height * 0.30), int(width * 0.26), int(height * 0.84)),
            "floor_lamp": (int(width * 0.78), int(height * 0.22), int(width * 0.92), int(height * 0.82)),
            "curtains": (int(width * 0.00), int(height * 0.04), int(width * 0.24), int(height * 0.74)),
            "bed": (int(width * 0.14), int(height * 0.34), int(width * 0.86), int(height * 0.78)),
            "bedroom_bed": (int(width * 0.14), int(height * 0.34), int(width * 0.86), int(height * 0.78)),
            "nightstand": (int(width * 0.08), int(height * 0.50), int(width * 0.24), int(height * 0.74)),
            "dresser": (int(width * 0.70), int(height * 0.34), int(width * 0.92), int(height * 0.74)),
            "wardrobe": (int(width * 0.74), int(height * 0.18), int(width * 0.95), int(height * 0.70)),
            "bedroom_curtains": (int(width * 0.00), int(height * 0.04), int(width * 0.24), int(height * 0.74)),
            "bedroom_area_rug": (int(width * 0.22), int(height * 0.72), int(width * 0.78), int(height * 0.92)),
            "bedroom_table_lamp": (int(width * 0.18), int(height * 0.42), int(width * 0.30), int(height * 0.60)),
            "bedroom_wall_art": (int(width * 0.40), int(height * 0.10), int(width * 0.60), int(height * 0.26)),
            "bedroom_potted_plant": (int(width * 0.76), int(height * 0.46), int(width * 0.94), int(height * 0.82)),
            "hall_console_table": (int(width * 0.30), int(height * 0.36), int(width * 0.70), int(height * 0.62)),
            "hall_bench": (int(width * 0.18), int(height * 0.56), int(width * 0.44), int(height * 0.82)),
            "hall_wall_mirror": (int(width * 0.38), int(height * 0.12), int(width * 0.62), int(height * 0.30)),
            "hall_coat_rack": (int(width * 0.08), int(height * 0.20), int(width * 0.22), int(height * 0.80)),
            "hall_shoe_rack": (int(width * 0.72), int(height * 0.56), int(width * 0.92), int(height * 0.80)),
            "bathroom_vanity": (int(width * 0.18), int(height * 0.42), int(width * 0.62), int(height * 0.76)),
            "bathroom_mirror": (int(width * 0.34), int(height * 0.10), int(width * 0.58), int(height * 0.30)),
            "bathroom_toilet": (int(width * 0.68), int(height * 0.50), int(width * 0.86), int(height * 0.80)),
            "bathroom_bath_mat": (int(width * 0.30), int(height * 0.74), int(width * 0.66), int(height * 0.92)),
            "kitchen_island": (int(width * 0.22), int(height * 0.46), int(width * 0.78), int(height * 0.80)),
            "kitchen_cabinet": (int(width * 0.64), int(height * 0.20), int(width * 0.92), int(height * 0.56)),
            "kitchen_dining_table": (int(width * 0.18), int(height * 0.56), int(width * 0.50), int(height * 0.84)),
            "kitchen_bar_stool": (int(width * 0.66), int(height * 0.58), int(width * 0.82), int(height * 0.84)),
            "outdoor_sofa": (int(width * 0.18), int(height * 0.40), int(width * 0.58), int(height * 0.74)),
            "outdoor_chair": (int(width * 0.64), int(height * 0.46), int(width * 0.84), int(height * 0.76)),
            "patio_table": (int(width * 0.38), int(height * 0.58), int(width * 0.62), int(height * 0.84)),
            "planter": (int(width * 0.06), int(height * 0.42), int(width * 0.22), int(height * 0.84)),
        }

    def _local_support_slugs(self, room_family: str) -> List[str]:
        if room_family == "bedroom":
            return ["bedroom_bed", "nightstand", "dresser", "wardrobe", "bedroom_bench"]
        if room_family == "hall":
            return ["hall_console_table", "hall_bench", "hall_coat_rack", "hall_shoe_rack"]
        if room_family == "bathroom":
            return ["bathroom_vanity", "bathroom_sink", "bathroom_toilet", "bathroom_bathtub"]
        if room_family == "kitchen":
            return ["kitchen_island", "kitchen_cabinet", "kitchen_dining_table", "kitchen_dining_chair"]
        if room_family == "exterior":
            return ["outdoor_sofa", "outdoor_chair", "patio_table", "bench"]
        return ["sofa", "coffee_table", "accent_chair", "side_table", "console_table"]

    def _prompt_asset_slugs(self, prompt: str, catalog: List[Dict[str, Any]]) -> List[str]:
        normalized = re.sub(r"[^a-z0-9]+", " ", (prompt or "").lower())
        matched: List[str] = []
        for asset in catalog:
            slug = str(asset["slug"])
            display_name = str(asset.get("display_name") or slug)
            keywords = {
                slug.lower(),
                slug.lower().replace("_", " "),
                display_name.lower(),
            }
            for keyword in list(keywords):
                keywords.update(token for token in keyword.split() if len(token) > 2)
            if any(keyword and keyword in normalized for keyword in keywords):
                if slug not in matched:
                    matched.append(slug)
        return matched

    def _compose_local_asset_redesign_variant(
        self,
        source_canvas_path: Path,
        pack_root: Path,
        prompt: str,
        output_path: Path,
        design_type: str,
        room_family: Optional[str] = None,
        variant_index: int = 0,
    ) -> Path:
        room_family = room_family or self._detect_room_family_from_prompt(prompt, design_type)
        catalog = self._asset_catalog(design_type, room_family=room_family, local_only=True)
        catalog_by_slug = {str(asset["slug"]): asset for asset in catalog}
        selected_slugs = self._prompt_asset_slugs(prompt, catalog)
        support = self._local_support_slugs(room_family)
        ordered_slugs: List[str] = []
        for slug in [*selected_slugs, *support]:
            if slug in catalog_by_slug and slug not in ordered_slugs:
                ordered_slugs.append(slug)
        if not ordered_slugs:
            ordered_slugs = [slug for slug in support if slug in catalog_by_slug]

        with Image.open(source_canvas_path) as image:
            canvas = ImageOps.exif_transpose(image).convert("RGBA")
        width, height = canvas.size
        slots = self._local_asset_slots(width, height)
        layout = self._analyze_reference_layout(canvas)
        shift_values = (-0.03, 0.02, -0.015, 0.035)
        horizontal_shift = shift_values[variant_index % len(shift_values)]
        placements_made = 0
        for slug in ordered_slugs:
            asset_meta = catalog_by_slug.get(slug)
            box = slots.get(slug)
            if asset_meta is None or box is None:
                continue
            box = self._adjust_local_slot(slug, box, asset_meta, layout, width, height)
            shifted_box = (
                max(0, int(box[0] + width * horizontal_shift)),
                box[1],
                min(width, int(box[2] + width * horizontal_shift)),
                box[3],
            )
            if shifted_box[2] <= shifted_box[0]:
                shifted_box = box
            anchor_x = ((shifted_box[0] + shifted_box[2]) / 2) / max(width, 1)
            angle = self._choose_local_asset_angle(anchor_x, str(asset_meta.get("placement_type") or "floor_side"))
            try:
                asset_path = self._find_local_pack_asset(pack_root, slug, angle)
            except FileNotFoundError:
                continue
            with Image.open(asset_path) as asset_image:
                fitted, position = self._fit_asset_into_box(asset_image, shifted_box)
            canvas.alpha_composite(fitted, position)
            placements_made += 1
            if placements_made >= 6:
                break
        if placements_made == 0:
            raise RuntimeError("No local assets could be placed for redesign.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.convert("RGB").save(output_path)
        self._write_variant_provider_marker(output_path, "local-assets-composite")
        return output_path

    def _is_low_change_variant(self, source_canvas_path: Path, generated_path: Path) -> bool:
        if not source_canvas_path.is_file() or not generated_path.is_file():
            return False
        with Image.open(source_canvas_path) as source_image, Image.open(generated_path) as generated_image:
            source = ImageOps.exif_transpose(source_image).convert("RGB")
            generated = ImageOps.exif_transpose(generated_image).convert("RGB")
            if generated.size != source.size:
                generated = generated.resize(source.size, Image.Resampling.LANCZOS)
            diff = np.abs(np.asarray(source, dtype=np.int16) - np.asarray(generated, dtype=np.int16))
        mean_diff = float(diff.mean())
        percentile_95 = float(np.percentile(diff, 95))
        return mean_diff < 6.0 and percentile_95 < 24.0

    def _seed_asset_dir(self, design_type: str, asset_slug: str, room_family: Optional[str] = None) -> Path:
        base = self._assets_root() / "seeds" / design_type
        if room_family:
            nested = base / room_family / asset_slug
            if nested.is_dir():
                return nested
        return base / asset_slug

    def _find_seed_asset_path(
        self,
        design_type: str,
        asset_slug: str,
        room_family: Optional[str] = None,
        angle: Optional[str] = None,
        exact_angle: bool = False,
    ) -> Optional[Path]:
        seed_candidates = []
        if room_family:
            seed_candidates.append(self._seed_asset_dir(design_type, asset_slug, room_family=room_family))
        seed_candidates.append(self._seed_asset_dir(design_type, asset_slug, room_family=None))
        image_suffixes = {".png", ".webp", ".jpg", ".jpeg"}
        for seed_dir in seed_candidates:
            if not seed_dir.is_dir():
                continue
            if angle:
                for name in (f"{angle}.png", f"{angle}.webp", f"{angle}.jpg", f"{angle}.jpeg", "transparent.png"):
                    candidate = seed_dir / name
                    if candidate.is_file() and candidate.suffix.lower() in image_suffixes:
                        return candidate
                if exact_angle:
                    continue
            for candidate in sorted(seed_dir.rglob("*")):
                if candidate.is_file() and candidate.suffix.lower() in image_suffixes:
                    return candidate
        return None

    def _read_provider_marker(self, image_path: Path, default: str) -> str:
        marker_path = image_path.with_name(f"{image_path.name}.provider")
        try:
            provider = marker_path.read_text(encoding="utf-8").strip()
        except Exception:
            return default
        return provider or default

    def _write_provider_marker(self, image_path: Path, provider: str) -> None:
        image_path.with_name(f"{image_path.name}.provider").write_text(provider, encoding="utf-8")

    def _is_visible_asset_image(self, image: Image.Image) -> bool:
        rgba = image.convert("RGBA")
        alpha = np.array(rgba.getchannel("A"))
        visible = alpha > 8
        if int(visible.sum()) < 64:
            return False
        rgb = np.array(rgba.convert("RGB"))[visible]
        return bool(rgb.size and (float(rgb.std()) > 1.5 or len(np.unique(rgb.reshape(-1, 3), axis=0)) > 8))

    def _is_suitable_local_asset_image(
        self,
        image: Image.Image,
        asset: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if not self._is_visible_asset_image(image):
            return False
        rgba = image.convert("RGBA")
        alpha = np.array(rgba.getchannel("A"))
        visible = alpha > 8
        visible_ratio = float(visible.mean())
        corners = [int(alpha[0, 0]), int(alpha[0, -1]), int(alpha[-1, 0]), int(alpha[-1, -1])]
        transparent_corners = sum(value <= 8 for value in corners)
        ys, xs = np.where(visible)
        if ys.size == 0 or xs.size == 0:
            return False
        bbox_ratio = float(((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)) / max(1, rgba.width * rgba.height))
        components, _, stats, _ = cv2.connectedComponentsWithStats(visible.astype(np.uint8), 8)
        component_count = max(0, int(components) - 1)
        category = str((asset or {}).get("category") or "")
        slug = str((asset or {}).get("slug") or "")
        title = str((metadata or {}).get("title") or "").lower()
        rgb = np.array(rgba.convert("RGB"))
        black_ratio = float(np.mean(np.all(rgb < 25, axis=2)))
        top_band = max(1, rgba.height // 8)
        bottom_band = max(1, rgba.height // 8)
        top_black = float(np.mean(np.all(rgb[:top_band] < 25, axis=2)))
        bottom_black = float(np.mean(np.all(rgb[-bottom_band:] < 25, axis=2)))
        scene_terms = (
            "bedroom",
            "living room",
            "living area",
            "interior",
            "room",
            "bathroom",
            "kitchen",
            "apartment",
            "suite",
            "house",
            "hotel",
            "skyline",
            "window",
            "floor",
            "wall",
            "illustration",
            "illustrated",
            "edwardian furniture",
        )
        if title and category in {"furniture", "storage", "fixtures", "electronics"} and any(term in title for term in scene_terms):
            return False
        if category in {"furniture", "storage", "fixtures", "electronics"} and black_ratio > 0.12 and (top_black > 0.2 or bottom_black > 0.2):
            return False
        if bbox_ratio >= 0.995 and transparent_corners < 4:
            return False
        if category in {"furniture", "storage", "fixtures", "electronics"} and component_count > 18:
            return False
        if component_count > 120:
            return False
        aspect_ratio = rgba.width / max(1, rgba.height)
        if slug in {"bed", "bedroom_bed"} and aspect_ratio < 0.6:
            return False
        if slug in {"wardrobe", "dresser", "bookshelf"} and aspect_ratio > 1.35:
            return False
        if category in {"furniture", "storage", "fixtures", "electronics"} and bbox_ratio > 0.99 and transparent_corners >= 4:
            return False
        if category in {"furniture", "storage", "fixtures", "electronics"} and visible_ratio > 0.9 and transparent_corners < 4:
            return False
        return True

    def _load_prepared_seed_asset(self, path: Path) -> Image.Image:
        with Image.open(path) as image:
            prepared = image_module.prepare_asset_image(image)
        if not self._is_suitable_local_asset_image(prepared):
            raise RuntimeError(f"Seed asset {path} is blank or not usable.")
        return prepared.convert("RGBA")

    def _asset_pack_is_complete(self, pack_root: Path, catalog: List[Dict[str, Any]], room_family: str) -> bool:
        manifest_path = pack_root / "manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            with manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except Exception:
            return False
        if str(manifest.get("room_family") or "") != room_family:
            return False
        catalog_mode = str(manifest.get("catalog_mode") or "full")
        if int(manifest.get("asset_count", 0) or 0) < len(catalog):
            return False
        assets_by_slug = {str(asset["slug"]): asset for asset in manifest.get("assets", []) if isinstance(asset, dict)}
        for asset in catalog:
            asset_slug = str(asset["slug"])
            for angle in LOCAL_ASSET_ANGLES:
                asset_path = pack_root / asset_slug / angle / "transparent.png"
                if not asset_path.is_file():
                    return False
            front_entry = next(
                (
                    angle_info
                    for angle_info in assets_by_slug.get(asset_slug, {}).get("angles", [])
                    if isinstance(angle_info, dict) and str(angle_info.get("angle")) == "front"
                ),
                {},
            )
            try:
                with Image.open(pack_root / asset_slug / "front" / "transparent.png") as front_image:
                    front_metadata = front_entry.get("source_metadata") if isinstance(front_entry, dict) else None
                    is_valid = (
                        self._is_suitable_local_asset_image(
                            front_image,
                            asset=asset,
                            metadata=front_metadata,
                        )
                        if catalog_mode == "local" or bool(front_metadata)
                        else self._is_visible_asset_image(front_image)
                    )
                    if not is_valid:
                        return False
            except Exception:
                return False
        return True

    def _strip_html(self, value: Any) -> str:
        text = re.sub(r"<[^>]+>", "", str(value or ""))
        return html.unescape(text).strip()

    def _openverse_user_agent(self) -> str:
        return "ai-designer-local-asset-builder/1.0 (local desktop sample generator)"

    def _openverse_search_results(self, query: str, limit: int = 12) -> List[Dict[str, Any]]:
        response = requests.get(
            "https://api.openverse.org/v1/images/",
            params={
                "format": "json",
                "q": query,
                "page_size": limit,
                "license": "cc0,pdm,by,by-sa",
            },
            headers={"User-Agent": self._openverse_user_agent()},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        results: List[Dict[str, Any]] = []
        for item in payload.get("results", []):
            title = str(item.get("title", ""))
            lowered = title.lower()
            if not title or any(blocked in lowered for blocked in ("svg", "icon", "logo", "map", "diagram", "drawing", "clipart")):
                continue
            results.append(item)
        return results

    def _openverse_title_terms(self, asset: Dict[str, Any]) -> Tuple[str, ...]:
        slug = str(asset.get("slug") or "").lower()
        term_map = {
            "sofa": ("sofa", "couch", "loveseat"),
            "sectional_sofa": ("sectional", "sofa", "couch"),
            "accent_chair": ("chair", "armchair"),
            "lounge_chair": ("chair", "armchair", "lounge"),
            "dining_chair": ("chair", "dining"),
            "coffee_table": ("coffee table", "cocktail table"),
            "side_table": ("side table", "end table"),
            "console_table": ("console table",),
            "dining_table": ("dining table",),
            "ottoman": ("ottoman", "footstool", "pouf"),
            "bench": ("bench",),
            "bed": ("bed",),
            "bedroom_bed": ("bed",),
            "nightstand": ("nightstand", "bedside"),
            "dresser": ("dresser", "drawers", "drawer chest", "chest"),
            "wardrobe": ("wardrobe", "armoire", "closet"),
            "bookshelf": ("bookshelf", "bookcase", "shelf"),
            "tv_media_unit": ("tv stand", "television stand", "media unit", "tv cabinet"),
            "writing_desk": ("desk", "writing desk"),
            "bar_stool": ("bar stool", "stool"),
            "hall_console_table": ("console table",),
            "hall_bench": ("bench",),
            "hall_coat_rack": ("coat rack", "rack"),
            "hall_shoe_rack": ("shoe rack",),
            "bathroom_vanity": ("vanity",),
            "bathroom_sink": ("sink",),
            "bathroom_toilet": ("toilet",),
            "bathroom_bathtub": ("bathtub", "bath tub", "tub"),
            "kitchen_cabinet": ("cabinet",),
            "kitchen_island": ("island",),
            "kitchen_dining_table": ("dining table", "table"),
            "kitchen_dining_chair": ("chair", "dining"),
            "kitchen_bar_stool": ("bar stool", "stool"),
            "kitchen_fridge": ("fridge", "refrigerator"),
            "kitchen_oven": ("oven",),
            "kitchen_sink": ("sink",),
            "outdoor_chair": ("outdoor chair", "patio chair", "chair"),
            "outdoor_sofa": ("outdoor sofa", "patio sofa", "sofa"),
            "patio_table": ("patio table", "outdoor table", "table"),
            "patio_umbrella": ("umbrella", "patio umbrella"),
        }
        return term_map.get(slug, tuple(token for token in slug.replace("_", " ").split() if len(token) > 2))

    def _openverse_title_matches_asset(self, title: str, asset: Dict[str, Any]) -> bool:
        lowered = title.lower()
        slug = str(asset.get("slug") or "").lower()
        blocked_terms = (
            "lego",
            "toy",
            "doll",
            "figurine",
            "miniature",
            "poster",
            "sticker",
            "association",
            "nba",
            "close up",
            "close-up",
            "macro",
            "tooth",
            "toothbrush",
        )
        if any(term in lowered for term in blocked_terms):
            return False
        if slug in {"bed", "bedroom_bed"} and any(term in lowered for term in ("sofa bed", "pet bed")):
            return False
        required_terms = self._openverse_title_terms(asset)
        return any(term in lowered for term in required_terms)

    def _download_openverse_asset(self, asset: Dict[str, Any]) -> Optional[Tuple[Image.Image, Dict[str, Any]]]:
        display_name = str(asset.get("display_name") or asset["slug"])
        slug = str(asset.get("slug") or "").replace("_", " ")
        room_family = str(asset.get("room_family") or "")
        category = str(asset.get("category") or "")
        aliases = {
            "sofa": ["sofa", "couch"],
            "sectional sofa": ["sectional sofa", "corner sofa", "couch"],
            "accent chair": ["armchair", "chair furniture"],
            "lounge chair": ["lounge chair", "armchair"],
            "dining chair": ["dining chair", "chair furniture"],
            "coffee table": ["coffee table", "table furniture"],
            "side table": ["side table", "end table"],
            "console table": ["console table", "table furniture"],
            "dining table": ["dining table", "table furniture"],
            "ottoman": ["ottoman furniture", "footstool"],
            "tv media unit": ["television stand", "tv cabinet"],
            "wall art": ["wall art", "painting interior"],
            "framed mirror": ["framed mirror", "mirror"],
            "area rug": ["rug", "carpet"],
            "curtains": ["curtains", "window curtains"],
            "throw pillows": ["throw pillows", "cushion"],
            "potted plant": ["potted plant", "houseplant"],
            "tall indoor tree": ["indoor tree", "houseplant"],
            "floor lamp": ["floor lamp", "standing lamp"],
            "table lamp": ["table lamp", "desk lamp"],
            "pendant light": ["pendant light", "hanging lamp"],
            "chandelier": ["chandelier"],
            "smart tv": ["television", "flat screen television"],
            "air conditioner": ["air conditioner", "air conditioning unit"],
            "ceiling fan": ["ceiling fan"],
            "fireplace": ["fireplace"],
            "room heater": ["space heater", "room heater"],
            "bedroom bed": ["bed", "bedroom bed"],
            "nightstand": ["nightstand", "bedside table", "bedside cabinet"],
            "wardrobe": ["wardrobe", "armoire", "closet cabinet"],
            "bed": ["bed", "platform bed", "bed frame"],
            "bedroom bed": ["bed", "platform bed", "bed frame"],
            "vanity cabinet": ["vanity cabinet", "bathroom vanity"],
            "kitchen cabinet": ["kitchen cabinet", "cabinet kitchen"],
            "kitchen island": ["kitchen island"],
            "patio sofa": ["outdoor sofa", "patio sofa"],
        }
        base_terms = aliases.get(slug.lower(), [display_name, slug])
        queries: List[str] = []
        for term in base_terms:
            queries.extend(
                [
                    f"{term} isolated",
                    f"{term} product",
                    f"{term} cutout",
                    f"{term} white background",
                    f"{term} furniture isolated" if category in {"furniture", "storage"} else f"{term} object isolated",
                    term,
                ]
            )
        if room_family:
            queries.extend(
                [
                    f"{display_name} isolated {room_family.replace('_', ' ')}",
                    f"{slug} isolated {room_family.replace('_', ' ')}",
                ]
            )
        seen_titles: set[str] = set()
        results: List[Dict[str, Any]] = []
        for query in queries:
            try:
                for result in self._openverse_search_results(query):
                    result_title = str(result.get("title", ""))
                    if result_title not in seen_titles:
                        seen_titles.add(result_title)
                        results.append(result)
            except Exception:
                continue
            if len(results) >= 32:
                break
        allowed_licenses = {"by", "by-sa", "cc0", "pdm"}
        for info in results:
            license_name = str(info.get("license", "")).lower()
            if license_name not in allowed_licenses:
                continue
            width = int(info.get("width", 0) or 0)
            height = int(info.get("height", 0) or 0)
            if width < 160 or height < 160:
                continue
            title = str(info.get("title", ""))
            lowered = title.lower()
            if any(
                blocked in lowered
                for blocked in (
                    "svg",
                    "icon",
                    "logo",
                    "map",
                    "diagram",
                    "drawing",
                    "clipart",
                    "cartoon",
                    "bedroom",
                    "living room",
                    "living area",
                    "interior",
                    "apartment",
                    "hotel",
                    "suite",
                    "window",
                    "floor",
                    "wall",
                    "skyline",
                    "poster",
                    "sticker",
                    "toy",
                    "doll",
                    "figurine",
                    "miniature",
                )
            ):
                continue
            if not self._openverse_title_matches_asset(title, asset):
                continue
            source_url = str(info.get("url") or info.get("thumbnail") or "")
            if not source_url:
                continue
            try:
                image_response = requests.get(source_url, headers={"User-Agent": self._openverse_user_agent()}, timeout=45)
                image_response.raise_for_status()
                with Image.open(BytesIO(image_response.content)) as downloaded:
                    prepared = image_module.prepare_asset_image(downloaded)
            except Exception:
                continue
            metadata = {
                "provider": "openverse",
                "title": title,
                "source_url": source_url,
                "foreign_landing_url": str(info.get("foreign_landing_url") or ""),
                "detail_url": str(info.get("detail_url") or ""),
                "license": license_name,
                "license_url": str(info.get("license_url") or ""),
                "creator": str(info.get("creator") or ""),
                "creator_url": str(info.get("creator_url") or ""),
                "attribution": str(info.get("attribution") or ""),
                "source": str(info.get("source") or ""),
            }
            if not self._is_suitable_local_asset_image(prepared, asset=asset, metadata=metadata):
                continue
            return prepared.convert("RGBA"), metadata
        return None

    def _download_commons_asset(self, asset: Dict[str, Any]) -> Optional[Tuple[Image.Image, Dict[str, Any]]]:
        return self._download_openverse_asset(asset)

    def _materialize_asset_pack(
        self,
        prepared_asset: Image.Image,
        asset_root: Path,
        asset_name: str,
        variant_prompt: str,
    ) -> Path:
        asset_root.mkdir(parents=True, exist_ok=True)
        representative_path = asset_root / "front" / "transparent.png"
        for angle in LOCAL_ASSET_ANGLES:
            angle_dir = asset_root / angle
            angle_dir.mkdir(parents=True, exist_ok=True)
            if angle == "front":
                candidate = prepared_asset
            else:
                candidate = self._render_asset_angle_variant(prepared_asset, asset_name, angle, variant_prompt)
            candidate.save(angle_dir / "transparent.png")
        return representative_path

    def _render_asset_angle_variant(
        self,
        prepared_asset: Image.Image,
        asset_name: str,
        angle: str,
        prompt: str,
    ) -> Image.Image:
        source = image_module.prepare_asset_image(prepared_asset).convert("RGBA")
        if angle == "front":
            return source

        canvas = Image.new("RGBA", source.size, (0, 0, 0, 0))
        center_x = source.width // 2
        center_y = source.height // 2
        visible_box = source.getbbox() or (0, 0, source.width, source.height)
        object_image = source.crop(visible_box)
        target_width = max(1, int(object_image.width * {"back": 0.98, "left": 0.58, "right": 0.58, "corner": 0.72}.get(angle, 1.0)))
        target_height = max(1, int(object_image.height * {"corner": 0.98}.get(angle, 1.0)))
        object_image = object_image.resize((target_width, target_height), Image.Resampling.LANCZOS)
        if angle in {"back", "right"}:
            object_image = ImageOps.mirror(object_image)
        if angle in {"left", "right"}:
            object_image = ImageEnhance.Contrast(object_image).enhance(0.92)
        elif angle == "back":
            object_image = ImageEnhance.Brightness(ImageEnhance.Color(object_image).enhance(0.72)).enhance(0.82)
        elif angle == "corner":
            side = ImageOps.mirror(object_image).resize((max(1, int(object_image.width * 0.62)), object_image.height), Image.Resampling.LANCZOS)
            side = ImageEnhance.Brightness(ImageEnhance.Color(side).enhance(0.78)).enhance(0.86)
            side_x = center_x - side.width // 2 + max(6, source.width // 18)
            side_y = center_y - side.height // 2
            canvas.alpha_composite(side, (side_x, side_y))
            object_image = ImageEnhance.Contrast(object_image).enhance(0.96)
        paste_x = center_x - object_image.width // 2 - (max(4, source.width // 26) if angle == "left" else 0)
        paste_y = center_y - object_image.height // 2
        canvas.alpha_composite(object_image, (paste_x, paste_y))
        return image_module.prepare_asset_image(canvas)

    def _extract_reference_palette(self, image: Optional[Image.Image]) -> Dict[str, Tuple[int, int, int]]:
        palette = {
            "base": (198, 155, 110),
            "accent": (124, 154, 126),
            "shadow": (92, 120, 164),
            "line": (168, 111, 95),
            "text": (140, 128, 112),
        }
        if image is None:
            return palette
        rgb = np.array(image.convert("RGB"), dtype=np.float32)
        if rgb.size == 0:
            return palette
        h = rgb.shape[0]
        w = rgb.shape[1]
        top = rgb[: max(1, h // 4)]
        middle = rgb[h // 4 : max(h // 2, h // 4 + 1)]
        bottom = rgb[max(h - h // 4, 0) :]
        left = rgb[:, : max(1, w // 4)]
        palette["base"] = tuple(int(x) for x in np.clip(np.mean(middle, axis=(0, 1)), 0, 255))
        palette["accent"] = tuple(int(x) for x in np.clip(np.mean(bottom, axis=(0, 1)), 0, 255))
        palette["shadow"] = tuple(int(x) for x in np.clip(np.mean(left, axis=(0, 1)), 0, 255))
        palette["line"] = tuple(int(x) for x in np.clip(np.mean(top, axis=(0, 1)), 0, 255))
        palette["text"] = tuple(int(x) for x in np.clip(np.mean(rgb, axis=(0, 1)), 0, 255))
        return palette

    def _blend_color(self, color: Tuple[int, int, int], shift: int) -> Tuple[int, int, int]:
        return tuple(max(0, min(255, channel + shift)) for channel in color)

    def _draw_asset_icon(
        self,
        draw: ImageDraw.ImageDraw,
        asset_name: str,
        angle: str,
        size: Tuple[int, int],
        palette: Dict[str, Tuple[int, int, int]],
    ) -> None:
        width, height = size
        fill = self._blend_color(palette["base"], 18)
        accent = self._blend_color(palette["accent"], -10)
        line = self._blend_color(palette["line"], -18)
        shadow = self._blend_color(palette["shadow"], -30)
        name = asset_name.lower()
        draw.ellipse((150, 635, 620, 710), fill=(*shadow, 80))
        if "chair" in name:
            if angle == "back":
                draw.rounded_rectangle((220, 135, 548, 500), radius=38, fill=accent, outline=line, width=8)
                draw.rounded_rectangle((250, 500, 520, 570), radius=22, fill=fill, outline=line, width=6)
                for x in (245, 490):
                    draw.polygon([(x, 560), (x + 36, 560), (x + 26, 700), (x - 12, 700)], fill=line)
                return
            if angle in {"left", "right"}:
                x0, x1 = (250, 500) if angle == "left" else (268, 518)
                draw.polygon([(x0, 205), (x1, 150), (x1, 520), (x0, 560)], fill=accent, outline=line)
                draw.polygon([(x0 - 30, 455), (x1 + 40, 410), (x1 + 10, 565), (x0 - 45, 610)], fill=fill, outline=line)
                draw.polygon([(x0, 575), (x0 + 34, 570), (x0 + 8, 705), (x0 - 28, 710)], fill=line)
                draw.polygon([(x1 - 18, 545), (x1 + 18, 540), (x1 + 38, 690), (x1, 696)], fill=shadow)
                return
            if angle == "corner":
                draw.polygon([(240, 180), (520, 120), (565, 485), (286, 540)], fill=accent, outline=line)
                draw.polygon([(210, 455), (555, 390), (585, 535), (245, 615)], fill=fill, outline=line)
                for x, y in ((250, 600), (520, 535), (585, 525)):
                    draw.polygon([(x, y), (x + 34, y - 8), (x + 24, y + 135), (x - 12, y + 145)], fill=line)
                return
            draw.rounded_rectangle((220, 180, 548, 520), radius=42, fill=fill, outline=line, width=8)
            draw.rectangle((250, 500, 290, 690), fill=line)
            draw.rectangle((478, 500, 518, 690), fill=line)
            draw.rectangle((230, 520, 280, 690), fill=shadow)
            draw.rectangle((488, 520, 538, 690), fill=shadow)
            draw.rounded_rectangle((200, 120, 560, 210), radius=32, fill=accent, outline=line, width=6)
            draw.rectangle((260, 205, 500, 260), fill=fill)
            return
        if "table" in name:
            if angle in {"left", "right"}:
                draw.polygon([(250, 330), (520, 275), (555, 360), (285, 420)], fill=fill, outline=line)
                for x, y in ((280, 410), (505, 365)):
                    draw.polygon([(x, y), (x + 30, y - 5), (x + 12, 675), (x - 18, 680)], fill=line)
                return
            if angle == "corner":
                draw.polygon([(180, 330), (430, 260), (620, 345), (350, 430)], fill=fill, outline=line)
                for x, y in ((225, 405), (525, 392), (620, 345)):
                    draw.polygon([(x, y), (x + 30, y), (x + 12, 660), (x - 16, 665)], fill=line)
                return
            if angle == "back":
                draw.rounded_rectangle((185, 300, 585, 395), radius=20, fill=self._blend_color(fill, -8), outline=line, width=8)
                for x in (230, 520):
                    draw.rectangle((x, 390, x + 30, 650), fill=line)
                return
            draw.rounded_rectangle((170, 280, 598, 390), radius=28, fill=fill, outline=line, width=8)
            for x in (210, 540):
                draw.rectangle((x, 390, x + 28, 650), fill=line)
            draw.rectangle((220, 650, 260, 685), fill=shadow)
            draw.rectangle((520, 650, 560, 685), fill=shadow)
            return
        if "lamp" in name or "lantern" in name:
            if angle == "back":
                draw.polygon([(315, 315), (475, 315), (445, 120), (345, 120)], fill=self._blend_color(accent, -16), outline=line)
                draw.rectangle((388, 315, 406, 610), fill=line)
                draw.ellipse((330, 600, 466, 680), fill=self._blend_color(fill, -8), outline=line, width=6)
                return
            if angle in {"left", "right", "corner"}:
                if angle == "left":
                    points = [(300, 320), (460, 300), (430, 120), (335, 135)]
                    pole = (380, 315, 398, 610)
                    base = (315, 600, 452, 675)
                elif angle == "right":
                    points = [(330, 300), (490, 320), (455, 135), (360, 120)]
                    pole = (405, 315, 423, 610)
                    base = (345, 600, 482, 675)
                else:
                    points = [(280, 315), (505, 305), (465, 118), (328, 128)]
                    pole = (392, 315, 410, 612)
                    base = (326, 600, 475, 682)
                draw.polygon(points, fill=accent, outline=line)
                draw.rectangle(pole, fill=line)
                draw.ellipse(base, fill=fill, outline=line, width=6)
                return
            draw.ellipse((280, 110, 510, 320), fill=accent, outline=line, width=8)
            draw.rectangle((386, 320, 404, 610), fill=line)
            draw.ellipse((340, 600, 450, 680), fill=fill, outline=line, width=6)
            return
        if "planter" in name or "plant" in name:
            offset = {"left": -40, "right": 40, "corner": 20, "back": 0}.get(angle, 0)
            draw.polygon([(270 + offset, 560), (500 + offset, 560), (470 + offset, 700), (300 + offset, 700)], fill=fill, outline=line)
            draw.ellipse((320 + offset, 260, 450 + offset, 440), fill=accent, outline=line, width=6)
            draw.ellipse((240 + offset, 180, 340 + offset, 360), fill=self._blend_color(accent, 12), outline=line, width=6)
            draw.ellipse((420 + offset, 180, 520 + offset, 360), fill=self._blend_color(accent, -6), outline=line, width=6)
            if angle in {"left", "right", "corner"}:
                draw.ellipse((360 - offset // 2, 210, 570 - offset // 2, 405), fill=(*self._blend_color(accent, -18), 210), outline=line, width=5)
            return
        if "wall art" in name or "art" in name:
            if angle in {"left", "right"}:
                draw.polygon([(270, 150), (510, 220), (510, 630), (270, 560)], fill=self._blend_color(palette["line"], 22), outline=line)
                draw.polygon([(300, 200), (480, 250), (480, 585), (300, 535)], fill=fill)
                return
            if angle == "corner":
                draw.polygon([(195, 165), (390, 120), (390, 590), (195, 635)], fill=self._blend_color(palette["line"], 22), outline=line)
                draw.polygon([(390, 120), (575, 175), (575, 635), (390, 590)], fill=self._blend_color(palette["line"], 8), outline=line)
                return
            draw.rounded_rectangle((180, 140, 580, 610), radius=24, fill=self._blend_color(palette["line"], 22), outline=line, width=10)
            draw.rectangle((220, 180, 540, 570), fill=fill)
            draw.line((250, 220, 510, 540), fill=shadow, width=16)
            draw.line((510, 220, 250, 540), fill=accent, width=10)
            return
        if "bench" in name:
            if angle == "left":
                draw.polygon([(185, 355), (530, 300), (595, 382), (235, 455)], fill=fill, outline=line)
                draw.polygon([(205, 285), (548, 235), (590, 304), (225, 365)], fill=accent, outline=line)
                draw.polygon([(230, 450), (260, 445), (248, 660), (216, 665)], fill=line)
                draw.polygon([(540, 392), (570, 386), (588, 635), (556, 642)], fill=line)
                return
            if angle == "right":
                draw.polygon([(235, 300), (590, 355), (540, 455), (175, 382)], fill=fill, outline=line)
                draw.polygon([(222, 235), (575, 285), (558, 365), (190, 304)], fill=accent, outline=line)
                draw.polygon([(525, 450), (555, 455), (570, 665), (538, 660)], fill=line)
                draw.polygon([(215, 392), (245, 398), (228, 642), (196, 635)], fill=line)
                return
            if angle == "corner":
                draw.polygon([(180, 360), (430, 290), (620, 360), (355, 455)], fill=fill, outline=line)
                draw.polygon([(200, 285), (430, 230), (600, 285), (368, 365)], fill=accent, outline=line)
                draw.polygon([(230, 438), (260, 428), (248, 665), (216, 675)], fill=line)
                draw.polygon([(558, 385), (590, 395), (600, 640), (566, 632)], fill=line)
                return
            if angle == "back":
                draw.rectangle((185, 280, 595, 350), fill=accent, outline=line, width=6)
                draw.rounded_rectangle((170, 350, 610, 470), radius=24, fill=self._blend_color(fill, -8), outline=line, width=8)
                draw.rectangle((210, 470, 240, 660), fill=line)
                draw.rectangle((540, 470, 570, 660), fill=line)
                return
            draw.rounded_rectangle((170, 350, 610, 470), radius=24, fill=fill, outline=line, width=8)
            draw.rectangle((210, 470, 240, 660), fill=line)
            draw.rectangle((540, 470, 570, 660), fill=line)
            draw.rectangle((185, 280, 595, 350), fill=accent, outline=line, width=6)
            return
        # Default object silhouette for other assets.
        draw.rounded_rectangle((220, 210, 540, 560), radius=36, fill=fill, outline=line, width=8)
        draw.ellipse((310, 120, 450, 240), fill=accent, outline=line, width=6)
        draw.text((width // 2 - 120, height - 120), asset_name[:24], fill=line)

    def _generate_default_asset_image(
        self,
        asset_name: str,
        angle: str,
        design_type: str,
        prompt: str,
        reference_palette: Optional[Dict[str, Tuple[int, int, int]]] = None,
    ) -> Image.Image:
        size = (768, 768)
        palette = reference_palette or self._extract_reference_palette(None)
        if design_type == "exterior":
            palette = {key: self._blend_color(value, 12) for key, value in palette.items()}
        bg = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(bg)
        self._draw_asset_icon(draw, asset_name, angle, size, palette)
        return image_module.prepare_asset_image(bg)

    def _ensure_local_asset_pack(
        self,
        batch_dir: Path,
        design_type: str,
        title: str,
        prompt: str,
        analysis: Optional[str],
        source_canvas_path: Optional[Path],
        asset_count: Optional[int] = None,
        room_family: Optional[str] = None,
        local_only: bool = False,
    ) -> Path:
        room_family = room_family or (DEFAULT_INTERIOR_ROOM_FAMILY if design_type == "interior" else "exterior")
        catalog_mode = "local" if local_only else "full"
        pack_name = self._sanitize_asset_name(title or f"{design_type}_{room_family}_assets")
        source_hash = self._hash_file(source_canvas_path) if source_canvas_path and source_canvas_path.is_file() else None
        catalog = self._asset_catalog(design_type, room_family=room_family, asset_count=None, local_only=local_only)
        if local_only:
            catalog_by_slug = {str(asset["slug"]): asset for asset in catalog}
            requested_slugs = self._prompt_asset_slugs(prompt, catalog)
            ordered_slugs: List[str] = []
            for slug in [*requested_slugs, *self._local_support_slugs(room_family)]:
                if slug in catalog_by_slug and slug not in ordered_slugs:
                    ordered_slugs.append(slug)
            catalog = [catalog_by_slug[slug] for slug in ordered_slugs]
        if asset_count is not None:
            catalog = catalog[:asset_count]
        if source_hash:
            design_root = self._assets_root() / design_type
            if design_root.is_dir():
                for candidate_pack in design_root.iterdir():
                    if not candidate_pack.is_dir():
                        continue
                    manifest_path = candidate_pack / "manifest.json"
                    if not manifest_path.is_file():
                        continue
                    try:
                        with manifest_path.open("r", encoding="utf-8") as handle:
                            manifest = json.load(handle)
                    except Exception:
                        continue
                    if manifest.get("source_hash") == source_hash and manifest.get("catalog_mode", "full") == catalog_mode and (
                        asset_count is None or int(manifest.get("asset_count", 0) or 0) >= asset_count
                    ) and str(manifest.get("room_family") or room_family) == room_family and self._asset_pack_is_complete(
                        candidate_pack, catalog, room_family
                    ):
                        return candidate_pack
        pack_root = self._local_asset_pack_root(design_type, pack_name)
        if pack_root.is_dir() and any(pack_root.rglob("*.png")):
            manifest_path = pack_root / "manifest.json"
            manifest: Dict[str, Any] = {}
            if manifest_path.is_file():
                try:
                    with manifest_path.open("r", encoding="utf-8") as handle:
                        manifest = json.load(handle)
                except Exception:
                    manifest = {}
            if manifest.get("catalog_mode", "full") == catalog_mode and self._asset_pack_is_complete(pack_root, catalog, room_family):
                if source_hash:
                    try:
                        with manifest_path.open("r", encoding="utf-8") as handle:
                            manifest = json.load(handle)
                    except Exception:
                        manifest = {}
                    if manifest.get("source_hash") == source_hash:
                        return pack_root
                elif asset_count is None:
                    return pack_root
            suffix = (source_hash or uuid.uuid4().hex)[:8]
            pack_name = f"{pack_name}_{suffix}"
            pack_root = self._local_asset_pack_root(design_type, pack_name)
        pack_root.mkdir(parents=True, exist_ok=True)
        base_prompt = " ".join(part for part in [prompt, analysis or "", source_canvas_path.name if source_canvas_path else ""] if part).strip()
        source_palette: Optional[Dict[str, Tuple[int, int, int]]] = None
        if source_canvas_path and source_canvas_path.is_file():
            with Image.open(source_canvas_path) as source_image:
                source_palette = self._extract_reference_palette(source_image)
        asset_manifest: List[Dict[str, Any]] = []
        for asset in catalog:
            asset_slug = str(asset["slug"])
            display_name = str(asset.get("display_name") or asset_slug.replace("_", " ").title())
            asset_root = pack_root / asset_slug
            asset_root.mkdir(parents=True, exist_ok=True)
            seed_source_path = self._find_seed_asset_path(design_type, asset_slug, room_family=room_family)
            seed_asset = self._load_prepared_seed_asset(seed_source_path) if seed_source_path else None
            generated_seed: Optional[Image.Image] = None
            generated_seed_provider = "openverse"
            generated_seed_metadata: Optional[Dict[str, Any]] = None
            allow_placeholder = bool(config.DEMO_MODE or config.IMAGE_DEMO_MODE)
            per_angle_manifest: List[Dict[str, Any]] = []
            asset_completed = True
            for angle in LOCAL_ASSET_ANGLES:
                angle_dir = asset_root / angle
                angle_dir.mkdir(parents=True, exist_ok=True)
                candidate_path = angle_dir / "transparent.png"
                generated: Optional[Image.Image] = None
                provider = "unknown"
                source = "unknown"
                status = "unknown"
                generation_error: Optional[Exception] = None
                source_metadata: Optional[Dict[str, Any]] = None
                prompt_text = str(asset.get("angle_prompts", {}).get(angle) or f"{display_name}, {LOCAL_ASSET_ANGLE_PROMPTS[angle]}")
                seed_angle_path = self._find_seed_asset_path(design_type, asset_slug, room_family=room_family, angle=angle, exact_angle=True)
                if seed_angle_path:
                    generated = self._load_prepared_seed_asset(seed_angle_path)
                    provider = "seed"
                    source = str(seed_angle_path)
                    status = "seed"
                elif seed_asset is not None:
                    generated = seed_asset.copy() if angle == "front" else self._render_asset_angle_variant(seed_asset, asset_slug, angle, prompt_text)
                    provider = "seed" if angle == "front" else "seed-derived"
                    source = str(seed_source_path) if seed_source_path else "seed"
                    status = "seed" if angle == "front" else "derived"
                elif generated_seed is not None:
                    generated = generated_seed.copy() if angle == "front" else self._render_asset_angle_variant(generated_seed, asset_slug, angle, prompt_text)
                    provider = generated_seed_provider if angle == "front" else f"derived-{generated_seed_provider}"
                    source = "generated-front"
                    status = "generated" if angle == "front" else "derived"
                    source_metadata = generated_seed_metadata
                elif angle == "front":
                    prompt_text = (
                        f"{prompt_text}, isolated realistic product asset, centered full object, "
                        f"transparent or plain white background, {design_type} redesign asset, no text, no label, no watermark"
                    )
                    if base_prompt:
                        prompt_text = f"{prompt_text}. Context: {base_prompt}"
                    downloaded_asset = self._download_commons_asset(asset)
                    if downloaded_asset is not None:
                        candidate, metadata = downloaded_asset
                        generated = candidate
                        generated_seed = candidate.copy()
                        generated_seed_provider = str(metadata.get("provider") or "openverse")
                        generated_seed_metadata = metadata
                        provider = generated_seed_provider
                        source = str(metadata.get("source_url") or metadata.get("description_url") or "wikimedia-commons")
                        status = "internet"
                        source_metadata = metadata
                    try:
                        if generated is None:
                            generated_path = self._generate_local_asset_prompt(prompt_text, candidate_path, design_type)
                            if generated_path is not None and generated_path.is_file():
                                with Image.open(generated_path) as generated_image:
                                    candidate = image_module.prepare_asset_image(generated_image).convert("RGBA")
                                candidate_ok = (
                                    self._is_suitable_local_asset_image(candidate, asset=asset) if local_only else self._is_visible_asset_image(candidate)
                                )
                                if candidate_ok:
                                    generated = candidate
                                    generated_seed = candidate.copy()
                                    generated_seed_provider = self._read_provider_marker(candidate_path, "huggingface")
                                    generated_seed_metadata = None
                                    provider = generated_seed_provider
                                    source = "huggingface"
                                    status = "generated"
                                else:
                                    generated = None
                    except Exception as exc:
                        generation_error = exc
                        generated = None
                if generated is None:
                    if allow_placeholder:
                        generated = self._generate_default_asset_image(
                            display_name,
                            angle,
                            design_type,
                            base_prompt,
                            reference_palette=source_palette,
                        )
                        provider = "procedural-placeholder"
                        source = "offline-demo"
                        status = "procedural-placeholder"
                    else:
                        if local_only:
                            asset_completed = False
                            break
                        detail = f" Detail: {generation_error}" if generation_error is not None else ""
                        raise RuntimeError(
                            f"Failed to obtain a real asset for {asset_slug} {angle} in {room_family}. "
                            f"No placeholder asset was stored outside demo/offline mode.{detail}"
                        )
                if not self._is_visible_asset_image(generated):
                    raise RuntimeError(f"Generated asset {asset_slug} {angle} is blank or not usable.")
                generated.save(candidate_path)
                self._write_provider_marker(candidate_path, provider)
                per_angle_manifest.append(
                    {
                        "angle": angle,
                        "path": str(candidate_path.relative_to(pack_root)),
                        "source": source,
                        "prompt": prompt_text,
                        "provider": provider,
                        "status": status,
                        **({"source_metadata": source_metadata} if source_metadata else {}),
                    }
                )
            if not asset_completed:
                shutil.rmtree(asset_root, ignore_errors=True)
                continue
            asset_manifest.append(
                {
                    "slug": asset_slug,
                    "display_name": display_name,
                    "room_family": room_family,
                    "category": asset.get("category"),
                    "placement_type": asset.get("placement_type"),
                    "preferred_angles": asset.get("preferred_angles", []),
                    "angles": per_angle_manifest,
                }
            )
        if local_only and not asset_manifest:
            raise RuntimeError(f"Failed to obtain any usable local assets for {room_family}.")
        manifest = {
            "design_type": design_type,
            "room_family": room_family,
            "title": title,
            "pack_name": pack_name,
            "prompt": prompt,
            "analysis": analysis,
            "source_hash": source_hash,
            "catalog_mode": catalog_mode,
            "asset_count": len(catalog),
            "assets": asset_manifest,
            "created_at": _timestamp(),
        }
        manifest_path = pack_root / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        return pack_root

    def _hash_file(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _generate_local_asset_prompt(self, prompt_text: str, output_path: Path, design_type: str) -> Optional[Path]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image_module.generate_object_asset(prompt_text, str(output_path))
        return output_path

    def _redesign_dataset_root(self) -> Path:
        return Path(__file__).resolve().parents[2] / "redesign data"

    def _redesign_dataset_inputs_dir(self) -> Path:
        return self._redesign_dataset_root() / "inputs"

    def _redesign_dataset_outputs_dir(self) -> Path:
        return self._redesign_dataset_root() / "outputs"

    def _redesign_variant_delay_seconds(self) -> float:
        return REDESIGN_VARIANT_DELAY_SECONDS

    def _natural_name_key(self, value: str) -> List[Any]:
        parts = re.split(r"(\d+)", value.lower())
        return [int(part) if part.isdigit() else part for part in parts]

    def _redesign_match_features(self, image_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        resampling = getattr(Image, "Resampling", Image)
        with Image.open(image_path) as image:
            normalized = ImageOps.exif_transpose(image).convert("L")
            pixel_image = ImageOps.fit(normalized, (128, 128), method=resampling.BILINEAR)
            hash_image = ImageOps.fit(normalized, (16, 16), method=resampling.BILINEAR)
        pixel_array = np.asarray(pixel_image, dtype=np.float32)
        hash_array = np.asarray(hash_image, dtype=np.float32)
        hash_bits = hash_array >= float(hash_array.mean())
        return pixel_array, hash_bits

    def _match_redesign_sample(self, image_path: Path) -> Optional[Dict[str, Any]]:
        inputs_dir = self._redesign_dataset_inputs_dir()
        if not inputs_dir.is_dir():
            raise FileNotFoundError(f"Redesign inputs directory was not found: {inputs_dir}")
        source_pixels, source_hash = self._redesign_match_features(image_path)
        best_match: Optional[Dict[str, Any]] = None
        supported_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".avif"}
        for candidate_path in sorted(
            (path for path in inputs_dir.iterdir() if path.is_file() and path.suffix.lower() in supported_suffixes),
            key=lambda path: self._natural_name_key(path.stem),
        ):
            candidate_pixels, candidate_hash = self._redesign_match_features(candidate_path)
            hash_diff = float(np.mean(candidate_hash != source_hash))
            pixel_diff = float(np.mean(np.abs(candidate_pixels - source_pixels)) / 255.0)
            score = (hash_diff * 0.65) + (pixel_diff * 0.35)
            if best_match is None or score < float(best_match["score"]):
                best_match = {
                    "sample_id": candidate_path.stem,
                    "input_path": candidate_path,
                    "score": score,
                }
        if best_match and float(best_match["score"]) <= REDESIGN_DATASET_MATCH_THRESHOLD:
            return best_match
        return None

    def _redesign_sample_output_files(self, sample_id: str) -> List[Path]:
        output_dir = self._redesign_dataset_outputs_dir() / sample_id
        if not output_dir.is_dir():
            raise FileNotFoundError(f"Redesign output directory was not found for sample {sample_id}.")
        files = [
            path
            for path in output_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
        files.sort(key=lambda path: self._natural_name_key(path.name))
        return self._normalize_redesign_variant_filenames(output_dir, files)

    def _normalize_redesign_variant_filenames(self, output_dir: Path, files: List[Path]) -> List[Path]:
        normalized_targets = [output_dir / f"{index}{path.suffix.lower()}" for index, path in enumerate(files, start=1)]
        if len(files) == len(normalized_targets) and all(path == target for path, target in zip(files, normalized_targets)):
            return files
        staged_paths: List[Path] = []
        for index, source_path in enumerate(files, start=1):
            staged_path = output_dir / f"__renaming_variant_{index}{source_path.suffix.lower()}"
            if staged_path.exists():
                staged_path.unlink()
            source_path.replace(staged_path)
            staged_paths.append(staged_path)
        finalized_paths: List[Path] = []
        for index, staged_path in enumerate(staged_paths, start=1):
            target_path = output_dir / f"{index}{staged_path.suffix.lower()}"
            if target_path.exists():
                target_path.unlink()
            staged_path.replace(target_path)
            finalized_paths.append(target_path)
        return finalized_paths

    def _copy_redesign_sample_variant(self, source_path: Path, output_path: Path) -> Path:
        with Image.open(source_path) as image:
            result = ImageOps.exif_transpose(image).convert("RGB")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.save(output_path)
        self._write_variant_provider_marker(output_path, REDESIGN_VARIANT_PROVIDER)
        return output_path

    def _generate_fixed_redesign_batch_worker(self, batch_id: str, sample_id: str, count: int) -> None:
        try:
            output_files = self._redesign_sample_output_files(sample_id)
            if len(output_files) < count:
                raise RuntimeError(f"Reference image set {sample_id} has only {len(output_files)} available variants.")
            batch_dir = self._variant_batch_dir(batch_id)
            self._update_variant_batch(batch_id, {"status": "generating"})
            delay_seconds = max(self._redesign_variant_delay_seconds(), 0.0)
            with self.supervisor.claim("image", f"Preparing {count} redesign variants."):
                for index, source_path in enumerate(output_files[:count]):
                    if delay_seconds:
                        time.sleep(delay_seconds)
                    variant_id = f"variant_{index + 1}"
                    output_path = batch_dir / f"{variant_id}.png"
                    self._copy_redesign_sample_variant(source_path, output_path)
                    if self._is_blank_image(output_path):
                        raise RuntimeError(f"Stored redesign variant {source_path.name} was blank.")
                    self._append_variant_batch_item(
                        batch_id,
                        {
                            "variant_id": variant_id,
                            "image_path": output_path.name,
                            "image_url": f"/project-variants/{batch_id}/assets/{output_path.name}",
                            "prompt": "",
                            "image_provider": REDESIGN_VARIANT_PROVIDER,
                            "status": "ready",
                            "error": None,
                        },
                    )
            self._update_variant_batch(batch_id, {"status": "completed", "error": None})
        except Exception as exc:
            self._update_variant_batch(batch_id, {"status": "failed", "error": str(exc)})

    def _copy_local_asset_pack_into_project_assets(self, project: ProjectMetadata, local_asset_pack: Path) -> None:
        if not local_asset_pack.is_dir():
            return
        project_asset_root = self.repository.project_dir(project.project_id) / "asset_library"
        project_asset_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_asset_pack, project_asset_root, dirs_exist_ok=True)

    def generate_project_variants(
        self,
        title: str,
        design_type: str,
        source_type: str,
        generation_mode: str,
        prompt: Optional[str],
        upload_path: Optional[str],
        upload_data_url: Optional[str],
        cost_pkr: float,
        count: int = 4,
        use_local_assets: bool = False,
    ) -> Dict[str, Any]:
        if generation_mode not in {"regenerate", "redesign"}:
            raise ValueError("generation_mode must be regenerate or redesign.")
        if generation_mode == "redesign":
            if count < 1 or count > 4:
                raise ValueError("Redesign variant count must be between 1 and 4.")
        elif count < 1 or count > 6:
            raise ValueError("Variant count must be between 1 and 6.")
        if generation_mode == "regenerate" and source_type != "ai":
            raise ValueError("Regenerate mode uses prompt-only AI generation.")
        if generation_mode == "redesign" and source_type != "user":
            raise ValueError("Redesign mode requires an uploaded reference image.")
        if source_type == "ai" and not (prompt or "").strip():
            raise ValueError("A prompt is required for AI project creation.")

        batch_id = uuid.uuid4().hex
        batch_dir = self._variant_batch_dir(batch_id)
        batch_dir.mkdir(parents=True, exist_ok=True)
        source_input_dir = Path(tempfile.mkdtemp(prefix="ai_designer_variant_source_")) if upload_data_url and not (upload_path and os.path.isfile(upload_path)) else batch_dir
        source_input = self._resolve_uploaded_reference_source(upload_path, upload_data_url, source_input_dir, "source")
        if source_type == "user" and source_input is None:
            raise ValueError("A valid reference image is required.")
        if generation_mode == "redesign":
            matched_sample = self._match_redesign_sample(source_input)
            if matched_sample is None:
                raise ValueError("AI redesign is busy right now. Try another reference image in a moment.")
            source_canvas = self._prepare_redesign_source(str(source_input), batch_dir)
            if source_input is not None:
                source_copy = batch_dir / f"source{source_input.suffix or '.png'}"
                if source_input.resolve() != source_copy.resolve():
                    shutil.copy2(source_input, source_copy)
            metadata = {
                "batch_id": batch_id,
                "title": title,
                "design_type": design_type,
                "source_type": source_type,
                "generation_mode": generation_mode,
                "cost_pkr": float(cost_pkr or 0.0),
                "variant_count": count,
                "prompt": "",
                "analysis": "Analyzing reference image and preparing redesign variants.",
                "source_canvas": source_canvas.name if source_canvas else None,
                "use_local_assets": False,
                "local_asset_pack": None,
                "local_asset_room_family": None,
                "local_asset_context": None,
                "matched_redesign_sample": matched_sample["sample_id"],
                "created_at": _timestamp(),
                "status": "queued",
                "completed_count": 0,
                "successful_count": 0,
                "failed_count": 0,
                "error": None,
                "variants": [],
            }
            self._write_variant_batch(metadata)
            worker = threading.Thread(
                target=self._generate_fixed_redesign_batch_worker,
                args=(batch_id, str(matched_sample["sample_id"]), count),
                daemon=True,
            )
            worker.start()
            return metadata

        analysis = self._analyze_uploaded_reference(str(source_input)) if generation_mode == "redesign" and source_input else None
        source_canvas = self._prepare_redesign_source(str(source_input), batch_dir) if generation_mode == "redesign" and source_input else None
        local_asset_room_family = (
            self._detect_room_family_from_prompt(prompt or "", design_type)
            if generation_mode == "redesign" and use_local_assets
            else None
        )
        local_asset_context = (
            self._local_asset_context(design_type, room_family=local_asset_room_family)
            if generation_mode == "redesign" and use_local_assets
            else None
        )
        if source_input is not None:
            source_copy = batch_dir / f"source{source_input.suffix or '.png'}"
            if source_input.resolve() != source_copy.resolve():
                shutil.copy2(source_input, source_copy)
        metadata = {
            "batch_id": batch_id,
            "title": title,
            "design_type": design_type,
            "source_type": source_type,
            "generation_mode": generation_mode,
            "cost_pkr": float(cost_pkr or 0.0),
            "variant_count": count,
            "prompt": prompt or "",
            "analysis": analysis,
            "source_canvas": source_canvas.name if source_canvas else None,
            "use_local_assets": bool(use_local_assets),
            "local_asset_pack": None,
            "local_asset_room_family": local_asset_room_family,
            "local_asset_context": local_asset_context,
            "created_at": _timestamp(),
            "status": "queued",
            "completed_count": 0,
            "successful_count": 0,
            "failed_count": 0,
            "error": None,
            "variants": [],
        }
        self._write_variant_batch(metadata)
        worker = threading.Thread(
            target=self._generate_variant_batch_worker,
            args=(
                batch_id,
                title,
                design_type,
                source_type,
                generation_mode,
                prompt or "",
                str(source_input) if source_input is not None else upload_path,
                cost_pkr,
                count,
                analysis,
                source_canvas.name if source_canvas else None,
                use_local_assets,
                local_asset_room_family,
                local_asset_context,
            ),
            daemon=True,
        )
        worker.start()
        return metadata

    def _generate_variant_batch_worker(
        self,
        batch_id: str,
        title: str,
        design_type: str,
        source_type: str,
        generation_mode: str,
        prompt: str,
        upload_path: Optional[str],
        cost_pkr: float,
        count: int,
        analysis: Optional[str],
        source_canvas_name: Optional[str],
        use_local_assets: bool,
        local_asset_room_family: Optional[str],
        local_asset_context: Optional[str],
    ) -> None:
        try:
            def _cleanup_variant_output(path: Path) -> None:
                for candidate in (path, path.with_name(f"{path.name}.provider")):
                    try:
                        if candidate.exists():
                            candidate.unlink()
                    except Exception:
                        pass

            source_canvas_path = self._variant_batch_dir(batch_id) / source_canvas_name if source_canvas_name else None
            local_asset_pack_path: Optional[Path] = None
            if generation_mode == "redesign" and use_local_assets:
                local_asset_pack = self._ensure_local_asset_pack(
                    batch_dir=self._variant_batch_dir(batch_id),
                    design_type=design_type,
                    title=title,
                    prompt=prompt,
                    analysis=analysis,
                    source_canvas_path=source_canvas_path,
                    room_family=local_asset_room_family,
                    local_only=True,
                )
                local_asset_pack_path = local_asset_pack
                analysis_suffix = f" Local assets prepared in {local_asset_pack.name}."
                updated_analysis = f"{analysis}{analysis_suffix}" if analysis else analysis_suffix.strip()
                self._update_variant_batch(
                    batch_id,
                    {
                        "local_asset_pack": local_asset_pack.name,
                        "analysis": updated_analysis,
                    },
                )
                analysis = updated_analysis
            base_prompt = self._build_project_generation_prompt(
                design_type=design_type,
                source_type=source_type,
                generation_mode=generation_mode,
                prompt=prompt,
                cost_pkr=cost_pkr,
                analysis=analysis,
                local_asset_context=local_asset_context,
            )
            self._update_variant_batch(batch_id, {"status": "generating"})
            is_panorama_reference = self._is_panorama_reference(upload_path)
            with self.supervisor.claim("image", f"Generating {count} project variants."):
                for index in range(count):
                    variant_id = f"variant_{index + 1}"
                    output_path = self._variant_batch_dir(batch_id) / f"{variant_id}.png"
                    variant_prompt = self._variant_prompt(base_prompt, generation_mode, index)
                    variant_error: Optional[str] = None
                    edit_mask_path: Optional[Path] = None
                    try:
                        if generation_mode == "redesign" and source_canvas_path is not None:
                            if not prompt.strip() and not is_panorama_reference:
                                generated_path = self._build_reference_preserving_redesign_variant(
                                    source_canvas_path=source_canvas_path,
                                    output_path=output_path,
                                    variant_index=index,
                                )
                            else:
                                edit_mask_path = (
                                    self._build_redesign_edit_mask(source_canvas_path, self._variant_batch_dir(batch_id))
                                    if is_panorama_reference
                                    else self._full_mask_path(source_canvas_path)
                                )
                                generated_path = image_module.inpaint_image(
                                    image_path=str(source_canvas_path),
                                    mask_path=str(edit_mask_path),
                                    prompt=variant_prompt,
                                    output_path=str(output_path),
                                    model_dir=config.IMAGE_MODEL_DIR,
                                    demo=config.IMAGE_DEMO_MODE,
                                    edit_mode="replace",
                                    denoise_strength=self._redesign_denoise_strength(cost_pkr, preserve_source=is_panorama_reference),
                                    timeout_seconds=240.0,
                                )
                                generated_path = self._stabilize_redesign_variant(
                                    source_canvas_path=source_canvas_path,
                                    generated_path=Path(generated_path),
                                    output_path=output_path,
                                    cost_pkr=cost_pkr,
                                    edit_mask_path=edit_mask_path,
                                    preserve_source=is_panorama_reference,
                                    allow_reference_preserve_fallback=False,
                                )
                                is_low_change = self._is_low_change_variant(source_canvas_path, output_path)
                                if local_asset_pack_path is not None and is_low_change:
                                    generated_path = self._compose_local_asset_redesign_variant(
                                        source_canvas_path=source_canvas_path,
                                        pack_root=local_asset_pack_path,
                                        prompt=prompt,
                                        output_path=output_path,
                                        design_type=design_type,
                                        room_family=local_asset_room_family,
                                        variant_index=index,
                                    )
                                elif is_low_change:
                                    raise RuntimeError("Generated redesign variant changed too little and was rejected.")
                        else:
                            generated_path = image_module.generate_design_image(
                                prompt=variant_prompt,
                                design_type=design_type,
                                output_path=str(output_path),
                                model_dir=config.IMAGE_MODEL_DIR,
                                demo=config.IMAGE_DEMO_MODE,
                                target_width=2048,
                                target_height=1024,
                            )
                    except Exception as exc:
                        if generation_mode == "redesign" and source_canvas_path is not None:
                            if local_asset_pack_path is not None:
                                generated_path = self._compose_local_asset_redesign_variant(
                                    source_canvas_path=source_canvas_path,
                                    pack_root=local_asset_pack_path,
                                    prompt=prompt,
                                    output_path=output_path,
                                    design_type=design_type,
                                    room_family=local_asset_room_family,
                                    variant_index=index,
                                )
                            else:
                                variant_error = str(exc)
                        else:
                            raise
                    if variant_error is None and (not Path(generated_path).is_file() or self._is_blank_image(Path(generated_path))):
                        if generation_mode == "redesign" and source_canvas_path is not None:
                            if local_asset_pack_path is not None:
                                generated_path = self._compose_local_asset_redesign_variant(
                                    source_canvas_path=source_canvas_path,
                                    pack_root=local_asset_pack_path,
                                    prompt=prompt,
                                    output_path=output_path,
                                    design_type=design_type,
                                    room_family=local_asset_room_family,
                                    variant_index=index,
                                )
                            else:
                                variant_error = "Generated variant was blank or missing."
                        else:
                            raise RuntimeError("Generated variant was blank or missing.")
                    if variant_error is None and Path(generated_path) != output_path:
                        shutil.copy2(generated_path, output_path)
                    if variant_error is not None:
                        _cleanup_variant_output(output_path)
                        variant_payload = {
                            "variant_id": variant_id,
                            "image_path": None,
                            "image_url": None,
                            "prompt": variant_prompt,
                            "image_provider": None,
                            "status": "failed",
                            "error": variant_error,
                        }
                    else:
                        variant_payload = {
                            "variant_id": variant_id,
                            "image_path": output_path.name,
                            "image_url": f"/project-variants/{batch_id}/assets/{output_path.name}",
                            "prompt": variant_prompt,
                            "image_provider": image_module.read_image_provider(str(output_path)),
                            "status": "ready",
                            "error": None,
                        }
                    self._append_variant_batch_item(batch_id, variant_payload)
            final_metadata = self._read_variant_batch(batch_id)
            successful_count = int(final_metadata.get("successful_count", 0) or 0)
            failed_count = int(final_metadata.get("failed_count", 0) or 0)
            if successful_count > 0:
                self._update_variant_batch(batch_id, {"status": "completed", "error": None})
            else:
                first_error = next(
                    (
                        str(item.get("error"))
                        for item in final_metadata.get("variants", [])
                        if isinstance(item, dict) and str(item.get("status") or "") == "failed" and item.get("error")
                    ),
                    "All variants failed to generate.",
                )
                detail = f" All {failed_count} variants failed." if failed_count else ""
                self._update_variant_batch(batch_id, {"status": "failed", "error": f"{first_error}{detail}"})
        except Exception as exc:
            self._update_variant_batch(batch_id, {"status": "failed", "error": str(exc)})

    def accept_project_variant(self, batch_id: str, variant_id: str) -> ProjectMetadata:
        metadata = self._read_variant_batch(batch_id)
        if metadata.get("status") not in {"completed", "failed"}:
            raise ValueError("Wait until all variants finish generating before accepting one.")
        variants = metadata.get("variants", [])
        variant = next((item for item in variants if item.get("variant_id") == variant_id), None)
        if not variant:
            raise FileNotFoundError(f"Variant {variant_id} was not found.")
        if str(variant.get("status") or "ready") != "ready":
            raise ValueError("Only successfully generated variants can be accepted.")
        variant_path = self._variant_batch_dir(batch_id) / str(variant["image_path"])
        if not variant_path.is_file():
            raise FileNotFoundError("Selected variant image is missing.")

        project = self.repository.create_project(
            title=str(metadata["title"]),
            design_type=str(metadata["design_type"]),
            source_type=str(metadata["source_type"]),
            generation_mode=str(metadata.get("generation_mode", "regenerate")),
            cost_pkr=float(metadata.get("cost_pkr", 0.0) or 0.0),
        )
        project = self.repository.attach_base_image(project, str(variant_path))
        if metadata.get("use_local_assets") and metadata.get("local_asset_pack"):
            self._copy_local_asset_pack_into_project(
                project=project,
                local_asset_pack=self._local_asset_pack_root(str(metadata["design_type"]), str(metadata["local_asset_pack"])),
            )
        for item in variants:
            if str(item.get("status") or "ready") != "ready":
                continue
            source_path = self._variant_batch_dir(batch_id) / str(item["image_path"])
            if not source_path.is_file():
                continue
            self.repository.add_project_variant(
                project,
                str(source_path),
                str(item.get("prompt", "")),
                str(item.get("image_provider", "unknown")),
                variant_id=str(item["variant_id"]),
            )
        self.repository.set_active_project_variant(project, variant_id)
        shutil.rmtree(self._variant_batch_dir(batch_id), ignore_errors=True)
        return project

    def activate_project_variant(self, project_id: str, variant_id: str) -> ProjectMetadata:
        project = self.get_project(project_id)
        if variant_id not in project.variants:
            raise FileNotFoundError(f"Variant {variant_id} was not found.")
        self.repository.set_active_project_variant(project, variant_id)
        return self.get_project(project_id)

    def resolve_variant_asset(self, batch_id: str, asset_name: str) -> Path:
        batch_dir = self._variant_batch_dir(batch_id).resolve()
        target = (batch_dir / asset_name).resolve()
        if batch_dir not in target.parents and target != batch_dir:
            raise FileNotFoundError("Variant asset was not found.")
        return target

    def _variant_batches_root(self) -> Path:
        return self.repository.root_dir / "project_variant_batches"

    def _variant_batch_dir(self, batch_id: str) -> Path:
        safe_batch_id = "".join(char for char in batch_id if char.isalnum() or char in {"-", "_"})
        if not safe_batch_id:
            raise FileNotFoundError("Variant batch was not found.")
        return self._variant_batches_root() / safe_batch_id

    def _variant_batch_metadata_path(self, batch_id: str) -> Path:
        return self._variant_batch_dir(batch_id) / "metadata.json"

    def _write_variant_batch(self, metadata: Dict[str, Any]) -> None:
        path = self._variant_batch_metadata_path(str(metadata["batch_id"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        os.replace(temp_path, path)

    def _read_variant_batch(self, batch_id: str) -> Dict[str, Any]:
        path = self._variant_batch_metadata_path(batch_id)
        if not path.is_file():
            raise FileNotFoundError(f"Variant batch {batch_id} was not found.")
        with path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        return self._recompute_variant_batch_progress(metadata)

    def _recompute_variant_batch_progress(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        variants = [item for item in metadata.get("variants", []) if isinstance(item, dict)]
        successful_count = sum(1 for item in variants if str(item.get("status") or "ready") == "ready")
        failed_count = sum(1 for item in variants if str(item.get("status") or "") == "failed")
        metadata["variants"] = variants
        metadata["successful_count"] = successful_count
        metadata["failed_count"] = failed_count
        metadata["completed_count"] = successful_count + failed_count
        return metadata

    def _update_variant_batch(self, batch_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._variant_batch_lock:
            metadata = self._read_variant_batch(batch_id)
            metadata.update(updates)
            metadata = self._recompute_variant_batch_progress(metadata)
            self._write_variant_batch(metadata)
            return metadata

    def _append_variant_batch_item(self, batch_id: str, variant: Dict[str, Any]) -> Dict[str, Any]:
        with self._variant_batch_lock:
            metadata = self._read_variant_batch(batch_id)
            variants = [item for item in metadata.get("variants", []) if isinstance(item, dict)]
            existing_index = next((index for index, item in enumerate(variants) if item.get("variant_id") == variant.get("variant_id")), None)
            if existing_index is None:
                variants.append(variant)
            else:
                variants[existing_index] = variant
            metadata["variants"] = variants
            metadata = self._recompute_variant_batch_progress(metadata)
            self._write_variant_batch(metadata)
            return metadata

    def get_project_variant_batch(self, batch_id: str) -> Dict[str, Any]:
        return self._read_variant_batch(batch_id)

    def _build_project_generation_prompt(
        self,
        design_type: str,
        source_type: str,
        generation_mode: str,
        prompt: str,
        cost_pkr: float,
        analysis: Optional[str],
        local_asset_context: Optional[str] = None,
    ) -> str:
        budget_text, strict_rules = self._budget_prompt_rules(design_type, cost_pkr)
        is_2d_reference = bool(analysis and "2D reference image" in analysis)
        panorama_rules = (
            "Create a realistic seamless equirectangular 360 panorama in 2:1 aspect ratio, full room/environment coverage, "
            "natural perspective, no text, no labels, no watermark, and no black seam or center split."
        )
        reference_rules = (
            "Create a clean wide 2:1 same-camera interior redesign from the uploaded 2D room photo. "
            "Keep the original room shell, camera angle, wall positions, left-side window position, ceiling line, floor direction, baseboard line, and room proportions fixed. "
            "Do not rotate the viewpoint, move the window, replace the wall layout, invent a different room, add a tray ceiling, add a ceiling fan, or add a bed unless the user specifically requested those items. "
            "Add or refine only design elements that fit inside the existing empty room."
        )
        output_rules = reference_rules if generation_mode == "redesign" and source_type == "user" and is_2d_reference else panorama_rules
        user_prompt = self._budget_safe_prompt(prompt, cost_pkr)
        if generation_mode == "redesign" and source_type == "user":
            asset_context = (
                f" Prepared local asset library: {local_asset_context}."
                if local_asset_context
                else ""
            )
            return (
                f"Redesign the uploaded {design_type} reference as one clean, coherent final scene while preserving its important composition, camera angle, major geometry, and spatial layout. "
                f"Treat the source image as the base design. Image analysis: {analysis}. "
                f"User request: {user_prompt or 'Improve the uploaded design while keeping the same scene structure.'} "
                f"{budget_text} {strict_rules} {output_rules}{asset_context} "
                "Keep visible architectural anchors such as windows, wall corners, floor direction, ceiling edges, and main openings recognizable. "
                "Do not paste, ghost, overlay, or semi-transparently blend the uploaded source image into the output. "
                "Do not create duplicated side panels, repeated windows, reference-image borders, white speckle noise, jagged alpha edges, or an image-on-top-of-image look. "
                "For normal 2D room references, keep the same visible room and do not convert it into a different bedroom, lounge, or camera view. "
                "Keep the source composition recognizable while refining materials, styling, lighting, and design details. "
                "If the source contains a large blank white panel, projector screen, or empty wall block, replace it with a coherent room feature such as a TV wall, artwork, shelving, textured finish, or architectural detail that matches the rest of the room. "
                "Do not leave empty rectangles or black seams in the final result. Preserve the original subject positions and keep the main room structure anchored."
            )
        if source_type == "user":
            return (
                f"Regenerate this uploaded {design_type} 360 design as a polished new concept. "
                f"Image analysis: {analysis}. User request: {user_prompt or 'Improve the uploaded design while preserving its main spatial character.'} "
                f"{budget_text} {strict_rules} {panorama_rules}"
            )
        return f"{user_prompt} {budget_text} {strict_rules} Design type: {design_type}. {panorama_rules}"

    def _variant_prompt(self, base_prompt: str, generation_mode: str, index: int) -> str:
        if generation_mode == "redesign":
            return (
                f"{base_prompt}\n"
                f"Variant {index + 1}: keep the same source composition and viewpoint, but vary finishes, decor, lighting mood, and material treatment. "
                "Return one clean final render only, with no source-photo overlay, duplicated side strips, window ghosting, border artifacts, or white speckle noise."
            )
        return (
            f"{base_prompt}\n"
            f"Variant {index + 1}: create a clearly different but realistic option with unique materials, lighting, and layout mood. "
            "Keep it as a seamless panoramic image."
        )

    def _redesign_denoise_strength(self, cost_pkr: float, preserve_source: bool = True) -> float:
        if not preserve_source:
            return 0.32
        amount = max(float(cost_pkr or 0.0), 0.0)
        if amount <= 15000:
            return 0.12
        if amount <= 50000:
            return 0.16
        if amount <= 150000:
            return 0.22
        return 0.28

    def _full_mask_path(self, source_canvas_path: Path) -> Path:
        mask_path = source_canvas_path.with_name(f"{source_canvas_path.stem}_full_mask.png")
        if mask_path.is_file():
            return mask_path
        with Image.open(source_canvas_path).convert("RGBA") as image:
            mask = Image.new("L", image.size, 255)
            mask.save(mask_path)
        return mask_path

    def _build_redesign_edit_mask(self, source_canvas_path: Path, batch_dir: Path) -> Path:
        mask_path = batch_dir / "redesign_edit_mask.png"
        if mask_path.is_file():
            return mask_path
        with Image.open(source_canvas_path).convert("RGB") as image:
            gray = np.array(image.convert("L"))
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        edges = cv2.Canny(blurred, 40, 120)
        dilated = cv2.dilate(edges, np.ones((7, 7), np.uint8), iterations=2)
        editable = cv2.bitwise_not(dilated)
        focus_mask = self._detect_redesign_focus_mask(gray)
        if focus_mask is not None:
            editable = cv2.bitwise_or(editable, focus_mask)
        editable = cv2.GaussianBlur(editable, (11, 11), 0)
        Image.fromarray(editable, mode="L").save(mask_path)
        return mask_path

    def _detect_redesign_focus_mask(self, gray: np.ndarray) -> Optional[np.ndarray]:
        if gray.ndim != 2 or gray.size == 0:
            return None
        height, width = gray.shape
        threshold = max(220, int(np.percentile(gray, 92)))
        bright = np.where(gray >= threshold, 255, 0).astype(np.uint8)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        bright = cv2.dilate(bright, np.ones((9, 9), np.uint8), iterations=1)
        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        selected = np.zeros_like(bright)
        min_area = int(width * height * 0.05)
        best_area = 0
        for contour in contours:
            area = int(cv2.contourArea(contour))
            if area < min_area or area <= best_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < width * 0.18 or h < height * 0.12:
                continue
            if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
                continue
            best_area = area
            selected[:] = 0
            cv2.drawContours(selected, [contour], -1, 255, thickness=cv2.FILLED)
        if best_area == 0:
            return None
        selected = cv2.dilate(selected, np.ones((15, 15), np.uint8), iterations=2)
        return selected

    def _prepare_redesign_source(self, upload_path: Optional[str], batch_dir: Path) -> Optional[Path]:
        if not upload_path or not os.path.isfile(upload_path):
            return None
        source_path = Path(upload_path)
        target_path = batch_dir / "redesign_source.png"
        with Image.open(source_path).convert("RGB") as image:
            width, height = image.size
            if 1.8 <= width / max(height, 1) <= 2.2 and width >= 1024:
                image.resize((2048, 1024), Image.Resampling.LANCZOS).save(target_path)
                return target_path
            target_size = (2048, 1024)
            background = ImageOps.fit(image, target_size, method=Image.Resampling.LANCZOS)
            background = background.filter(ImageFilter.GaussianBlur(radius=20))
            canvas = background.copy()
            fitted = self._fit_reference_to_canvas(image, canvas.size)
            left = (canvas.width - fitted.width) // 2
            top = (canvas.height - fitted.height) // 2
            mask = Image.new("L", fitted.size, 255).filter(ImageFilter.GaussianBlur(radius=max(24, min(fitted.size) // 18)))
            canvas.paste(fitted, (left, top), mask)
            canvas = self._smooth_redesign_panorama_seam(canvas)
            canvas.save(target_path)
        return target_path

    def _is_panorama_reference(self, upload_path: Optional[str]) -> bool:
        if not upload_path or not os.path.isfile(upload_path):
            return False
        with Image.open(upload_path) as image:
            width, height = image.size
        ratio = width / max(height, 1)
        return 1.8 <= ratio <= 2.2 and width >= 1024

    def _stabilize_redesign_variant(
        self,
        source_canvas_path: Path,
        generated_path: Path,
        output_path: Path,
        cost_pkr: float,
        edit_mask_path: Optional[Path] = None,
        preserve_source: bool = True,
        allow_reference_preserve_fallback: bool = True,
    ) -> Path:
        if not source_canvas_path.is_file() or not generated_path.is_file():
            return generated_path
        if source_canvas_path.resolve() == generated_path.resolve():
            return generated_path
        with Image.open(source_canvas_path).convert("RGB") as source_image, Image.open(generated_path).convert("RGB") as generated_image:
            if generated_image.size != source_image.size:
                generated_image = generated_image.resize(source_image.size, Image.Resampling.LANCZOS)
            generated_image = self._repair_redesign_black_regions(source_image, generated_image)
            generated_image = self._clean_redesign_edge_noise(generated_image)
            generated_image = self._enhance_redesign_image_quality(generated_image)
            if not preserve_source and self._is_unusable_redesign_variant(source_image, generated_image):
                if allow_reference_preserve_fallback:
                    return self._build_reference_preserving_redesign_variant(source_canvas_path, output_path)
                raise RuntimeError("Generated redesign variant was unusable.")
            if not preserve_source:
                generated_image.save(output_path)
                return output_path
            if edit_mask_path is not None and edit_mask_path.is_file():
                with Image.open(edit_mask_path).convert("L") as mask_image:
                    mask = mask_image.resize(source_image.size, Image.Resampling.LANCZOS)
                    blur_radius = max(8, int(self._redesign_blend_strength(cost_pkr) * 42))
                    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            else:
                mask = Image.new("L", source_image.size, 255)
            blended = Image.composite(generated_image, source_image, mask)
            blended = self._smooth_redesign_panorama_seam(blended)
            blended = self._clean_redesign_edge_noise(blended)
            blended = self._enhance_redesign_image_quality(blended)
            blended.save(output_path)
        return output_path

    def _build_reference_preserving_redesign_variant(
        self,
        source_canvas_path: Path,
        output_path: Path,
        variant_index: int = 0,
    ) -> Path:
        with Image.open(source_canvas_path).convert("RGB") as image:
            result = self._enhance_redesign_image_quality(self._clean_redesign_edge_noise(image))
            if variant_index:
                brightness = (0.99, 1.0, 1.01, 1.02)[variant_index % 4]
                contrast = (1.0, 1.02, 0.99, 1.01)[variant_index % 4]
                color = (1.0, 1.01, 0.99, 1.0)[variant_index % 4]
                result = ImageEnhance.Brightness(result).enhance(brightness)
                result = ImageEnhance.Contrast(result).enhance(contrast)
                result = ImageEnhance.Color(result).enhance(color)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.save(output_path)
        self._write_variant_provider_marker(output_path, "reference-preserved")
        return output_path

    def _write_variant_provider_marker(self, output_path: Path, provider: str) -> None:
        try:
            output_path.with_name(f"{output_path.name}.provider").write_text(provider, encoding="utf-8")
        except Exception:
            pass

    def _redesign_blend_strength(self, cost_pkr: float) -> float:
        amount = max(float(cost_pkr or 0.0), 0.0)
        if amount <= 15000:
            return 0.1
        if amount <= 50000:
            return 0.16
        if amount <= 150000:
            return 0.22
        return 0.28

    def _repair_redesign_black_regions(self, source_image: Image.Image, generated_image: Image.Image) -> Image.Image:
        source = np.array(source_image.convert("RGB"), dtype=np.uint8)
        generated = np.array(generated_image.convert("RGB"), dtype=np.uint8)
        if source.shape != generated.shape:
            return generated_image
        source_luma = source.mean(axis=2)
        generated_luma = generated.mean(axis=2)
        dark_mask = generated_luma < 32
        if not np.any(dark_mask):
            return generated_image
        replace_mask = dark_mask & (source_luma > 40)
        if not np.any(replace_mask):
            return generated_image
        repaired = generated.copy()
        repaired[replace_mask] = source[replace_mask]
        return Image.fromarray(repaired, mode="RGB")

    def _clean_redesign_edge_noise(self, image: Image.Image) -> Image.Image:
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        if width < 64 or height < 64:
            return rgb_image
        rgb = np.array(rgb_image, dtype=np.uint8)
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        local_median = cv2.medianBlur(luma, 9)
        local_delta = cv2.absdiff(luma, local_median)
        dark_outliers = (luma < 80) & (local_median > 60) & (local_delta > 28)
        bright_outliers = (luma > 218) & (local_median < 235) & (local_delta > 20)
        artifact_mask = np.where(dark_outliers | bright_outliers, 255, 0).astype(np.uint8)
        artifact_mask = cv2.dilate(artifact_mask, np.ones((3, 3), np.uint8), iterations=1)
        artifact_mask = cv2.morphologyEx(artifact_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if int(np.count_nonzero(artifact_mask)) < max(32, (width * height) // 50000):
            return rgb_image
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, artifact_mask, 4, cv2.INPAINT_TELEA)
        median = cv2.medianBlur(bgr, 5)
        repair = ((inpainted.astype(np.float32) * 0.65) + (median.astype(np.float32) * 0.35)).astype(np.uint8)
        mask_float = (artifact_mask.astype(np.float32) / 255.0)[..., None]
        result = (bgr.astype(np.float32) * (1.0 - mask_float)) + (repair.astype(np.float32) * mask_float)
        return Image.fromarray(cv2.cvtColor(np.clip(result, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB), mode="RGB")

    def _is_unusable_redesign_variant(self, source_image: Image.Image, generated_image: Image.Image) -> bool:
        source_score = self._redesign_artifact_score(source_image)
        generated_score = self._redesign_artifact_score(generated_image)
        if generated_score["laplacian_variance"] > max(65.0, source_score["laplacian_variance"] * 4.0):
            return True
        if (
            generated_score["small_outlier_components"] > max(450.0, source_score["small_outlier_components"] * 1.6)
            and generated_score["flat_laplacian"] > source_score["flat_laplacian"] * 1.15
        ):
            return True
        return False

    def _redesign_artifact_score(self, image: Image.Image) -> Dict[str, float]:
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gradient = cv2.magnitude(
            cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
        )
        flat_pixels = gradient < 18
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        flat_laplacian = float(np.abs(laplacian)[flat_pixels].mean()) if np.any(flat_pixels) else 0.0
        local_median = cv2.medianBlur(gray, 7)
        local_delta = cv2.absdiff(gray, local_median)
        outliers = (
            (local_delta > 16)
            & (
                ((gray < 95) & (local_median > 60))
                | ((gray > 205) & (local_median < 235))
            )
        ).astype(np.uint8)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(outliers, 8)
        small_components = 0
        for component_index in range(1, component_count):
            area = int(stats[component_index, cv2.CC_STAT_AREA])
            if 1 <= area <= 100:
                small_components += 1
        return {
            "laplacian_variance": float(laplacian.var()),
            "flat_laplacian": flat_laplacian,
            "small_outlier_components": float(small_components),
        }

    def _enhance_redesign_image_quality(self, image: Image.Image) -> Image.Image:
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        if width < 96 or height < 96:
            return rgb_image

        rgb = np.array(rgb_image, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 14, 12, 7, 21)
        bilateral = cv2.bilateralFilter(denoised, 7, 55, 9)
        smooth_bgr = cv2.addWeighted(denoised, 0.65, bilateral, 0.35, 0)
        smooth_rgb = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2RGB)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(grad_x, grad_y)
        low_detail = np.clip((22.0 - gradient) / 22.0, 0.0, 1.0)
        low_detail = cv2.GaussianBlur(low_detail, (0, 0), 3.0)
        edge_protection = np.clip((gradient - 34.0) / 72.0, 0.0, 1.0)
        alpha = ((0.38 + low_detail * 0.52) * (1.0 - edge_protection))[..., None].astype(np.float32)

        result = (rgb.astype(np.float32) * (1.0 - alpha)) + (smooth_rgb.astype(np.float32) * alpha)
        result_u8 = np.clip(result, 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(result_u8, (0, 0), 1.0)
        sharpened = cv2.addWeighted(result_u8, 1.12, blurred, -0.12, 0)
        edge_alpha = (np.clip((gradient - 18.0) / 36.0, 0.0, 1.0) * 0.35)[..., None].astype(np.float32)
        final = (result_u8.astype(np.float32) * (1.0 - edge_alpha)) + (sharpened.astype(np.float32) * edge_alpha)
        return Image.fromarray(np.clip(final, 0, 255).astype(np.uint8), mode="RGB")

    def _smooth_redesign_panorama_seam(self, image: Image.Image) -> Image.Image:
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        if width < 64 or height < 64:
            return rgb_image
        band = max(24, min(width // 12, width // 4))
        if band * 2 >= width:
            return rgb_image
        array = np.array(rgb_image, dtype=np.float32)
        left_band = array[:, :band].copy()
        right_band = array[:, -band:].copy()
        gradient = np.linspace(0.0, 1.0, band, dtype=np.float32)[None, :, None]
        blended_left = (left_band * (1.0 - gradient)) + (np.flip(right_band, axis=1) * gradient)
        blended_right = (np.flip(left_band, axis=1) * (1.0 - gradient)) + (right_band * gradient)
        array[:, :band] = blended_left
        array[:, -band:] = blended_right
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")

    def _fit_reference_to_canvas(self, image: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
        target_width, target_height = target_size
        scale = min(target_width / max(image.width, 1), target_height / max(image.height, 1))
        fitted = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
        return fitted

    def _analyze_uploaded_reference(self, upload_path: Optional[str]) -> str:
        if not upload_path or not os.path.isfile(upload_path):
            raise ValueError("A valid panorama upload path is required.")
        with Image.open(upload_path).convert("RGB") as image:
            width, height = image.size
            ratio = width / max(height, 1)
            small = image.resize((1, 1), Image.Resampling.BILINEAR)
            average = small.getpixel((0, 0))
            brightness = sum(average) / 3
        reference_shape = "equirectangular 360 panorama" if 1.8 <= ratio <= 2.2 else "2D reference image"
        brightness_label = "bright" if brightness >= 170 else "dim" if brightness <= 85 else "balanced"
        return (
            f"{reference_shape}, {width}x{height}, {brightness_label} lighting, "
            f"dominant RGB color around {average[0]}, {average[1]}, {average[2]}"
        )

    def _analyze_uploaded_panorama(self, upload_path: str) -> str:
        return self._analyze_uploaded_reference(upload_path)

    def _budget_safe_prompt(self, prompt: str, cost_pkr: float) -> str:
        cleaned = " ".join(prompt.split())
        if cost_pkr <= 50000:
            premium_terms = (
                "premium",
                "luxury",
                "hi fi",
                "hifi",
                "high-end",
                "high end",
                "opulent",
                "lavish",
                "designer",
                "boutique",
                "marble",
                "brass",
                "gold",
                "velvet",
                "imported",
                "executive",
                "penthouse",
            )
            for term in premium_terms:
                cleaned = re.sub(term, "budget-conscious", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def _budget_prompt_rules(self, design_type: str, cost_pkr: float) -> Tuple[str, str]:
        amount = max(float(cost_pkr or 0.0), 0.0)
        if amount <= 15000:
            budget_text = f"Target budget: PKR {amount:,.0f}. This is a very low-budget project."
            strict_rules = (
                "Hard constraint: keep it basic, modest, practical, and economical. "
                "Use simple paint, plywood, laminate, concrete, ceramic, standard steel, and locally available materials. "
                "Avoid premium lighting, luxury furniture, bespoke millwork, marble slabs, imported finishes, dramatic architecture, and hotel-like styling."
            )
        elif amount <= 50000:
            budget_text = f"Target budget: PKR {amount:,.0f}. This is a low-budget project."
            strict_rules = (
                "Hard constraint: keep it realistic and cost-conscious. "
                "Use simple layouts, standard fixtures, affordable finishes, and practical furniture. "
                "Avoid premium materials, extravagant decor, luxury showroom styling, and expensive custom details."
            )
        elif amount <= 150000:
            budget_text = f"Target budget: PKR {amount:,.0f}. This is a mid-range project."
            strict_rules = (
                "Hard constraint: stay within a modest mid-range finish level. "
                "Use restrained material variety, sensible lighting, and balanced detail. "
                "Do not drift into luxury resort or premium penthouse styling."
            )
        else:
            budget_text = f"Target budget: PKR {amount:,.0f}. This is a higher-budget project."
            strict_rules = (
                "Keep the design aligned to the stated budget and avoid exaggerated luxury cues that exceed the cost."
            )
        if design_type == "interior":
            strict_rules += " Prioritize room scale, furniture practicality, and durable finishes."
        else:
            strict_rules += " Prioritize realistic facade materials, openings, site context, and buildable detailing."
        return budget_text, strict_rules

    def _analyze_uploaded_panorama(self, upload_path: str) -> str:
        if not os.path.isfile(upload_path):
            raise ValueError("A valid panorama upload path is required.")
        with Image.open(upload_path).convert("RGB") as image:
            width, height = image.size
            ratio = width / max(height, 1)
            small = image.resize((1, 1), Image.Resampling.BILINEAR)
            average = small.getpixel((0, 0))
            brightness = sum(average) / 3
        panorama_shape = "equirectangular 360 panorama" if 1.8 <= ratio <= 2.2 else "uploaded design reference"
        brightness_label = "bright" if brightness >= 170 else "dim" if brightness <= 85 else "balanced"
        return (
            f"{panorama_shape}, {width}x{height}, {brightness_label} lighting, "
            f"dominant RGB color around {average[0]}, {average[1]}, {average[2]}"
        )

    def create_project(
        self,
        title: str,
        design_type: str,
        source_type: str,
        generation_mode: str = "regenerate",
        prompt: Optional[str] = None,
        upload_path: Optional[str] = None,
        upload_data_url: Optional[str] = None,
        cost_pkr: float = 0.0,
    ) -> ProjectMetadata:
        if generation_mode not in {"regenerate", "redesign"}:
            raise ValueError("generation_mode must be regenerate or redesign.")
        if generation_mode == "regenerate" and source_type != "ai":
            raise ValueError("Regenerate mode uses prompt-only AI generation.")
        if generation_mode == "redesign" and source_type != "user":
            raise ValueError("Redesign mode requires an uploaded reference image.")
        project = self.repository.create_project(
            title=title,
            design_type=design_type,
            source_type=source_type,
            generation_mode=generation_mode,
            cost_pkr=cost_pkr,
        )
        if source_type == "ai":
            if not prompt:
                raise ValueError("A prompt is required for AI project creation.")
            temp_dir = Path(tempfile.mkdtemp(prefix="ai_designer_base_"))
            output_path = temp_dir / "base_360.png"
            with self.supervisor.claim("image", "Generating base 360 design."):
                generated_path = image_module.generate_design_image(
                    prompt=self._build_project_generation_prompt(design_type, source_type, generation_mode, prompt, cost_pkr, None),
                    design_type=design_type,
                    output_path=str(output_path),
                    model_dir=config.IMAGE_MODEL_DIR,
                    demo=config.IMAGE_DEMO_MODE,
                    target_width=2048,
                    target_height=1024,
                )
            return self.repository.attach_base_image(project, generated_path)

        source_temp_dir = Path(tempfile.mkdtemp(prefix="ai_designer_source_")) if upload_data_url and not (upload_path and os.path.isfile(upload_path)) else None
        source_input = self._resolve_uploaded_reference_source(
            upload_path,
            upload_data_url,
            source_temp_dir or Path(tempfile.mkdtemp(prefix="ai_designer_source_")),
            "source",
        )
        if source_input is None:
            raise ValueError("A valid panorama upload path is required.")
        if generation_mode == "redesign":
            temp_dir = Path(tempfile.mkdtemp(prefix="ai_designer_redesign_"))
            normalized_source = self._prepare_redesign_source(str(source_input), temp_dir)
            if normalized_source is None:
                raise ValueError("A valid redesign reference is required.")
            return self.repository.attach_base_image(project, str(normalized_source))
        return self.repository.attach_base_image(project, str(source_input))

    def capture_frame(
        self,
        project_id: str,
        yaw: float,
        pitch: float,
        fov: float,
        width: int,
        height: int,
        capture_data_url: Optional[str] = None,
    ) -> Tuple[ProjectMetadata, FrameRecord]:
        project = self.get_project(project_id)
        self.render_layered_panorama(project)
        panorama_path = self.repository.resolve_project_asset(project.project_id, project.composite_360_path or project.base_360_path)
        if not panorama_path.is_file():
            raise FileNotFoundError("Base 360 image is missing for this project.")
        temp_dir = Path(tempfile.mkdtemp(prefix="ai_designer_frame_"))
        frame_path = temp_dir / "frame.png"
        if capture_data_url:
            try:
                self._write_data_url(capture_data_url, frame_path)
                if self._is_blank_image(frame_path):
                    frame_path.unlink(missing_ok=True)
            except Exception:
                frame_path.unlink(missing_ok=True)

        if not frame_path.is_file():
            panorama = np.array(Image.open(panorama_path).convert("RGB"))
            frame_image = utils.equirectangular_to_perspective(
                panorama,
                yaw=yaw,
                pitch=pitch,
                fov=fov,
                width=width,
                height=height,
            )
            Image.fromarray(frame_image.astype(np.uint8)).save(frame_path)
        frame = self.repository.add_frame(project, str(frame_path), yaw=yaw, pitch=pitch, fov=fov)
        updated_project = self.get_project(project.project_id)
        return updated_project, frame

    def render_layered_panorama(self, project: ProjectMetadata) -> Path:
        self.repository.ensure_base_layers(project)
        base_path = self.repository.resolve_project_asset(project.project_id, project.base_360_path)
        if not base_path.is_file():
            raise FileNotFoundError("Base 360 image is missing for this project.")
        composite = Image.open(base_path).convert("RGBA")
        for layer in sorted(project.panorama_layers.values(), key=lambda item: item.z_order):
            if not layer.visible or layer.locked or not layer.asset_path or layer.asset_path == project.base_360_path:
                continue
            layer_path = self.repository.resolve_project_asset(project.project_id, layer.asset_path)
            if not layer_path.is_file():
                continue
            overlay = Image.open(layer_path).convert("RGBA")
            if overlay.size != composite.size:
                overlay = overlay.resize(composite.size, Image.Resampling.LANCZOS)
            composite = Image.alpha_composite(composite, overlay)

        output_path = self.repository.project_dir(project.project_id) / "layers" / "composite_360.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        composite.convert("RGB").save(output_path)
        project.composite_360_path = self.repository._relative_to_project(project.project_id, output_path)
        project.thumbnail_path = project.composite_360_path
        self.repository.save_project(project)
        return output_path

    def refresh_frame_previews(self, project: ProjectMetadata) -> None:
        composite_path = self.render_layered_panorama(project)
        panorama = np.array(Image.open(composite_path).convert("RGB"))
        frame_dir = self.repository.project_dir(project.project_id) / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for frame in project.frames.values():
            rendered = utils.equirectangular_to_perspective(
                panorama,
                yaw=frame.source_view.yaw,
                pitch=frame.source_view.pitch,
                fov=frame.source_view.fov,
                width=frame.width,
                height=frame.height,
            )
            rendered_path = frame_dir / f"{frame.frame_id}_rendered.png"
            Image.fromarray(rendered.astype(np.uint8)).save(rendered_path)
            frame.rendered_frame_path = self.repository._relative_to_project(project.project_id, rendered_path)
        self.repository.save_project(project)

    def _snapshot_panorama_layers(self, project: ProjectMetadata) -> Dict[str, Dict[str, Any]]:
        return {
            layer_id: {
                **asdict(layer),
                "source_view": asdict(layer.source_view) if layer.source_view else None,
            }
            for layer_id, layer in project.panorama_layers.items()
        }

    def _restore_panorama_layers(self, project: ProjectMetadata, layer_snapshot: Dict[str, Dict[str, Any]]) -> None:
        for layer_id, layer in project.panorama_layers.items():
            snapshot = layer_snapshot.get(layer_id)
            if snapshot is None:
                if not layer.locked and layer.layer_type != "structure":
                    layer.visible = False
                continue
            layer.visible = bool(snapshot.get("visible", layer.visible))
            layer.z_order = int(snapshot.get("z_order", layer.z_order))
        self.repository.save_project(project)

    def _layer_entries_for_hit_test(
        self,
        project: ProjectMetadata,
        source_version_id: Optional[str],
    ) -> List[Tuple[str, Dict[str, Any]]]:
        if source_version_id and source_version_id in project.versions:
            version = project.versions[source_version_id]
            if version.layer_snapshot:
                return sorted(version.layer_snapshot.items(), key=lambda item: int(item[1].get("z_order", 0)), reverse=True)
        return sorted(
            ((layer_id, asdict(layer)) for layer_id, layer in project.panorama_layers.items()),
            key=lambda item: int(item[1].get("z_order", 0)),
            reverse=True,
        )

    def _project_mask_to_frame_mask(self, project: ProjectMetadata, frame: FrameRecord, mask_path: str, mirror_x: bool = False) -> np.ndarray:
        base_path = self.repository.resolve_project_asset(project.project_id, project.base_360_path)
        with Image.open(base_path) as base_image:
            pano_width, pano_height = base_image.size
        _ = (pano_width, pano_height)
        pano_mask = np.array(Image.open(self.repository.resolve_project_asset(project.project_id, mask_path)).convert("L"))
        frame_mask = utils.equirectangular_to_perspective(
            pano_mask,
            yaw=frame.source_view.yaw,
            pitch=frame.source_view.pitch,
            fov=frame.source_view.fov,
            width=frame.width,
            height=frame.height,
            interpolation=cv2.INTER_NEAREST,
            mirror_x=mirror_x,
        )
        return np.where(frame_mask > 127, 255, 0).astype(np.uint8)

    def _image_to_data_url(self, image: Image.Image) -> str:
        buffer = tempfile.SpooledTemporaryFile(max_size=1024 * 1024 * 4)
        try:
            image.save(buffer, format="PNG")
            buffer.seek(0)
            encoded = base64.b64encode(buffer.read()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
        finally:
            buffer.close()

    def _select_layer_at_point(
        self,
        project: ProjectMetadata,
        frame: FrameRecord,
        source_version_id: Optional[str],
        image_x: float,
        image_y: float,
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[np.ndarray]]:
        base_path = self.repository.resolve_project_asset(project.project_id, project.base_360_path)
        with Image.open(base_path) as base_image:
            pano_width, pano_height = base_image.size
        for mirror_x in (False, True):
            pano_x, pano_y = utils.frame_point_to_equirectangular(
                image_x,
                image_y,
                frame.width,
                frame.height,
                frame.source_view.yaw,
                frame.source_view.pitch,
                frame.source_view.fov,
                pano_width,
                pano_height,
                mirror_x=mirror_x,
            )
            for layer_id, layer_data in self._layer_entries_for_hit_test(project, source_version_id):
                if layer_data.get("locked") or not layer_data.get("visible", True):
                    continue
                if layer_data.get("layer_type") == "structure" and layer_data.get("source_type") == "base":
                    continue
                mask_path = layer_data.get("mask_path") or ""
                if not mask_path:
                    continue
                resolved = self.repository.resolve_project_asset(project.project_id, mask_path)
                if not resolved.is_file():
                    continue
                mask = np.array(Image.open(resolved).convert("L"))
                if pano_y >= mask.shape[0] or pano_x >= mask.shape[1]:
                    continue
                search_radius = 6
                y0 = max(0, pano_y - search_radius)
                y1 = min(mask.shape[0], pano_y + search_radius + 1)
                x0 = max(0, pano_x - search_radius)
                x1 = min(mask.shape[1], pano_x + search_radius + 1)
                if not np.any(mask[y0:y1, x0:x1] > 127):
                    continue
                return layer_id, layer_data, mask
        return None, None, None

    def select_layer(
        self,
        project_id: str,
        payload: Any,
    ) -> Dict[str, Optional[str]]:
        project = self.get_project(project_id)
        frame = project.frames.get(payload.frame_id)
        if frame is None:
            raise FileNotFoundError(f"Frame {payload.frame_id} was not found.")

        selected_layer_id: Optional[str] = None
        selected_layer_data: Optional[Dict[str, Any]] = None
        if payload.layer_id:
            for layer_id, layer_data in self._layer_entries_for_hit_test(project, payload.source_version_id):
                if layer_id == payload.layer_id:
                    selected_layer_id = layer_id
                    selected_layer_data = layer_data
                    break
        elif payload.image_x is not None and payload.image_y is not None:
            selected_layer_id, selected_layer_data, _ = self._select_layer_at_point(
                project=project,
                frame=frame,
                source_version_id=payload.source_version_id,
                image_x=payload.image_x,
                image_y=payload.image_y,
            )

        if not selected_layer_id or not selected_layer_data:
            return {"selected_layer_id": None, "frame_mask_data_url": None}

        mask_path = selected_layer_data.get("mask_path") or ""
        if not mask_path:
            return {"selected_layer_id": selected_layer_id, "frame_mask_data_url": None}
        frame_mask = self._project_mask_to_frame_mask(project, frame, mask_path)
        if int(frame_mask.sum()) == 0:
            frame_mask = self._project_mask_to_frame_mask(project, frame, mask_path, mirror_x=True)
        return {
            "selected_layer_id": selected_layer_id,
            "frame_mask_data_url": self._image_to_data_url(Image.fromarray(frame_mask, mode="L")),
        }

    def _resolve_edit_source_path(self, project: ProjectMetadata, frame: FrameRecord, source_version_id: Optional[str]) -> Path:
        return self._resolve_frame_source(project, frame, source_version_id)

    def create_version(
        self,
        frame_id: str,
        prompt: str,
        mask_data_url: str,
        parent_version_id: Optional[str] = None,
        source_version_id: Optional[str] = None,
        change_summary: Optional[str] = None,
        edit_mode: str = "replace",
        denoise_strength: Optional[float] = None,
    ) -> Tuple[ProjectMetadata, VersionRecord]:
        match = self.repository.find_frame(frame_id)
        if match is None:
            raise FileNotFoundError(f"Frame {frame_id} was not found.")
        project, frame = match
        project, _, resolved_prompt, version = self.apply_layer_edit(
            project_id=project.project_id,
            frame_id=frame.frame_id,
            prompt=prompt,
            mask_data_url=mask_data_url,
            edit_mode=edit_mode,
            object_source="ai",
            source_version_id=source_version_id or parent_version_id or frame.active_version_id,
            denoise_strength=denoise_strength,
        )
        if change_summary:
            version.change_summary = change_summary
            self.repository.save_project(project)
        updated_project = self.get_project(project.project_id)
        return updated_project, version

    def create_variants(
        self,
        frame_id: str,
        prompt: str,
        mask_data_url: str,
        source_version_id: Optional[str] = None,
        edit_mode: str = "replace",
        denoise_strength: Optional[float] = None,
        count: int = 3,
    ) -> Tuple[ProjectMetadata, List[VersionRecord]]:
        match = self.repository.find_frame(frame_id)
        if match is None:
            raise FileNotFoundError(f"Frame {frame_id} was not found.")

        project, frame = match
        original_active_version_id = frame.active_version_id
        baseline_snapshot = self._snapshot_panorama_layers(project)
        created_versions: List[VersionRecord] = []
        source_version = source_version_id or original_active_version_id

        for index in range(count):
            project, _, resolved_prompt, version = self.apply_layer_edit(
                project_id=project.project_id,
                frame_id=frame.frame_id,
                prompt=prompt,
                mask_data_url=mask_data_url,
                edit_mode=edit_mode,
                object_source="ai",
                source_version_id=source_version,
                denoise_strength=denoise_strength,
            )
            version.change_summary = f"Variant {index + 1}"
            self.repository.save_project(project)
            created_versions.append(version)

            project = self.get_project(project.project_id)
            self._restore_panorama_layers(project, baseline_snapshot)
            refreshed_frame = project.frames[frame.frame_id]
            refreshed_frame.active_version_id = original_active_version_id
            self.refresh_frame_previews(project)
            self.repository.save_project(project)
            project = self.get_project(project.project_id)

        updated_project = self.get_project(project.project_id)
        return updated_project, created_versions

    def apply_layer_edit(
        self,
        project_id: str,
        frame_id: str,
        prompt: str,
        mask_data_url: str,
        edit_mode: str,
        source_version_id: Optional[str] = None,
        object_source: str = "ai",
        asset_data_url: Optional[str] = None,
        asset_reference: Optional[str] = None,
        layer_name: Optional[str] = None,
        denoise_strength: Optional[float] = None,
    ) -> Tuple[ProjectMetadata, Path, str, VersionRecord]:
        project = self.get_project(project_id)
        frame = project.frames.get(frame_id)
        if frame is None:
            raise FileNotFoundError(f"Frame {frame_id} was not found.")
        normalized_mode = edit_mode if edit_mode in {"remove", "replace", "recolor"} else "replace"
        resolved_prompt = prompt.strip()
        if normalized_mode != "remove" and object_source == "ai" and not resolved_prompt:
            raise ValueError("Write edit instructions before applying this edit.")
        if normalized_mode == "remove" and not resolved_prompt:
            resolved_prompt = "Remove the masked object and rebuild the background naturally."
        source_frame_path = self._resolve_edit_source_path(project, frame, source_version_id or frame.active_version_id)

        temp_dir = Path(tempfile.mkdtemp(prefix="ai_designer_layer_"))
        frame_mask_path = temp_dir / "frame_mask.png"
        self._write_data_url(mask_data_url, frame_mask_path)
        self._validate_mask(frame_mask_path)
        pano_mask_path, bbox = self._frame_mask_to_panorama_mask(project, frame, frame_mask_path, temp_dir / "panorama_mask.png")
        changed_layer_ids: List[str] = []
        image_provider = image_module.preferred_image_provider()

        if normalized_mode in {"remove", "replace"}:
            changed_layer_ids.extend(self._hide_overlapping_object_layers(project, pano_mask_path))
        if normalized_mode == "remove":
            if not changed_layer_ids:
                layer_id, image_provider = self._add_inpaint_layer(project, pano_mask_path, resolved_prompt, denoise_strength)
                changed_layer_ids.append(layer_id)
            else:
                image_provider = "none"
        elif normalized_mode == "recolor":
            layer_id, image_provider = self._add_material_layer(project, pano_mask_path, resolved_prompt, denoise_strength)
            changed_layer_ids.append(layer_id)
        elif object_source == "local_asset" and asset_reference:
            asset_path = self.repository.resolve_project_asset(project.project_id, asset_reference)
            if not asset_path.is_file():
                raise FileNotFoundError(f"Asset {asset_reference} was not found.")
            changed_layer_ids.append(
                self._add_object_layer_from_asset_file(
                    project=project,
                    frame=frame,
                    pano_mask_path=pano_mask_path,
                    bbox=bbox,
                    asset_path=asset_path,
                    layer_name=layer_name or asset_reference or "Local asset",
                    source_type="local_asset",
                    prompt=None,
                    asset_reference=asset_reference,
                )
            )
            image_provider = "local_asset"
        elif object_source in {"local_asset", "upload"} or asset_data_url:
            changed_layer_ids.append(
                self._add_object_layer_from_asset_data(project, frame, pano_mask_path, bbox, asset_data_url, layer_name, asset_reference, object_source)
            )
            image_provider = "upload"
        else:
            changed_layer_id, image_provider = self._add_ai_object_layer(
                project=project,
                frame=frame,
                source_frame_path=source_frame_path,
                frame_mask_path=frame_mask_path,
                pano_mask_path=pano_mask_path,
                bbox=bbox,
                prompt=resolved_prompt,
                layer_name=layer_name,
            )
            changed_layer_ids.append(changed_layer_id)

        self.refresh_frame_previews(project)
        refreshed = self.get_project(project.project_id)
        rendered_path = self.repository.resolve_project_asset(refreshed.project_id, refreshed.frames[frame_id].rendered_frame_path or refreshed.frames[frame_id].base_frame_path)
        version = self.repository.add_version(
            refreshed,
            frame_id=frame_id,
            prompt=resolved_prompt,
            edit_mode=normalized_mode,
            denoise_strength=denoise_strength,
            mask_path=str(frame_mask_path),
            result_path=str(rendered_path),
            change_summary=resolved_prompt,
            parent_version_id=source_version_id or frame.active_version_id,
            image_provider=image_provider,
            changed_layer_ids=changed_layer_ids,
            layer_snapshot=self._snapshot_panorama_layers(refreshed),
        )
        refreshed = self.get_project(project.project_id)
        return refreshed, rendered_path, resolved_prompt, version

    def add_object_from_asset(
        self,
        project_id: str,
        frame_id: str,
        source_version_id: Optional[str],
        mask_data_url: str,
        asset_data_url: str,
        layer_name: Optional[str] = None,
        asset_reference: Optional[str] = None,
    ) -> ProjectMetadata:
        project, _, _, _ = self.apply_layer_edit(
            project_id=project_id,
            frame_id=frame_id,
            prompt=layer_name or "Local object asset",
            mask_data_url=mask_data_url,
            edit_mode="replace",
            source_version_id=source_version_id,
            object_source="upload",
            asset_data_url=asset_data_url,
            asset_reference=asset_reference,
            layer_name=layer_name,
            denoise_strength=None,
        )
        return project

    def delete_version(self, version_id: str) -> ProjectMetadata:
        match = self.repository.find_version(version_id)
        if match is None:
            raise FileNotFoundError(f"Version {version_id} was not found.")
        project, version = match
        deleted_version, replacement_version_id, was_active = self.repository.delete_version(project, version_id)
        _ = deleted_version
        if was_active:
            if replacement_version_id and replacement_version_id in project.versions:
                self._restore_panorama_layers(project, project.versions[replacement_version_id].layer_snapshot)
                project.frames[version.frame_id].active_version_id = replacement_version_id
            else:
                self._restore_panorama_layers(project, {})
                project.frames[version.frame_id].active_version_id = None
            self.refresh_frame_previews(project)
            self.repository.save_project(project)
        return self.get_project(project.project_id)

    def set_layer_visibility(self, project_id: str, layer_id: str, visible: bool) -> ProjectMetadata:
        project = self.get_project(project_id)
        if layer_id not in project.panorama_layers:
            raise FileNotFoundError(f"Layer {layer_id} was not found.")
        self.repository.set_layer_visibility(project, layer_id, visible)
        self.refresh_frame_previews(project)
        return self.get_project(project_id)

    def resume_version(self, version_id: str) -> Tuple[ProjectMetadata, FrameRecord]:
        match = self.repository.find_version(version_id)
        if match is None:
            raise FileNotFoundError(f"Version {version_id} was not found.")
        project, version = match
        self._restore_panorama_layers(project, version.layer_snapshot)
        self.refresh_frame_previews(project)
        frame = self.repository.set_active_version(project, version.version_id)
        updated_project = self.get_project(project.project_id)
        return updated_project, frame

    def send_chat_message(self, prompt: str, project_id: Optional[str] = None) -> Dict[str, Any]:
        project: Optional[ProjectMetadata] = None
        if project_id:
            project = self.get_project(project_id)
        session_key = project_id or "__general__"
        history = self.chat_sessions.setdefault(session_key, [])
        project_context = self._build_project_context(project) if project is not None else None
        with self.supervisor.claim("chat", "Generating assistant reply."):
            result = chat_module.get_chat_response(
                prompt=prompt,
                history=history,
                model_dir=config.CHAT_MODEL_DIR,
                demo=config.CHAT_DEMO_MODE,
                project_context=project_context,
                preferred_model=self._chat_model_ready,
            )
        model_name = result.get("model")
        if isinstance(model_name, str) and model_name:
            with self._chat_model_lock:
                self._chat_model_ready = model_name
                self._chat_model_error = None
        reply = str(result.get("reply", ""))
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": reply})
        return {"messages": history, "reply": reply, "model": result.get("model"), "project_id": project_id}

    def start_chat_warmup(self) -> None:
        if not config.USE_REMOTE_CHAT:
            return
        with self._chat_model_lock:
            if self._chat_model_loading or self._chat_model_ready:
                return
            self._chat_model_loading = True
            self._chat_model_error = None
        thread = threading.Thread(target=self._warm_chat_models, daemon=True)
        thread.start()

    def _warm_chat_models(self) -> None:
        try:
            warmed_model = chat_module.warmup_remote_chat_models(
                preferred_model=config.GEMINI_CHAT_MODELS[0]
                if config.GEMINI_CHAT_MODELS
                else config.OPENROUTER_CHAT_MODELS[0]
                if config.OPENROUTER_CHAT_MODELS
                else None
            )
            with self._chat_model_lock:
                self._chat_model_ready = warmed_model
                self._chat_model_error = None
        except Exception as exc:
            with self._chat_model_lock:
                self._chat_model_ready = None
                self._chat_model_error = str(exc)
        finally:
            with self._chat_model_lock:
                self._chat_model_loading = False

    def get_versions(self, frame_id: str) -> List[VersionRecord]:
        match = self.repository.find_frame(frame_id)
        if match is None:
            raise FileNotFoundError(f"Frame {frame_id} was not found.")
        project, frame = match
        return [project.versions[version_id] for version_id in frame.version_ids if version_id in project.versions]

    def _resolve_frame_source(
        self,
        project: ProjectMetadata,
        frame: FrameRecord,
        source_version_id: Optional[str],
    ) -> Path:
        if source_version_id:
            version = project.versions[source_version_id]
            return self.repository.resolve_project_asset(project.project_id, version.result_path)
        return self.repository.resolve_project_asset(project.project_id, frame.base_frame_path)

    def _frame_mask_to_panorama_mask(
        self,
        project: ProjectMetadata,
        frame: FrameRecord,
        frame_mask_path: Path,
        output_path: Path,
    ) -> Tuple[Path, List[int]]:
        base_path = self.repository.resolve_project_asset(project.project_id, project.base_360_path)
        with Image.open(base_path) as base_image:
            pano_width, pano_height = base_image.size
        frame_mask = np.array(Image.open(frame_mask_path).convert("L"))
        pano_mask = utils.perspective_mask_to_equirectangular(
            frame_mask,
            yaw=frame.source_view.yaw,
            pitch=frame.source_view.pitch,
            fov=frame.source_view.fov,
            panorama_width=pano_width,
            panorama_height=pano_height,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pano_mask, mode="L").save(output_path)
        bbox = self._mask_bbox_array(pano_mask)
        return output_path, bbox

    def _mask_bbox_array(self, mask: np.ndarray) -> List[int]:
        ys, xs = np.where(mask > 127)
        if len(xs) == 0 or len(ys) == 0:
            return [0, 0, 0, 0]
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    def _copy_project_file(self, project: ProjectMetadata, source_path: Path, relative_dir: str, filename: str) -> str:
        target = self.repository.project_dir(project.project_id) / relative_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.open(source_path).save(target)
        return self.repository._relative_to_project(project.project_id, target)

    def _hide_overlapping_object_layers(self, project: ProjectMetadata, pano_mask_path: Path) -> List[str]:
        target_mask = np.array(Image.open(pano_mask_path).convert("L")) > 127
        changed_layers: List[str] = []
        for layer in project.panorama_layers.values():
            if layer.layer_type != "object" or not layer.visible or not layer.mask_path:
                continue
            layer_mask_path = self.repository.resolve_project_asset(project.project_id, layer.mask_path)
            if not layer_mask_path.is_file():
                continue
            layer_mask = np.array(Image.open(layer_mask_path).convert("L").resize(target_mask.shape[::-1], Image.Resampling.NEAREST)) > 127
            overlap = np.logical_and(target_mask, layer_mask).sum()
            if overlap > max(24, int(layer_mask.sum() * 0.08)):
                layer.visible = False
                changed_layers.append(layer.layer_id)
        if changed_layers:
            self.repository.save_project(project)
        return changed_layers

    def _build_transparent_asset_from_frame_edit(
        self,
        source_frame_path: Path,
        edited_frame_path: Path,
        frame_mask_path: Path,
        output_path: Path,
    ) -> Path:
        original = Image.open(source_frame_path).convert("RGBA")
        edited = Image.open(edited_frame_path).convert("RGBA").resize(original.size, Image.Resampling.LANCZOS)
        mask = Image.open(frame_mask_path).convert("L").resize(original.size, Image.Resampling.NEAREST)
        crop_box = self._mask_bbox_array(np.array(mask))
        left, top, right, bottom = crop_box
        if right <= left or bottom <= top:
            raise ValueError("The mask is too small to place an object layer.")
        edited_crop = edited.crop((left, top, right, bottom))
        mask_crop = mask.crop((left, top, right, bottom))
        asset = Image.new("RGBA", edited_crop.size, (0, 0, 0, 0))
        asset.paste(edited_crop, (0, 0), mask_crop)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        asset.save(output_path)
        return output_path

    def _add_inpaint_layer(
        self,
        project: ProjectMetadata,
        pano_mask_path: Path,
        prompt: str,
        denoise_strength: Optional[float],
    ) -> Tuple[str, str]:
        self.render_layered_panorama(project)
        source_path = self.repository.resolve_project_asset(project.project_id, project.composite_360_path)
        work_dir = Path(tempfile.mkdtemp(prefix="ai_designer_panorama_inpaint_"))
        result_path = work_dir / "inpaint.png"
        with self.supervisor.claim("image", "Repairing panorama background."):
            image_module.inpaint_image(
                image_path=str(source_path),
                mask_path=str(pano_mask_path),
                prompt=prompt,
                output_path=str(result_path),
                model_dir=config.IMAGE_MODEL_DIR,
                demo=config.IMAGE_DEMO_MODE,
                edit_mode="remove",
                denoise_strength=denoise_strength,
            )
        token = uuid.uuid4().hex
        overlay_path = self._difference_overlay(source_path, result_path, pano_mask_path, work_dir / "inpaint_overlay.png")
        relative_overlay = self._copy_project_file(project, overlay_path, "layers/inpaint", f"{token}_overlay.png")
        relative_mask = self._copy_project_file(project, pano_mask_path, "layers/inpaint", f"{token}_mask.png")
        layer = self.repository.add_panorama_layer(
            project,
            layer_type="structure",
            name="Background repair",
            source_type="inpaint",
            asset_path=relative_overlay,
            mask_path=relative_mask,
            prompt=prompt,
            panorama_bbox=self._mask_bbox_array(np.array(Image.open(pano_mask_path).convert("L"))),
        )
        provider = image_module.read_image_provider(str(result_path))
        return layer.layer_id, provider if provider != "unknown" else image_module.preferred_image_provider()

    def _add_material_layer(
        self,
        project: ProjectMetadata,
        pano_mask_path: Path,
        prompt: str,
        denoise_strength: Optional[float],
    ) -> Tuple[str, str]:
        self.render_layered_panorama(project)
        source_path = self.repository.resolve_project_asset(project.project_id, project.composite_360_path)
        work_dir = Path(tempfile.mkdtemp(prefix="ai_designer_material_"))
        result_path = work_dir / "material.png"
        with self.supervisor.claim("image", "Applying material recolor."):
            image_module.inpaint_image(
                image_path=str(source_path),
                mask_path=str(pano_mask_path),
                prompt=prompt,
                output_path=str(result_path),
                model_dir=config.IMAGE_MODEL_DIR,
                demo=config.IMAGE_DEMO_MODE,
                edit_mode="recolor",
                denoise_strength=denoise_strength,
            )
        token = uuid.uuid4().hex
        overlay_path = self._difference_overlay(source_path, result_path, pano_mask_path, work_dir / "material_overlay.png")
        relative_overlay = self._copy_project_file(project, overlay_path, "layers/materials", f"{token}_overlay.png")
        relative_mask = self._copy_project_file(project, pano_mask_path, "layers/materials", f"{token}_mask.png")
        layer = self.repository.add_panorama_layer(
            project,
            layer_type="material",
            name=prompt[:80] or "Material change",
            source_type="material",
            asset_path=relative_overlay,
            mask_path=relative_mask,
            prompt=prompt,
            panorama_bbox=self._mask_bbox_array(np.array(Image.open(pano_mask_path).convert("L"))),
        )
        provider = image_module.read_image_provider(str(result_path))
        return layer.layer_id, provider if provider != "unknown" else image_module.preferred_image_provider()

    def _difference_overlay(self, before_path: Path, after_path: Path, mask_path: Path, output_path: Path) -> Path:
        before = Image.open(before_path).convert("RGBA")
        after = Image.open(after_path).convert("RGBA").resize(before.size, Image.Resampling.LANCZOS)
        mask = Image.open(mask_path).convert("L").resize(before.size, Image.Resampling.NEAREST)
        overlay = Image.new("RGBA", before.size, (0, 0, 0, 0))
        overlay.paste(after, (0, 0), mask)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(output_path)
        return output_path

    def _add_ai_object_layer(
        self,
        project: ProjectMetadata,
        frame: FrameRecord,
        source_frame_path: Path,
        frame_mask_path: Path,
        pano_mask_path: Path,
        bbox: List[int],
        prompt: str,
        layer_name: Optional[str],
    ) -> Tuple[str, str]:
        work_dir = Path(tempfile.mkdtemp(prefix="ai_designer_ai_object_"))
        edited_path = work_dir / "edited_frame.png"
        with self.supervisor.claim("image", "Generating object layer."):
            image_module.inpaint_image(
                image_path=str(source_frame_path),
                mask_path=str(frame_mask_path),
                prompt=prompt,
                output_path=str(edited_path),
                model_dir=config.IMAGE_MODEL_DIR,
                demo=config.IMAGE_DEMO_MODE,
                edit_mode="replace",
            )
        asset_path = work_dir / "asset.png"
        self._build_transparent_asset_from_frame_edit(source_frame_path, edited_path, frame_mask_path, asset_path)
        layer_id = self._add_object_layer_from_asset_file(
            project=project,
            frame=frame,
            pano_mask_path=pano_mask_path,
            bbox=bbox,
            asset_path=asset_path,
            layer_name=layer_name or prompt[:80] or "AI object",
            source_type="ai",
            prompt=prompt,
            asset_reference=None,
        )
        provider = image_module.read_image_provider(str(edited_path))
        return layer_id, provider if provider != "unknown" else image_module.preferred_image_provider()

    def _add_object_layer_from_asset_data(
        self,
        project: ProjectMetadata,
        frame: FrameRecord,
        pano_mask_path: Path,
        bbox: List[int],
        asset_data_url: Optional[str],
        layer_name: Optional[str],
        asset_reference: Optional[str],
        source_type: str,
    ) -> str:
        if not asset_data_url:
            raise ValueError("Choose or upload a local object asset before applying this edit.")
        work_dir = Path(tempfile.mkdtemp(prefix="ai_designer_upload_asset_"))
        asset_path = work_dir / "asset.png"
        self._write_data_url(asset_data_url, asset_path)
        Image.open(asset_path).convert("RGBA").save(asset_path)
        return self._add_object_layer_from_asset_file(
            project=project,
            frame=frame,
            pano_mask_path=pano_mask_path,
            bbox=bbox,
            asset_path=asset_path,
            layer_name=layer_name or asset_reference or "Local asset",
            source_type=source_type if source_type in {"local_asset", "upload"} else "upload",
            prompt=None,
            asset_reference=asset_reference,
        )

    def _add_object_layer_from_asset_file(
        self,
        project: ProjectMetadata,
        frame: FrameRecord,
        pano_mask_path: Path,
        bbox: List[int],
        asset_path: Path,
        layer_name: str,
        source_type: str,
        prompt: Optional[str],
        asset_reference: Optional[str],
    ) -> str:
        base_path = self.repository.resolve_project_asset(project.project_id, project.base_360_path)
        with Image.open(base_path) as base_image:
            pano_size = base_image.size
        overlay = self._object_overlay_from_asset(asset_path, pano_size, bbox)
        layer_dir = self.repository.project_dir(project.project_id) / "layers" / "objects"
        layer_dir.mkdir(parents=True, exist_ok=True)
        overlay_path = layer_dir / f"object_{uuid.uuid4().hex}.png"
        overlay.save(overlay_path)
        mask_copy = layer_dir / f"{overlay_path.stem}_mask.png"
        Image.open(pano_mask_path).convert("L").save(mask_copy)
        asset_copy = layer_dir / f"{overlay_path.stem}_asset.png"
        self._prepare_asset(asset_path).save(asset_copy)
        layer = self.repository.add_panorama_layer(
            project,
            layer_type="object",
            name=layer_name,
            source_type=source_type,
            asset_path=self.repository._relative_to_project(project.project_id, overlay_path),
            mask_path=self.repository._relative_to_project(project.project_id, mask_copy),
            prompt=prompt,
            asset_reference=asset_reference or self.repository._relative_to_project(project.project_id, asset_copy),
            frame_id=frame.frame_id,
            source_view=frame.source_view,
            panorama_bbox=bbox,
        )
        return layer.layer_id

    def _prepare_asset(self, asset_path: Path) -> Image.Image:
        with Image.open(asset_path) as asset:
            return image_module.prepare_asset_image(asset)

    def _object_overlay_from_asset(self, asset_path: Path, pano_size: Tuple[int, int], bbox: List[int]) -> Image.Image:
        left, top, right, bottom = bbox
        if right <= left or bottom <= top:
            raise ValueError("The mask is too small to place an object layer.")
        asset = self._prepare_asset(asset_path)
        box_width = right - left
        box_height = bottom - top
        scale = min(box_width / max(asset.width, 1), box_height / max(asset.height, 1))
        resized = asset.resize((max(1, int(asset.width * scale)), max(1, int(asset.height * scale))), Image.Resampling.LANCZOS)
        paste_x = left + (box_width - resized.width) // 2
        paste_y = top + (box_height - resized.height) // 2
        overlay = Image.new("RGBA", pano_size, (0, 0, 0, 0))
        overlay.alpha_composite(resized, (paste_x, paste_y))
        return overlay

    def _write_data_url(self, value: str, target: Path) -> None:
        if "," in value:
            _, encoded = value.split(",", 1)
        else:
            encoded = value
        target.write_bytes(base64.b64decode(encoded))

    def _resolve_uploaded_reference_source(
        self,
        upload_path: Optional[str],
        upload_data_url: Optional[str],
        target_dir: Path,
        stem: str,
    ) -> Optional[Path]:
        if upload_path and os.path.isfile(upload_path):
            return Path(upload_path)
        if not upload_data_url:
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{stem}.png"
        self._write_data_url(upload_data_url, target_path)
        return target_path

    def _is_blank_image(self, image_path: Path) -> bool:
        with Image.open(image_path) as image:
            rgba = image.convert("RGBA")
            if rgba.width < 32 or rgba.height < 32:
                return True
            pixels = np.array(rgba)
            visible_pixels = pixels[pixels[..., 3] > 0][..., :3]
            if visible_pixels.size == 0:
                return True
            return float(np.mean(visible_pixels)) <= 8.0 or float(np.std(visible_pixels)) <= 1.5

    def _validate_mask(self, mask_path: Path) -> None:
        mask = np.array(Image.open(mask_path).convert("L"))
        if not np.any(mask > 127):
            raise ValueError("Draw a mask over the area you want to edit before applying changes.")

    def _build_project_context(self, project: ProjectMetadata) -> str:
        recent_changes = [
            version.change_summary
            for version in sorted(project.versions.values(), key=lambda item: item.created_at, reverse=True)[:3]
            if version.change_summary
        ]
        context_lines = [
            f"Project title: {project.title}",
            f"Project type: {project.design_type}",
            f"Source type: {project.source_type}",
            f"Generation mode: {project.generation_mode}",
            f"Captured frames: {len(project.frames)}",
            f"Saved versions: {len(project.versions)}",
        ]
        if recent_changes:
            context_lines.append("Recent edit goals: " + "; ".join(recent_changes))
        return "\n".join(context_lines)
