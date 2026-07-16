from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image

import config


def _timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class SourceView:
    yaw: float
    pitch: float
    fov: float


@dataclass
class VersionRecord:
    version_id: str
    frame_id: str
    parent_version_id: Optional[str]
    prompt: str
    mask_path: str
    result_path: str
    created_at: str
    width: int
    height: int
    change_summary: str
    edit_mode: str = "replace"
    denoise_strength: Optional[float] = None
    image_provider: str = "unknown"
    changed_layer_ids: List[str] = field(default_factory=list)
    layer_snapshot: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class FrameRecord:
    frame_id: str
    captured_at: str
    source_view: SourceView
    base_frame_path: str
    width: int
    height: int
    active_version_id: Optional[str]
    version_ids: List[str]
    rendered_frame_path: Optional[str] = None


@dataclass
class PanoramaLayerRecord:
    layer_id: str
    layer_type: str
    name: str
    source_type: str
    asset_path: str
    mask_path: str
    created_at: str
    z_order: int
    visible: bool
    locked: bool
    prompt: Optional[str] = None
    asset_reference: Optional[str] = None
    frame_id: Optional[str] = None
    source_view: Optional[SourceView] = None
    panorama_bbox: Optional[List[int]] = None
    legacy: bool = False


@dataclass
class ProjectVariantRecord:
    variant_id: str
    image_path: str
    prompt: str
    image_provider: str
    created_at: str
    width: int
    height: int


@dataclass
class ProjectMetadata:
    schema_version: int
    project_id: str
    title: str
    design_type: str
    source_type: str
    generation_mode: str
    cost_pkr: float
    creation_date: str
    last_modified: str
    status: str
    thumbnail_path: str
    base_360_path: str
    active_variant_id: Optional[str]
    variant_ids: List[str]
    variants: Dict[str, ProjectVariantRecord]
    frames: Dict[str, FrameRecord]
    versions: Dict[str, VersionRecord]
    panorama_layers: Dict[str, PanoramaLayerRecord]
    composite_360_path: str

    def to_json(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "title": self.title,
            "design_type": self.design_type,
            "source_type": self.source_type,
            "generation_mode": self.generation_mode,
            "cost_pkr": self.cost_pkr,
            "creation_date": self.creation_date,
            "last_modified": self.last_modified,
            "status": self.status,
            "thumbnail_path": self.thumbnail_path,
            "base_360_path": self.base_360_path,
            "active_variant_id": self.active_variant_id,
            "variant_ids": self.variant_ids,
            "composite_360_path": self.composite_360_path,
            "variants": {variant_id: asdict(variant) for variant_id, variant in self.variants.items()},
            "frames": {
                frame_id: {
                    **asdict(frame),
                    "source_view": asdict(frame.source_view),
                }
                for frame_id, frame in self.frames.items()
            },
            "versions": {version_id: asdict(version) for version_id, version in self.versions.items()},
            "panorama_layers": {
                layer_id: {
                    **asdict(layer),
                    "source_view": asdict(layer.source_view) if layer.source_view else None,
                }
                for layer_id, layer in self.panorama_layers.items()
            },
        }

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "ProjectMetadata":
        frames = {
            frame_id: FrameRecord(
                frame_id=frame_data["frame_id"],
                captured_at=frame_data["captured_at"],
                source_view=SourceView(**frame_data["source_view"]),
                base_frame_path=frame_data["base_frame_path"],
                width=frame_data["width"],
                height=frame_data["height"],
                active_version_id=frame_data.get("active_version_id"),
                version_ids=list(frame_data.get("version_ids", [])),
                rendered_frame_path=frame_data.get("rendered_frame_path") or frame_data.get("base_frame_path"),
            )
            for frame_id, frame_data in data.get("frames", {}).items()
        }
        versions = {
            version_id: VersionRecord(**version_data)
            for version_id, version_data in data.get("versions", {}).items()
        }
        panorama_layers = {
            layer_id: PanoramaLayerRecord(
                **{
                    **layer_data,
                    "source_view": SourceView(**layer_data["source_view"]) if layer_data.get("source_view") else None,
                }
            )
            for layer_id, layer_data in data.get("panorama_layers", {}).items()
        }
        variants = {
            variant_id: ProjectVariantRecord(**variant_data)
            for variant_id, variant_data in data.get("variants", {}).items()
        }
        variant_ids = list(data.get("variant_ids", list(variants.keys())))
        return cls(
            schema_version=int(data.get("schema_version", 4)),
            project_id=data["project_id"],
            title=data["title"],
            design_type=data["design_type"],
            source_type=data["source_type"],
            generation_mode=data.get("generation_mode", "regenerate"),
            cost_pkr=float(data.get("cost_pkr", 0.0) or 0.0),
            creation_date=data["creation_date"],
            last_modified=data["last_modified"],
            status=data.get("status", "ready"),
            thumbnail_path=data.get("thumbnail_path", data.get("base_360_path", "")),
            base_360_path=data["base_360_path"],
            active_variant_id=data.get("active_variant_id"),
            variant_ids=variant_ids,
            variants=variants,
            frames=frames,
            versions=versions,
            panorama_layers=panorama_layers,
            composite_360_path=data.get("composite_360_path") or data.get("base_360_path", ""),
        )


class ProjectRepository:
    def __init__(self) -> None:
        self.root_dir = Path(config.PROJECT_DATA_DIR)
        self.designs_dir = self.root_dir / "designs"

    def ensure_storage(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.designs_dir.mkdir(parents=True, exist_ok=True)

    def list_projects(self, search: Optional[str] = None) -> List[ProjectMetadata]:
        self.ensure_storage()
        self.migrate_legacy_projects()
        projects: List[ProjectMetadata] = []
        for project_dir in self.designs_dir.iterdir():
            if not project_dir.is_dir():
                continue
            metadata = self._load_from_dir(project_dir)
            if metadata is None:
                continue
            if search and search.lower() not in metadata.title.lower():
                continue
            projects.append(metadata)
        projects.sort(key=lambda project: project.last_modified, reverse=True)
        return projects

    def get_project(self, project_id: str) -> Optional[ProjectMetadata]:
        self.ensure_storage()
        self.migrate_legacy_projects()
        return self._load_from_dir(self.project_dir(project_id))

    def create_project(
        self,
        title: str,
        design_type: str,
        source_type: str,
        cost_pkr: float = 0.0,
        generation_mode: str = "regenerate",
    ) -> ProjectMetadata:
        self.ensure_storage()
        project_id = uuid.uuid4().hex
        project_dir = self.project_dir(project_id)
        (project_dir / "frames").mkdir(parents=True, exist_ok=True)
        (project_dir / "edits").mkdir(parents=True, exist_ok=True)
        (project_dir / "layers").mkdir(parents=True, exist_ok=True)
        (project_dir / "asset_library").mkdir(parents=True, exist_ok=True)
        now = _timestamp()
        metadata = ProjectMetadata(
            schema_version=4,
            project_id=project_id,
            title=title,
            design_type=design_type,
            source_type=source_type,
            generation_mode=generation_mode,
            cost_pkr=float(cost_pkr or 0.0),
            creation_date=now,
            last_modified=now,
            status="creating",
            thumbnail_path="",
            base_360_path="",
            active_variant_id=None,
            variant_ids=[],
            variants={},
            frames={},
            versions={},
            panorama_layers={},
            composite_360_path="",
        )
        self.save_project(metadata)
        return metadata

    def save_project(self, metadata: ProjectMetadata) -> None:
        metadata.last_modified = _timestamp()
        path = self.metadata_path(metadata.project_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(metadata.to_json(), handle, indent=2)

    def attach_base_image(self, metadata: ProjectMetadata, source_path: str) -> ProjectMetadata:
        extension = Path(source_path).suffix or ".png"
        target_name = f"base_360{extension}"
        target_path = self.project_dir(metadata.project_id) / target_name
        shutil.copy2(source_path, target_path)
        metadata.base_360_path = target_name
        metadata.composite_360_path = target_name
        metadata.thumbnail_path = target_name
        metadata.status = "ready"
        self.ensure_base_layers(metadata)
        self.save_project(metadata)
        return metadata

    def ensure_base_layers(self, metadata: ProjectMetadata) -> None:
        if not metadata.base_360_path:
            return
        if not metadata.composite_360_path:
            metadata.composite_360_path = metadata.base_360_path
        if metadata.panorama_layers:
            return
        layer = PanoramaLayerRecord(
            layer_id="structure_base",
            layer_type="structure",
            name="Base structure",
            source_type="base",
            asset_path=metadata.base_360_path,
            mask_path="",
            created_at=metadata.creation_date,
            z_order=0,
            visible=True,
            locked=True,
            prompt=None,
            asset_reference=None,
            frame_id=None,
            source_view=None,
            panorama_bbox=None,
            legacy=False,
        )
        metadata.panorama_layers[layer.layer_id] = layer

    def add_panorama_layer(
        self,
        metadata: ProjectMetadata,
        layer_type: str,
        name: str,
        source_type: str,
        asset_path: str,
        mask_path: str,
        prompt: Optional[str] = None,
        asset_reference: Optional[str] = None,
        frame_id: Optional[str] = None,
        source_view: Optional[SourceView] = None,
        panorama_bbox: Optional[List[int]] = None,
        visible: bool = True,
        locked: bool = False,
        legacy: bool = False,
    ) -> PanoramaLayerRecord:
        self.ensure_base_layers(metadata)
        layer_id = uuid.uuid4().hex
        z_order = max([layer.z_order for layer in metadata.panorama_layers.values()] or [0]) + 10
        layer = PanoramaLayerRecord(
            layer_id=layer_id,
            layer_type=layer_type,
            name=name,
            source_type=source_type,
            asset_path=asset_path,
            mask_path=mask_path,
            created_at=_timestamp(),
            z_order=z_order,
            visible=visible,
            locked=locked,
            prompt=prompt,
            asset_reference=asset_reference,
            frame_id=frame_id,
            source_view=source_view,
            panorama_bbox=panorama_bbox,
            legacy=legacy,
        )
        metadata.panorama_layers[layer_id] = layer
        self.save_project(metadata)
        return layer

    def add_project_variant(
        self,
        metadata: ProjectMetadata,
        image_path: str,
        prompt: str,
        image_provider: str,
        variant_id: Optional[str] = None,
    ) -> ProjectVariantRecord:
        variant_id = variant_id or uuid.uuid4().hex
        variants_dir = self.project_dir(metadata.project_id) / "variants"
        variants_dir.mkdir(parents=True, exist_ok=True)
        extension = Path(image_path).suffix or ".png"
        target_path = variants_dir / f"{variant_id}{extension}"
        shutil.copy2(image_path, target_path)
        width, height = self._image_size(target_path)
        variant = ProjectVariantRecord(
            variant_id=variant_id,
            image_path=self._relative_to_project(metadata.project_id, target_path),
            prompt=prompt,
            image_provider=image_provider,
            created_at=_timestamp(),
            width=width,
            height=height,
        )
        metadata.variants[variant_id] = variant
        if variant_id not in metadata.variant_ids:
            metadata.variant_ids.append(variant_id)
        self.save_project(metadata)
        return variant

    def set_active_project_variant(self, metadata: ProjectMetadata, variant_id: str) -> ProjectVariantRecord:
        variant = metadata.variants[variant_id]
        metadata.active_variant_id = variant_id
        metadata.composite_360_path = variant.image_path
        metadata.thumbnail_path = variant.image_path
        self.save_project(metadata)
        return variant

    def set_layer_visibility(self, metadata: ProjectMetadata, layer_id: str, visible: bool) -> PanoramaLayerRecord:
        layer = metadata.panorama_layers[layer_id]
        if layer.locked:
            raise ValueError("Locked base layers cannot be hidden.")
        layer.visible = visible
        self.save_project(metadata)
        return layer

    def add_frame(
        self,
        metadata: ProjectMetadata,
        image_path: str,
        yaw: float,
        pitch: float,
        fov: float,
    ) -> FrameRecord:
        frame_id = uuid.uuid4().hex
        extension = Path(image_path).suffix or ".png"
        relative_path = Path("frames") / f"{frame_id}{extension}"
        target_path = self.project_dir(metadata.project_id) / relative_path
        shutil.copy2(image_path, target_path)
        width, height = self._image_size(target_path)
        frame = FrameRecord(
            frame_id=frame_id,
            captured_at=_timestamp(),
            source_view=SourceView(yaw=yaw, pitch=pitch, fov=fov),
            base_frame_path=relative_path.as_posix(),
            width=width,
            height=height,
            active_version_id=None,
            version_ids=[],
            rendered_frame_path=relative_path.as_posix(),
        )
        metadata.frames[frame_id] = frame
        if not metadata.thumbnail_path:
            metadata.thumbnail_path = frame.base_frame_path
        self.save_project(metadata)
        return frame

    def add_version(
        self,
        metadata: ProjectMetadata,
        frame_id: str,
        prompt: str,
        edit_mode: str,
        denoise_strength: Optional[float],
        mask_path: str,
        result_path: str,
        change_summary: str,
        parent_version_id: Optional[str],
        image_provider: str = "unknown",
        changed_layer_ids: Optional[List[str]] = None,
        layer_snapshot: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> VersionRecord:
        version_id = uuid.uuid4().hex
        version_dir = self.project_dir(metadata.project_id) / "edits" / version_id
        version_dir.mkdir(parents=True, exist_ok=True)
        mask_target = version_dir / f"mask{Path(mask_path).suffix or '.png'}"
        result_target = version_dir / f"result{Path(result_path).suffix or '.png'}"
        shutil.copy2(mask_path, mask_target)
        shutil.copy2(result_path, result_target)
        width, height = self._image_size(result_target)
        version = VersionRecord(
            version_id=version_id,
            frame_id=frame_id,
            parent_version_id=parent_version_id,
            prompt=prompt,
            edit_mode=edit_mode,
            denoise_strength=denoise_strength,
            mask_path=self._relative_to_project(metadata.project_id, mask_target),
            result_path=self._relative_to_project(metadata.project_id, result_target),
            created_at=_timestamp(),
            width=width,
            height=height,
            change_summary=change_summary,
            image_provider=image_provider,
            changed_layer_ids=list(changed_layer_ids or []),
            layer_snapshot=dict(layer_snapshot or {}),
        )
        metadata.versions[version_id] = version
        frame = metadata.frames[frame_id]
        frame.version_ids.append(version_id)
        frame.active_version_id = version_id
        metadata.thumbnail_path = version.result_path
        self.save_project(metadata)
        return version

    def delete_version(self, metadata: ProjectMetadata, version_id: str) -> Tuple[VersionRecord, Optional[str], bool]:
        version = metadata.versions.get(version_id)
        if version is None:
            raise KeyError(version_id)

        frame = metadata.frames[version.frame_id]
        was_active = frame.active_version_id == version_id
        replacement_version_id: Optional[str] = None

        if version_id in frame.version_ids:
            frame.version_ids.remove(version_id)
        if was_active:
            replacement_version_id = frame.version_ids[-1] if frame.version_ids else None
            frame.active_version_id = replacement_version_id

        version_dir = self.project_dir(metadata.project_id) / "edits" / version_id
        if version_dir.is_dir():
            shutil.rmtree(version_dir)

        metadata.versions.pop(version_id, None)
        if frame.active_version_id and frame.active_version_id in metadata.versions:
            metadata.thumbnail_path = metadata.versions[frame.active_version_id].result_path
            frame.rendered_frame_path = metadata.versions[frame.active_version_id].result_path
        else:
            metadata.thumbnail_path = frame.base_frame_path
            frame.rendered_frame_path = frame.base_frame_path

        self.save_project(metadata)
        return version, replacement_version_id, was_active

    def set_active_version(self, metadata: ProjectMetadata, version_id: str) -> FrameRecord:
        version = metadata.versions[version_id]
        frame = metadata.frames[version.frame_id]
        frame.active_version_id = version_id
        metadata.thumbnail_path = version.result_path
        self.save_project(metadata)
        return frame

    def find_frame(self, frame_id: str) -> Optional[Tuple[ProjectMetadata, FrameRecord]]:
        for metadata in self.list_projects():
            frame = metadata.frames.get(frame_id)
            if frame:
                return metadata, frame
        return None

    def find_version(self, version_id: str) -> Optional[Tuple[ProjectMetadata, VersionRecord]]:
        for metadata in self.list_projects():
            version = metadata.versions.get(version_id)
            if version:
                return metadata, version
        return None

    def resolve_project_asset(self, project_id: str, relative_path: str) -> Path:
        return self.project_dir(project_id) / Path(relative_path)

    def project_dir(self, project_id: str) -> Path:
        return self.designs_dir / project_id

    def metadata_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "metadata.json"

    def _load_from_dir(self, project_dir: Path) -> Optional[ProjectMetadata]:
        metadata_path = project_dir / "metadata.json"
        if not metadata_path.is_file():
            return None
        with metadata_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if int(data.get("schema_version", 1)) < 2:
            return self._migrate_project_dir(project_dir, data)
        metadata = ProjectMetadata.from_json(data)
        if metadata.schema_version < 4:
            metadata.schema_version = 4
            metadata.composite_360_path = metadata.composite_360_path or metadata.base_360_path
            self.ensure_base_layers(metadata)
            for version in metadata.versions.values():
                version.change_summary = version.change_summary or version.prompt
            self.save_project(metadata)
        else:
            self.ensure_base_layers(metadata)
        return metadata

    def migrate_legacy_projects(self) -> None:
        self.ensure_storage()
        for entry in self.root_dir.iterdir():
            if not entry.is_dir() or entry.name == "designs":
                continue
            metadata_path = entry / "metadata.json"
            if not metadata_path.is_file():
                continue
            target_dir = self.designs_dir / entry.name
            target_dir = self._available_target_dir(target_dir)
            shutil.move(str(entry), str(target_dir))
            self._load_from_dir(target_dir)

    def _available_target_dir(self, desired_dir: Path) -> Path:
        if not desired_dir.exists():
            return desired_dir
        suffix = 1
        while True:
            candidate = desired_dir.parent / f"{desired_dir.name}-{suffix}"
            if not candidate.exists():
                return candidate
            suffix += 1

    def _migrate_project_dir(self, project_dir: Path, data: Dict[str, Any]) -> ProjectMetadata:
        project_id = data["project_id"]
        frames: Dict[str, FrameRecord] = {}
        versions: Dict[str, VersionRecord] = {}
        raw_frames = data.get("frames", {})
        raw_edits = data.get("edits", {})
        for frame_id, frame_data in raw_frames.items():
            frame_file = project_dir / frame_data["image_path"]
            width, height = self._image_size(frame_file)
            version_ids: List[str] = []
            previous_version_id: Optional[str] = None
            for legacy_edit_id in frame_data.get("edits", []):
                edit_data = raw_edits.get(legacy_edit_id)
                if not edit_data:
                    continue
                migrated_mask, migrated_result = self._migrate_legacy_edit_assets(project_dir, legacy_edit_id, edit_data)
                version_width, version_height = self._image_size(project_dir / migrated_result)
                version = VersionRecord(
                    version_id=legacy_edit_id,
                    frame_id=frame_id,
                    parent_version_id=previous_version_id,
                    prompt=edit_data["prompt"],
                    mask_path=migrated_mask,
                    result_path=migrated_result,
                    created_at=edit_data.get("timestamp", data.get("last_modified", _timestamp())),
                    width=version_width,
                    height=version_height,
                    change_summary=edit_data["prompt"],
                )
                versions[legacy_edit_id] = version
                version_ids.append(legacy_edit_id)
                previous_version_id = legacy_edit_id

            frame = FrameRecord(
                frame_id=frame_id,
                captured_at=data.get("last_modified", _timestamp()),
                source_view=SourceView(
                    yaw=float(frame_data.get("yaw", 0.0)),
                    pitch=float(frame_data.get("pitch", 0.0)),
                    fov=float(frame_data.get("fov", 90.0)),
                ),
                base_frame_path=Path(frame_data["image_path"]).as_posix(),
                width=width,
                height=height,
                active_version_id=version_ids[-1] if version_ids else None,
                version_ids=version_ids,
                rendered_frame_path=Path(frame_data["image_path"]).as_posix(),
            )
            frames[frame_id] = frame

        base_360_path = self._find_base_360_path(project_dir)
        thumbnail_path = base_360_path
        for frame in frames.values():
            if frame.active_version_id:
                thumbnail_path = versions[frame.active_version_id].result_path
                break
            thumbnail_path = frame.base_frame_path
            break

        metadata = ProjectMetadata(
            schema_version=4,
            project_id=project_id,
            title=data["title"],
            design_type=data["design_type"],
            source_type=data["source_type"],
            generation_mode=data.get("generation_mode", "regenerate"),
            cost_pkr=float(data.get("cost_pkr", 0.0) or 0.0),
            creation_date=data["creation_date"],
            last_modified=data["last_modified"],
            status="ready",
            thumbnail_path=thumbnail_path,
            base_360_path=base_360_path,
            active_variant_id=None,
            variant_ids=[],
            variants={},
            frames=frames,
            versions=versions,
            panorama_layers={},
            composite_360_path=base_360_path,
        )
        self.ensure_base_layers(metadata)
        self.save_project(metadata)
        return metadata

    def _migrate_legacy_edit_assets(
        self,
        project_dir: Path,
        version_id: str,
        edit_data: Dict[str, Any],
    ) -> Tuple[str, str]:
        target_dir = project_dir / "edits" / version_id
        target_dir.mkdir(parents=True, exist_ok=True)
        mask_source = project_dir / edit_data["mask_path"]
        result_source = project_dir / edit_data["result_path"]
        mask_target = target_dir / f"mask{mask_source.suffix or '.png'}"
        result_target = target_dir / f"result{result_source.suffix or '.png'}"
        if mask_source.is_file() and mask_source.resolve() != mask_target.resolve():
            shutil.copy2(mask_source, mask_target)
        if result_source.is_file() and result_source.resolve() != result_target.resolve():
            shutil.copy2(result_source, result_target)
        return (
            self._relative_to_project_path(project_dir, mask_target),
            self._relative_to_project_path(project_dir, result_target),
        )

    def _find_base_360_path(self, project_dir: Path) -> str:
        for candidate in project_dir.iterdir():
            if candidate.is_file() and candidate.stem == "base_360":
                return candidate.name
        return ""

    def _image_size(self, image_path: Path) -> Tuple[int, int]:
        if not image_path.is_file():
            return 0, 0
        with Image.open(image_path) as image:
            return image.width, image.height

    def _relative_to_project(self, project_id: str, path: Path) -> str:
        return self._relative_to_project_path(self.project_dir(project_id), path)

    def _relative_to_project_path(self, project_dir: Path, path: Path) -> str:
        return path.relative_to(project_dir).as_posix()
