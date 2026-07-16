from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class SourceViewPayload(BaseModel):
    yaw: float
    pitch: float
    fov: float


class FramePayload(BaseModel):
    frame_id: str
    captured_at: str
    source_view: SourceViewPayload
    base_frame_path: str
    rendered_frame_path: Optional[str] = None
    width: int
    height: int
    active_version_id: Optional[str]
    version_ids: List[str]
    base_frame_url: str
    active_image_url: str


class VersionPayload(BaseModel):
    version_id: str
    frame_id: str
    parent_version_id: Optional[str]
    prompt: str
    edit_mode: Literal["remove", "replace", "recolor"]
    denoise_strength: Optional[float]
    mask_path: str
    result_path: str
    created_at: str
    width: int
    height: int
    change_summary: str
    result_url: str
    mask_url: str
    image_provider: str = "unknown"
    changed_layer_ids: List[str] = Field(default_factory=list)


class PanoramaLayerPayload(BaseModel):
    layer_id: str
    layer_type: Literal["environment", "structure", "object", "material"]
    name: str
    source_type: Literal["base", "ai", "local_asset", "upload", "inpaint", "material", "legacy"]
    asset_path: str
    asset_url: str
    mask_path: str
    mask_url: Optional[str]
    created_at: str
    z_order: int
    visible: bool
    locked: bool
    prompt: Optional[str] = None
    asset_reference: Optional[str] = None
    frame_id: Optional[str] = None
    source_view: Optional[SourceViewPayload] = None
    panorama_bbox: Optional[List[int]] = None
    legacy: bool = False


class ProjectVariantPayload(BaseModel):
    variant_id: str
    image_path: str
    image_url: str
    prompt: str
    image_provider: str
    created_at: str
    width: int
    height: int


class ProjectPayload(BaseModel):
    schema_version: int
    project_id: str
    title: str
    design_type: Literal["interior", "exterior"]
    source_type: Literal["ai", "user"]
    generation_mode: Literal["regenerate", "redesign"] = "regenerate"
    cost_pkr: float = 0.0
    creation_date: str
    last_modified: str
    status: str
    thumbnail_path: str
    thumbnail_url: str
    base_360_path: str
    base_360_url: str
    active_variant_id: Optional[str] = None
    variant_ids: List[str] = Field(default_factory=list)
    composite_360_path: str
    composite_360_url: str
    variants: Dict[str, ProjectVariantPayload] = Field(default_factory=dict)
    frames: Dict[str, FramePayload]
    versions: Dict[str, VersionPayload]
    panorama_layers: Dict[str, PanoramaLayerPayload]


class AssetLibraryItemPayload(BaseModel):
    asset_id: str
    name: str
    asset_path: str
    asset_url: str
    created_at: str
    source_type: Literal["local_asset", "upload"]


class AssetLibraryUploadRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    asset_data_url: str


class ProjectSummaryPayload(BaseModel):
    project_id: str
    title: str
    design_type: Literal["interior", "exterior"]
    source_type: Literal["ai", "user"]
    generation_mode: Literal["regenerate", "redesign"] = "regenerate"
    cost_pkr: float = 0.0
    creation_date: str
    last_modified: str
    status: str
    thumbnail_url: str
    variant_count: int = 0
    frame_count: int
    version_count: int


class CreateProjectRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    design_type: Literal["interior", "exterior"]
    source_type: Literal["ai", "user"]
    generation_mode: Literal["regenerate", "redesign"] = "regenerate"
    prompt: Optional[str] = None
    upload_path: Optional[str] = None
    cost_pkr: float = Field(default=0.0, ge=0.0)


class ProjectVariantItemPayload(BaseModel):
    variant_id: str
    image_url: Optional[str] = None
    prompt: str
    image_provider: Optional[str] = None
    status: Literal["ready", "failed"] = "ready"
    error: Optional[str] = None


class ProjectVariantBatchPayload(BaseModel):
    batch_id: str
    title: str
    design_type: Literal["interior", "exterior"]
    source_type: Literal["ai", "user"]
    generation_mode: Literal["regenerate", "redesign"] = "regenerate"
    cost_pkr: float
    variant_count: int
    use_local_assets: bool = False
    completed_count: int = 0
    successful_count: int = 0
    failed_count: int = 0
    status: Literal["queued", "generating", "completed", "failed"] = "queued"
    error: Optional[str] = None
    analysis: Optional[str] = None
    local_asset_pack: Optional[str] = None
    variants: List[ProjectVariantItemPayload]


class CreateProjectVariantRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    design_type: Literal["interior", "exterior"]
    source_type: Literal["ai", "user"]
    generation_mode: Literal["regenerate", "redesign"] = "regenerate"
    prompt: Optional[str] = Field(default=None, max_length=1000)
    upload_path: Optional[str] = None
    upload_data_url: Optional[str] = None
    cost_pkr: float = Field(ge=0.0)
    count: int = Field(default=4, ge=1, le=6)
    use_local_assets: bool = False


class AcceptProjectVariantRequest(BaseModel):
    variant_id: str


class CaptureFrameRequest(BaseModel):
    yaw: float
    pitch: float
    fov: float
    width: int = 1280
    height: int = 720
    capture_data_url: Optional[str] = None


class CreateVersionRequest(BaseModel):
    prompt: str = Field(default="", max_length=1000)
    mask_data_url: str
    parent_version_id: Optional[str] = None
    source_version_id: Optional[str] = None
    change_summary: Optional[str] = None
    edit_mode: Literal["remove", "replace", "recolor"] = "replace"
    denoise_strength: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class CreateVariantsRequest(BaseModel):
    prompt: str = Field(default="", max_length=1000)
    mask_data_url: str
    source_version_id: Optional[str] = None
    edit_mode: Literal["remove", "replace", "recolor"] = "replace"
    denoise_strength: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    count: int = Field(default=3, ge=1, le=6)


class LayerEditRequest(BaseModel):
    frame_id: str
    source_version_id: Optional[str] = None
    prompt: str = Field(default="", max_length=1000)
    mask_data_url: str
    edit_mode: Literal["remove", "replace", "recolor"] = "replace"
    object_source: Literal["ai", "local_asset", "upload"] = "ai"
    asset_data_url: Optional[str] = None
    asset_reference: Optional[str] = None
    layer_name: Optional[str] = None
    denoise_strength: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class ObjectFromAssetRequest(BaseModel):
    frame_id: str
    source_version_id: Optional[str] = None
    mask_data_url: str
    asset_data_url: str
    layer_name: Optional[str] = None
    asset_reference: Optional[str] = None


class LayerSelectRequest(BaseModel):
    frame_id: str
    source_version_id: Optional[str] = None
    layer_id: Optional[str] = None
    image_x: Optional[float] = None
    image_y: Optional[float] = None


class LayerSelectResponse(BaseModel):
    selected_layer_id: Optional[str] = None
    frame_mask_data_url: Optional[str] = None


class LayerVisibilityRequest(BaseModel):
    visible: bool


class ChatMessageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    project_id: Optional[str] = None
