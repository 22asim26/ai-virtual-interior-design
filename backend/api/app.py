from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import atexit
import os
import socket
import subprocess
import sys
from typing import Dict, List, Optional

project_root = Path(__file__).resolve().parents[2]

if __package__ in {None, ""}:   
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from backend.api.schemas import (
    AssetLibraryItemPayload,
    AssetLibraryUploadRequest,
    AcceptProjectVariantRequest,
    CaptureFrameRequest,
    ChatMessageRequest,
    CreateProjectRequest,
    CreateProjectVariantRequest,
    CreateVersionRequest,
    CreateVariantsRequest,
    FramePayload,
    LayerEditRequest,
    LayerSelectRequest,
    LayerSelectResponse,
    LayerVisibilityRequest,
    ObjectFromAssetRequest,
    PanoramaLayerPayload,
    ProjectPayload,
    ProjectSummaryPayload,
    ProjectVariantBatchPayload,
    ProjectVariantItemPayload,
    ProjectVariantPayload,
    VersionPayload,
)
from backend.services import backend_runtime
from backend.services.sharing_runtime import sharing_runtime
from backend.services.storage import (
    FrameRecord,
    PanoramaLayerRecord,
    ProjectMetadata,
    ProjectRepository,
    ProjectVariantRecord,
    VersionRecord,
)
from backend.services.supervisor import ModuleSupervisor
from backend.services.workflow import WorkflowService

repository = ProjectRepository()
supervisor = ModuleSupervisor()
service = WorkflowService(repository=repository, supervisor=supervisor)
preview_process: Optional[subprocess.Popen[bytes]] = None

app = FastAPI(title="AI Designer Backend", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_cross_origin_headers(request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    return response


def project_to_payload(project: ProjectMetadata) -> ProjectPayload:
    frames: Dict[str, FramePayload] = {}
    versions: Dict[str, VersionPayload] = {}
    layers: Dict[str, PanoramaLayerPayload] = {}
    for frame_id, frame in project.frames.items():
        frames[frame_id] = frame_to_payload(project, frame)
    for version_id, version in project.versions.items():
        versions[version_id] = version_to_payload(project, version)
    for layer_id, layer in project.panorama_layers.items():
        layers[layer_id] = layer_to_payload(project, layer)
    variants: Dict[str, ProjectVariantPayload] = {}
    for variant_id, variant in project.variants.items():
        variants[variant_id] = variant_to_payload(project, variant)
    return ProjectPayload(
        schema_version=project.schema_version,
        project_id=project.project_id,
        title=project.title,
        design_type=project.design_type,
        source_type=project.source_type,
        generation_mode=project.generation_mode,
        cost_pkr=project.cost_pkr,
        creation_date=project.creation_date,
        last_modified=project.last_modified,
        status=project.status,
        thumbnail_path=project.thumbnail_path,
        thumbnail_url=asset_url(project.project_id, project.thumbnail_path),
        base_360_path=project.base_360_path,
        base_360_url=asset_url(project.project_id, project.base_360_path),
        active_variant_id=project.active_variant_id,
        variant_ids=project.variant_ids,
        composite_360_path=project.composite_360_path,
        composite_360_url=asset_url(project.project_id, project.composite_360_path or project.base_360_path),
        variants=variants,
        frames=frames,
        versions=versions,
        panorama_layers=layers,
    )


def frame_to_payload(project: ProjectMetadata, frame: FrameRecord) -> FramePayload:
    active_path = frame.rendered_frame_path or frame.base_frame_path
    if not frame.rendered_frame_path and frame.active_version_id and frame.active_version_id in project.versions:
        active_path = project.versions[frame.active_version_id].result_path
    return FramePayload(
        frame_id=frame.frame_id,
        captured_at=frame.captured_at,
        source_view=asdict(frame.source_view),
        base_frame_path=frame.base_frame_path,
        rendered_frame_path=frame.rendered_frame_path,
        width=frame.width,
        height=frame.height,
        active_version_id=frame.active_version_id,
        version_ids=frame.version_ids,
        base_frame_url=asset_url(project.project_id, frame.base_frame_path),
        active_image_url=asset_url(project.project_id, active_path),
    )


def layer_to_payload(project: ProjectMetadata, layer: PanoramaLayerRecord) -> PanoramaLayerPayload:
    return PanoramaLayerPayload(
        layer_id=layer.layer_id,
        layer_type=layer.layer_type,
        name=layer.name,
        source_type=layer.source_type,
        asset_path=layer.asset_path,
        asset_url=asset_url(project.project_id, layer.asset_path) if layer.asset_path else "",
        mask_path=layer.mask_path,
        mask_url=asset_url(project.project_id, layer.mask_path) if layer.mask_path else None,
        created_at=layer.created_at,
        z_order=layer.z_order,
        visible=layer.visible,
        locked=layer.locked,
        prompt=layer.prompt,
        asset_reference=layer.asset_reference,
        frame_id=layer.frame_id,
        source_view=asdict(layer.source_view) if layer.source_view else None,
        panorama_bbox=layer.panorama_bbox,
        legacy=layer.legacy,
    )


def version_to_payload(project: ProjectMetadata, version: VersionRecord) -> VersionPayload:
    return VersionPayload(
        version_id=version.version_id,
        frame_id=version.frame_id,
        parent_version_id=version.parent_version_id,
        prompt=version.prompt,
        edit_mode=version.edit_mode,
        denoise_strength=version.denoise_strength,
        mask_path=version.mask_path,
        result_path=version.result_path,
        created_at=version.created_at,
        width=version.width,
        height=version.height,
        change_summary=version.change_summary,
        result_url=asset_url(project.project_id, version.result_path),
        mask_url=asset_url(project.project_id, version.mask_path),
        image_provider=version.image_provider,
        changed_layer_ids=version.changed_layer_ids,
    )


def variant_to_payload(project: ProjectMetadata, variant: ProjectVariantRecord) -> ProjectVariantPayload:
    return ProjectVariantPayload(
        variant_id=variant.variant_id,
        image_path=variant.image_path,
        image_url=asset_url(project.project_id, variant.image_path),
        prompt=variant.prompt,
        image_provider=variant.image_provider,
        created_at=variant.created_at,
        width=variant.width,
        height=variant.height,
    )


def project_summary(project: ProjectMetadata) -> ProjectSummaryPayload:
    return ProjectSummaryPayload(
        project_id=project.project_id,
        title=project.title,
        design_type=project.design_type,
        source_type=project.source_type,
        generation_mode=project.generation_mode,
        cost_pkr=project.cost_pkr,
        creation_date=project.creation_date,
        last_modified=project.last_modified,
        status=project.status,
        thumbnail_url=asset_url(project.project_id, project.thumbnail_path),
        variant_count=len(project.variants),
        frame_count=len(project.frames),
        version_count=len(project.versions),
    )


def asset_url(project_id: str, relative_path: str) -> str:
    return f"/projects/{project_id}/assets/{relative_path}"


def variant_batch_to_payload(batch: Dict[str, object]) -> ProjectVariantBatchPayload:
    return ProjectVariantBatchPayload(
        batch_id=str(batch["batch_id"]),
        title=str(batch["title"]),
        design_type=batch["design_type"],  # type: ignore[arg-type]
        source_type=batch["source_type"],  # type: ignore[arg-type]
        generation_mode=str(batch.get("generation_mode", "regenerate")),
        cost_pkr=float(batch.get("cost_pkr", 0.0) or 0.0),
        variant_count=int(batch.get("variant_count", 0) or 0),
        use_local_assets=bool(batch.get("use_local_assets", False)),
        completed_count=int(batch.get("completed_count", 0) or 0),
        successful_count=int(batch.get("successful_count", 0) or 0),
        failed_count=int(batch.get("failed_count", 0) or 0),
        status=str(batch.get("status", "queued")),
        error=str(batch.get("error")) if batch.get("error") else None,
        analysis=batch.get("analysis") if isinstance(batch.get("analysis"), str) else None,
        local_asset_pack=str(batch.get("local_asset_pack")) if batch.get("local_asset_pack") else None,
        variants=[
            ProjectVariantItemPayload(
                variant_id=str(item["variant_id"]),
                image_url=str(item["image_url"]) if item.get("image_url") else None,
                prompt=str(item["prompt"]),
                image_provider=str(item.get("image_provider")) if item.get("image_provider") else None,
                status=str(item.get("status", "ready")),
                error=str(item.get("error")) if item.get("error") else None,
            )
            for item in batch.get("variants", [])
            if isinstance(item, dict)
        ],
    )


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def root() -> JSONResponse:
    return JSONResponse(
        {
            "name": "AI Designer Backend API",
            "status": "ok",
            "docs": "/docs",
            "health": "/health",
            "app_status": "/app/status",
        }
    )


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/app/status")
def app_status() -> Dict[str, object]:
    return service.get_app_status()


@app.get("/app/sharing/status")
def app_sharing_status() -> Dict[str, object]:
    return sharing_runtime.status()


@app.post("/app/sharing/status")
def app_sharing_update(payload: Dict[str, bool]) -> Dict[str, object]:
    try:
        return sharing_runtime.update(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/projects", response_model=List[ProjectSummaryPayload])
def list_projects(search: Optional[str] = Query(default=None)) -> List[ProjectSummaryPayload]:
    projects = service.list_projects(search=search)
    return [project_summary(project) for project in projects]


@app.post("/projects", response_model=ProjectPayload)
def create_project(payload: CreateProjectRequest) -> ProjectPayload:
    try:
        if payload.source_type == "ai":
            raise ValueError("Use /project-variants to generate and accept a project variant batch.")
        project = service.create_project(
            title=payload.title,
            design_type=payload.design_type,
            source_type=payload.source_type,
            generation_mode=payload.generation_mode,
            prompt=payload.prompt,
            upload_path=payload.upload_path,
            cost_pkr=payload.cost_pkr,
        )
        return project_to_payload(project)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/project-variants", response_model=ProjectVariantBatchPayload)
def create_project_variants(payload: CreateProjectVariantRequest) -> ProjectVariantBatchPayload:
    try:
        batch = service.generate_project_variants(
            title=payload.title,
            design_type=payload.design_type,
            source_type=payload.source_type,
            generation_mode=payload.generation_mode,
            prompt=payload.prompt,
            upload_path=payload.upload_path,
            upload_data_url=payload.upload_data_url,
            cost_pkr=payload.cost_pkr,
            count=payload.count,
            use_local_assets=payload.use_local_assets,
        )
        return variant_batch_to_payload(batch)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/project-variants/{batch_id}", response_model=ProjectVariantBatchPayload)
def get_project_variants(batch_id: str) -> ProjectVariantBatchPayload:
    try:
        return variant_batch_to_payload(service.get_project_variant_batch(batch_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/project-variants/{batch_id}/assets/{asset_name}")
def get_project_variant_asset(batch_id: str, asset_name: str) -> FileResponse:
    file_path = service.resolve_variant_asset(batch_id, asset_name)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Variant asset not found.")
    return FileResponse(
        file_path,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Cross-Origin-Resource-Policy": "cross-origin",
        },
    )


@app.post("/project-variants/{batch_id}/accept", response_model=ProjectPayload)
def accept_project_variant(batch_id: str, payload: AcceptProjectVariantRequest) -> ProjectPayload:
    try:
        project = service.accept_project_variant(batch_id, payload.variant_id)
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/projects/{project_id}/variants/{variant_id}/activate", response_model=ProjectPayload)
def activate_project_variant(project_id: str, variant_id: str) -> ProjectPayload:
    try:
        project = service.activate_project_variant(project_id, variant_id)
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/projects/{project_id}", response_model=ProjectPayload)
def get_project(project_id: str) -> ProjectPayload:
    try:
        return project_to_payload(service.get_project(project_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/projects/{project_id}/assets/{asset_path:path}")
def get_project_asset(project_id: str, asset_path: str) -> FileResponse:
    file_path = repository.resolve_project_asset(project_id, asset_path)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(
        file_path,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Cross-Origin-Resource-Policy": "cross-origin",
        },
    )


@app.post("/projects/{project_id}/capture-frame", response_model=ProjectPayload)
def capture_frame(project_id: str, payload: CaptureFrameRequest) -> ProjectPayload:
    try:
        project, _ = service.capture_frame(
            project_id=project_id,
            yaw=payload.yaw,
            pitch=payload.pitch,
            fov=payload.fov,
            width=payload.width,
            height=payload.height,
            capture_data_url=payload.capture_data_url,
        )
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/projects/{project_id}/layers", response_model=List[PanoramaLayerPayload])
def get_layers(project_id: str) -> List[PanoramaLayerPayload]:
    try:
        project = service.get_project(project_id)
        return [layer_to_payload(project, layer) for layer in sorted(project.panorama_layers.values(), key=lambda item: item.z_order)]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/projects/{project_id}/asset-library", response_model=List[AssetLibraryItemPayload])
def list_asset_library(project_id: str) -> List[AssetLibraryItemPayload]:
    try:
        return [AssetLibraryItemPayload(**item) for item in service.list_asset_library(project_id)]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/projects/{project_id}/asset-library/upload", response_model=List[AssetLibraryItemPayload])
def upload_asset_library(project_id: str, payload: AssetLibraryUploadRequest) -> List[AssetLibraryItemPayload]:
    try:
        service.upload_asset_library_item(project_id, payload.name, payload.asset_data_url)
        return [AssetLibraryItemPayload(**item) for item in service.list_asset_library(project_id)]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/projects/{project_id}/layers/edit", response_model=ProjectPayload)
def edit_layers(project_id: str, payload: LayerEditRequest) -> ProjectPayload:
    try:
        project, _, _, _ = service.apply_layer_edit(
            project_id=project_id,
            frame_id=payload.frame_id,
            prompt=payload.prompt,
            mask_data_url=payload.mask_data_url,
            edit_mode=payload.edit_mode,
            source_version_id=payload.source_version_id,
            object_source=payload.object_source,
            asset_data_url=payload.asset_data_url,
            asset_reference=payload.asset_reference,
            layer_name=payload.layer_name,
            denoise_strength=payload.denoise_strength,
        )
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/projects/{project_id}/layers/object-from-asset", response_model=ProjectPayload)
def object_from_asset(project_id: str, payload: ObjectFromAssetRequest) -> ProjectPayload:
    try:
        project = service.add_object_from_asset(
            project_id=project_id,
            frame_id=payload.frame_id,
            source_version_id=payload.source_version_id,
            mask_data_url=payload.mask_data_url,
            asset_data_url=payload.asset_data_url,
            layer_name=payload.layer_name,
            asset_reference=payload.asset_reference,
        )
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/projects/{project_id}/layers/select", response_model=LayerSelectResponse)
def select_layer(project_id: str, payload: LayerSelectRequest) -> LayerSelectResponse:
    try:
        return service.select_layer(project_id, payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/projects/{project_id}/layers/{layer_id}/visibility", response_model=ProjectPayload)
def set_layer_visibility(project_id: str, layer_id: str, payload: LayerVisibilityRequest) -> ProjectPayload:
    try:
        return project_to_payload(service.set_layer_visibility(project_id, layer_id, payload.visible))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/frames/{frame_id}/versions", response_model=ProjectPayload)
def create_version(frame_id: str, payload: CreateVersionRequest) -> ProjectPayload:
    try:
        project, _ = service.create_version(
            frame_id=frame_id,
            prompt=payload.prompt,
            mask_data_url=payload.mask_data_url,
            parent_version_id=payload.parent_version_id,
            source_version_id=payload.source_version_id,
            change_summary=payload.change_summary,
            edit_mode=payload.edit_mode,
            denoise_strength=payload.denoise_strength,
        )
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/frames/{frame_id}/variants", response_model=ProjectPayload)
def create_variants(frame_id: str, payload: CreateVariantsRequest) -> ProjectPayload:
    try:
        project, _ = service.create_variants(
            frame_id=frame_id,
            prompt=payload.prompt,
            mask_data_url=payload.mask_data_url,
            source_version_id=payload.source_version_id,
            edit_mode=payload.edit_mode,
            denoise_strength=payload.denoise_strength,
            count=payload.count,
        )
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/frames/{frame_id}/versions", response_model=List[VersionPayload])
def get_versions(frame_id: str) -> List[VersionPayload]:
    try:
        match = repository.find_frame(frame_id)
        if match is None:
            raise FileNotFoundError(f"Frame {frame_id} was not found.")
        project, _ = match
        return [version_to_payload(project, version) for version in service.get_versions(frame_id)]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/versions/{version_id}/resume", response_model=ProjectPayload)
def resume_version(version_id: str) -> ProjectPayload:
    try:
        project, _ = service.resume_version(version_id)
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/versions/{version_id}", response_model=ProjectPayload)
def delete_version(version_id: str) -> ProjectPayload:
    try:
        project = service.delete_version(version_id)
        return project_to_payload(project)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/chat/messages")
def chat_message(payload: ChatMessageRequest) -> Dict[str, object]:
    try:
        return service.send_chat_message(project_id=payload.project_id, prompt=payload.prompt)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="OpenRouter free models are busy right now. Try again in a moment.") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/chat/sessions/{project_id}/messages")
def chat_message_with_project(project_id: str, payload: ChatMessageRequest) -> Dict[str, object]:
    try:
        return service.send_chat_message(project_id=project_id, prompt=payload.prompt)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="OpenRouter free models are busy right now. Try again in a moment.") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def main() -> None:
    import uvicorn

    host = os.environ.get("AI_DESIGNER_BACKEND_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.environ.get("AI_DESIGNER_BACKEND_PORT", "8008") or "8008")

    try:
        backend_runtime.prepare_runtime(host, port)
    except RuntimeError as exc:
        print(f"Backend startup aborted: {exc}")
        raise SystemExit(1) from exc

    launch_frontend_preview()
    try:
        uvicorn.run("backend.api.app:app", host=host, port=port, reload=False)
    finally:
        stop_frontend_preview()


@app.on_event("startup")
def startup_chat_warmup() -> None:
    service.start_chat_warmup()


def launch_frontend_preview() -> None:
    global preview_process
    if os.environ.get("AI_DESIGNER_DISABLE_PREVIEW_AUTOSTART") == "1":
        return
    if preview_process is not None and preview_process.poll() is None:
        return
    if _is_port_open("127.0.0.1", 4173):
        return

    desktop_dir = project_root / "desktop"
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    preview_process = subprocess.Popen(
        [npm_cmd, "run", "preview", "--", "--host", "0.0.0.0", "--port", "4173"],
        cwd=str(desktop_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    atexit.register(stop_frontend_preview)


def stop_frontend_preview() -> None:
    global preview_process
    if preview_process is not None and preview_process.poll() is None:
        preview_process.terminate()
    preview_process = None


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


if __name__ == "__main__":
    main()
