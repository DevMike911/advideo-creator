"""AdVideo MCP Server — Tools, resources, and prompts for social media video ad creation."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from audio_engine import ElevenLabsVoiceEngine, MusicEngine, OpenAIVoiceEngine, create_voice_engine
from brand_engine import BrandProfileManager
from competitor_engine import CompetitorEngine
from grading_engine import CompositionGrader, ConsistencyGrader, ImageGrader, MusicGrader, VoiceoverGrader
from image_engine import ASPECT_RATIO_MAP, NATIVE_RESOLUTION_MAP, create_image_engine
from insights_engine import InsightsEngine, Thresholds
from meta_ads_engine import MetaAdsEngine
from optimizer_loop import OptimizerLoop
from stock_engine import StockVideoEngine
from video_engine import VideoComposer, VideoExporter

load_dotenv()

# ── Server Instance ─────────────────────────────────────────────────────────
mcp = FastMCP("advideo-mcp-server")

PROJECTS_DIR = Path("projects")

# ── Singleton Engines ──────────────────────────────────────────────────────
_image_engine = create_image_engine()
_voice_engine: OpenAIVoiceEngine | ElevenLabsVoiceEngine | None = None
_music_engine = MusicEngine()
_video_composer = VideoComposer()
_video_exporter = VideoExporter()
_brand_manager = BrandProfileManager()
_voiceover_grader = VoiceoverGrader()
_composition_grader = CompositionGrader()
_image_grader = ImageGrader()
_music_grader = MusicGrader()
_consistency_grader = ConsistencyGrader()
_stock_engine = StockVideoEngine()
_meta_engine = MetaAdsEngine()
_competitor_engine = CompetitorEngine()
_insights_engine = InsightsEngine()
_active_brand_profile: dict | None = None


def _get_voice_engine() -> OpenAIVoiceEngine | ElevenLabsVoiceEngine:
    """Get or create the voice engine singleton. Raises RuntimeError if no voice API key is set."""
    global _voice_engine
    if _voice_engine is None:
        _voice_engine = create_voice_engine()
    return _voice_engine


# ── Helpers ─────────────────────────────────────────────────────────────────
def _progress(message: str) -> None:
    """Write a progress message to stderr (visible in client terminal, won't interfere with MCP stdio)."""
    sys.stderr.write(f"  [progress] {message}\n")
    sys.stderr.flush()


def _slugify(text: str) -> str:
    """Convert text to a URL-friendly slug."""
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[\s_]+", "-", slug).strip("-")
    return slug


def _project_path(project_id: str) -> Path:
    """Return the project directory path."""
    return PROJECTS_DIR / project_id


def _load_project_json(project_id: str) -> dict:
    """Load project.json for a given project."""
    path = _project_path(project_id) / "project.json"
    if not path.exists():
        raise FileNotFoundError(f"Project '{project_id}' not found.")
    return json.loads(path.read_text())


def _save_project_json(project_id: str, data: dict) -> None:
    """Save project.json for a given project."""
    path = _project_path(project_id) / "project.json"
    path.write_text(json.dumps(data, indent=2))


# ── Asset Caching ─────────────────────────────────────────────────────────
def _asset_hash(*parts: str) -> str:
    """Compute a deterministic hash from input parameters for cache key."""
    combined = "|".join(str(p) for p in parts)
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


def _check_cache(project_id: str, asset_key: str, input_hash: str) -> str | None:
    """Check if a cached asset with the same input hash exists.
    Returns the cached file path if found, None otherwise."""
    meta = _load_project_json(project_id)
    cache = meta.get("asset_cache", {})
    entry = cache.get(asset_key)
    if entry and entry.get("hash") == input_hash:
        cached_path = entry.get("path")
        if cached_path and Path(cached_path).exists():
            return cached_path
    return None


def _store_cache(project_id: str, asset_key: str, input_hash: str, file_path: str) -> None:
    """Store an asset's input hash in the project cache."""
    meta = _load_project_json(project_id)
    if "asset_cache" not in meta:
        meta["asset_cache"] = {}
    meta["asset_cache"][asset_key] = {"hash": input_hash, "path": file_path}
    _save_project_json(project_id, meta)


def _clear_cache(project_id: str) -> int:
    """Clear all cached asset hashes for a project. Returns number cleared."""
    meta = _load_project_json(project_id)
    count = len(meta.get("asset_cache", {}))
    meta["asset_cache"] = {}
    _save_project_json(project_id, meta)
    return count


# ── Project Management Tools ────────────────────────────────────────────────
@mcp.tool(
    name="create_project",
    description="Create a new video ad project with directory structure and metadata.",
)
def create_project(
    project_name: Annotated[str, "Name of the project"],
    platform: Annotated[str, "Target platform: tiktok, instagram_reel, instagram_feed, or youtube"],
    duration_seconds: Annotated[int, "Target duration in seconds (5-30)"],
) -> str:
    """Create a new video ad project."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    project_id = f"{_slugify(project_name)}-{timestamp[-6:]}"

    workspace = _project_path(project_id)
    for subdir in ["scripts", "images", "audio", "video", "exports"]:
        (workspace / subdir).mkdir(parents=True, exist_ok=True)

    metadata = {
        "name": project_name,
        "project_id": project_id,
        "platform": platform,
        "duration_seconds": max(5, min(30, duration_seconds)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stage": "init",
    }
    _save_project_json(project_id, metadata)

    return json.dumps({"project_id": project_id, "workspace_path": str(workspace)})


@mcp.tool(
    name="get_project_status",
    description="Get the current status and asset counts for a project.",
)
def get_project_status(
    project_id: Annotated[str, "The project ID"],
) -> str:
    """Get project status including asset counts."""
    meta = _load_project_json(project_id)
    workspace = _project_path(project_id)

    def _count(subdir: str) -> int:
        d = workspace / subdir
        return len(list(d.iterdir())) if d.exists() else 0

    return json.dumps({
        "project_id": project_id,
        "name": meta.get("name"),
        "platform": meta.get("platform"),
        "duration_seconds": meta.get("duration_seconds"),
        "stage": meta.get("stage"),
        "script_versions": _count("scripts"),
        "images_count": _count("images"),
        "audio_files": _count("audio"),
        "video_files": _count("video"),
        "exports_count": _count("exports"),
    })


@mcp.tool(
    name="list_projects",
    description="List all existing projects with their metadata.",
)
def list_projects() -> str:
    """List all projects in the projects directory."""
    if not PROJECTS_DIR.exists():
        return json.dumps([])

    projects = []
    for entry in sorted(PROJECTS_DIR.iterdir()):
        pj = entry / "project.json"
        if pj.exists():
            meta = json.loads(pj.read_text())
            projects.append({
                "project_id": meta.get("project_id", entry.name),
                "name": meta.get("name"),
                "platform": meta.get("platform"),
                "stage": meta.get("stage"),
                "last_modified": datetime.fromtimestamp(
                    pj.stat().st_mtime, tz=timezone.utc
                ).isoformat(),
            })
    return json.dumps(projects)


@mcp.tool(
    name="delete_project",
    description="Permanently delete a project and all its assets.",
)
def delete_project(
    project_id: Annotated[str, "The project ID to delete"],
) -> str:
    """Delete a project directory entirely."""
    workspace = _project_path(project_id)
    if not workspace.exists():
        return json.dumps({"error": f"Project '{project_id}' not found."})
    shutil.rmtree(workspace)
    return json.dumps({"deleted": project_id, "status": "ok"})


@mcp.tool(
    name="duplicate_project",
    description="Duplicate a project's script and settings to a new project. Does NOT copy generated assets (images, audio, video).",
)
def duplicate_project(
    source_project_id: Annotated[str, "The project ID to duplicate"],
    new_name: Annotated[str, "Name for the new project (optional, defaults to '<original>-copy')"] = "",
) -> str:
    """Duplicate a project's script and settings to a new project."""
    source_path = _project_path(source_project_id)
    if not source_path.exists():
        return json.dumps({"error": f"Project '{source_project_id}' not found."})

    source_meta = _load_project_json(source_project_id)
    project_name = new_name or f"{source_meta.get('name', source_project_id)}-copy"

    # Create new project
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    new_id = f"{_slugify(project_name)}-{timestamp[-6:]}"
    new_path = _project_path(new_id)
    for subdir in ["scripts", "images", "audio", "video", "exports"]:
        (new_path / subdir).mkdir(parents=True, exist_ok=True)

    # Copy metadata with new identity
    new_meta = {
        "name": project_name,
        "project_id": new_id,
        "platform": source_meta.get("platform", "tiktok"),
        "duration_seconds": source_meta.get("duration_seconds", 15),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stage": "init",
        "duplicated_from": source_project_id,
    }
    _save_project_json(new_id, new_meta)

    # Copy scripts
    source_scripts = source_path / "scripts"
    if source_scripts.exists():
        for script_file in source_scripts.glob("v*.json"):
            shutil.copy2(script_file, new_path / "scripts" / script_file.name)
        new_meta["stage"] = "script"
        _save_project_json(new_id, new_meta)

    return json.dumps({
        "project_id": new_id,
        "duplicated_from": source_project_id,
        "scripts_copied": len(list((new_path / "scripts").glob("v*.json"))),
    })


@mcp.tool(
    name="save_script",
    description="Save a script JSON to the project, auto-incrementing the version number.",
)
def save_script(
    project_id: Annotated[str, "The project ID"],
    script_json: Annotated[str, "The script as a JSON string"],
) -> str:
    """Save a script version to disk."""
    scripts_dir = _project_path(project_id) / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(scripts_dir.glob("v*.json"))
    version = len(existing) + 1
    script_path = scripts_dir / f"v{version}.json"
    script_path.write_text(script_json)

    meta = _load_project_json(project_id)
    meta["stage"] = "script"
    _save_project_json(project_id, meta)

    return json.dumps({"script_path": str(script_path), "version": version})


@mcp.tool(
    name="load_script",
    description="Load a saved script version. Defaults to the latest version.",
)
def load_script(
    project_id: Annotated[str, "The project ID"],
    version: Annotated[int | None, "Script version number (defaults to latest)"] = None,
) -> str:
    """Load a script version from disk."""
    scripts_dir = _project_path(project_id) / "scripts"
    if not scripts_dir.exists():
        return json.dumps({"error": "No scripts found for this project."})

    if version is not None:
        script_path = scripts_dir / f"v{version}.json"
    else:
        existing = sorted(scripts_dir.glob("v*.json"))
        if not existing:
            return json.dumps({"error": "No scripts found for this project."})
        script_path = existing[-1]

    if not script_path.exists():
        return json.dumps({"error": f"Script version {version} not found."})

    return script_path.read_text()


@mcp.tool(
    name="cleanup_project",
    description="Delete intermediate files from a project to free disk space.",
)
def cleanup_project(
    project_id: Annotated[str, "The project ID"],
    keep_exports: Annotated[bool, "Whether to keep the exports directory"] = True,
) -> str:
    """Clean up intermediate project files."""
    workspace = _project_path(project_id)
    if not workspace.exists():
        return json.dumps({"error": f"Project '{project_id}' not found."})

    freed = 0
    dirs_to_clean = ["images", "audio", "video"]
    if not keep_exports:
        dirs_to_clean.append("exports")

    for subdir in dirs_to_clean:
        d = workspace / subdir
        if d.exists():
            for f in d.iterdir():
                freed += f.stat().st_size
                f.unlink()

    return json.dumps({"freed_mb": round(freed / (1024 * 1024), 2)})


# ── Cache Tools ────────────────────────────────────────────────────────
@mcp.tool(
    name="get_cache_status",
    description="Show cached vs uncached assets for a project.",
)
def get_cache_status(
    project_id: Annotated[str, "The project ID"],
) -> str:
    """Return cache status for a project's assets."""
    meta = _load_project_json(project_id)
    cache = meta.get("asset_cache", {})
    entries = []
    for key, val in cache.items():
        exists = Path(val["path"]).exists() if val.get("path") else False
        entries.append({"asset": key, "cached": exists, "path": val.get("path", "")})
    return json.dumps({"project_id": project_id, "cached_assets": entries, "total": len(entries)})


@mcp.tool(
    name="clear_project_cache",
    description="Clear all cached asset hashes for a project, forcing regeneration on next run.",
)
def clear_project_cache(
    project_id: Annotated[str, "The project ID"],
) -> str:
    """Clear asset cache for a project."""
    count = _clear_cache(project_id)
    return json.dumps({"project_id": project_id, "cleared": count})


# ── System Tools ────────────────────────────────────────────────────────────
@mcp.tool(
    name="check_system",
    description="Check system capabilities: GPU, FFmpeg, disk space, Python version.",
)
def check_system() -> str:
    """Check system capabilities for media generation."""
    # GPU check
    gpu_info = "not installed"
    vram_gb = 0
    try:
        import torch
        if torch.cuda.is_available():
            gpu_info = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_mem / (1024**3), 1)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            gpu_info = "Apple MPS"
        else:
            gpu_info = "CPU only"
    except ImportError:
        gpu_info = "torch not installed"

    # FFmpeg
    ffmpeg_installed = shutil.which("ffmpeg") is not None

    # Hardware encoder detection
    hw_encoder_info = _video_exporter.get_hw_encoder_info()

    # Disk space
    usage = shutil.disk_usage(Path.cwd())
    disk_free_gb = round(usage.free / (1024**3), 1)

    return json.dumps({
        "gpu": gpu_info,
        "vram_gb": vram_gb,
        "ffmpeg": ffmpeg_installed,
        "hw_encoder": hw_encoder_info,
        "disk_free_gb": disk_free_gb,
        "python_version": platform.python_version(),
    })


@mcp.tool(
    name="install_model",
    description="Check if an AI model is installed and provide install instructions if not.",
)
def install_model(
    model_name: Annotated[str, "Model to check: stable-diffusion, coqui-tts, sadtalker, or musicgen"],
) -> str:
    """Check model installation status and provide install commands."""
    model_info = {
        "stable-diffusion": {
            "check_package": "diffusers",
            "size_gb": 6.5,
            "install_command": "uv add diffusers torch transformers accelerate safetensors",
        },
        "coqui-tts": {
            "check_package": "TTS",
            "size_gb": 0.5,
            "install_command": "uv add TTS",
        },
        "sadtalker": {
            "check_package": "sadtalker",
            "size_gb": 1.5,
            "install_command": "pip install sadtalker",
        },
        "musicgen": {
            "check_package": "audiocraft",
            "size_gb": 0.3,
            "install_command": "uv add git+https://github.com/facebookresearch/audiocraft.git",
        },
    }

    if model_name not in model_info:
        return json.dumps({
            "error": f"Unknown model '{model_name}'. Available: {', '.join(model_info.keys())}"
        })

    info = model_info[model_name]
    try:
        __import__(info["check_package"])
        status = "installed"
    except ImportError:
        status = "not_installed"

    return json.dumps({
        "model": model_name,
        "status": status,
        "size_gb": info["size_gb"],
        "install_command": info["install_command"] if status == "not_installed" else None,
    })


# ── Variant Tools ──────────────────────────────────────────────────────────
@mcp.tool(
    name="create_variant",
    description="Create an A/B variant of a project. Duplicates the project with a variant label and optionally saves a modified script.",
)
def create_variant(
    source_project_id: Annotated[str, "The project ID to create a variant from"],
    variant_label: Annotated[str, "Variant label (e.g., 'hook-a', 'cta-b', 'tone-serious')"],
    modified_script_json: Annotated[str, "Modified script JSON for this variant (optional — if empty, copies the original script)"] = "",
) -> str:
    """Create an A/B variant of a project with a label.

    The variant is a full project duplicate with the variant label appended.
    If a modified script is provided, it replaces the copied script.
    """
    source_path = _project_path(source_project_id)
    if not source_path.exists():
        return json.dumps({"error": f"Project '{source_project_id}' not found."})

    source_meta = _load_project_json(source_project_id)
    base_name = source_meta.get("name", source_project_id)
    variant_name = f"{base_name}-{variant_label}"

    # Create via duplicate_project logic
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    variant_id = f"{_slugify(variant_name)}-{timestamp[-6:]}"
    variant_path = _project_path(variant_id)
    for subdir in ["scripts", "images", "audio", "video", "exports", "scenes"]:
        (variant_path / subdir).mkdir(parents=True, exist_ok=True)

    # Copy metadata with variant info
    variant_meta = {
        "name": variant_name,
        "project_id": variant_id,
        "platform": source_meta.get("platform", "tiktok"),
        "duration_seconds": source_meta.get("duration_seconds", 15),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stage": "init",
        "variant_of": source_project_id,
        "variant_label": variant_label,
    }
    _save_project_json(variant_id, variant_meta)

    if modified_script_json:
        # Save the modified script as v1
        script_path = variant_path / "scripts" / "v1.json"
        try:
            script_data = json.loads(modified_script_json)
            script_path.write_text(json.dumps(script_data, indent=2))
            variant_meta["stage"] = "script"
            _save_project_json(variant_id, variant_meta)
        except json.JSONDecodeError as e:
            return json.dumps({"error": f"Invalid script JSON: {e}"})
    else:
        # Copy scripts from source
        source_scripts = source_path / "scripts"
        if source_scripts.exists():
            for script_file in source_scripts.glob("v*.json"):
                shutil.copy2(script_file, variant_path / "scripts" / script_file.name)
            variant_meta["stage"] = "script"
            _save_project_json(variant_id, variant_meta)

    return json.dumps({
        "variant_id": variant_id,
        "variant_label": variant_label,
        "source_project": source_project_id,
        "has_modified_script": bool(modified_script_json),
    })


@mcp.tool(
    name="list_variants",
    description="List all A/B variants of a project.",
)
def list_variants(
    project_id: Annotated[str, "The source project ID to find variants for"],
) -> str:
    """List all variants that were created from a given project."""
    if not PROJECTS_DIR.exists():
        return json.dumps([])

    variants = []
    for project_dir in PROJECTS_DIR.iterdir():
        if not project_dir.is_dir():
            continue
        meta_path = project_dir / "project.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            continue

        if meta.get("variant_of") == project_id:
            variants.append({
                "variant_id": meta.get("project_id", project_dir.name),
                "variant_label": meta.get("variant_label", ""),
                "name": meta.get("name", ""),
                "stage": meta.get("stage", "init"),
                "created_at": meta.get("created_at", ""),
            })

    variants.sort(key=lambda v: v.get("created_at", ""))
    return json.dumps(variants)


@mcp.tool(
    name="compare_variants",
    description="Compare scripts across A/B variants. Shows differences in hook, CTA, tone, and scene count.",
)
def compare_variants(
    project_ids_json: Annotated[str, "JSON array of project IDs to compare (2-5 projects)"],
) -> str:
    """Compare scripts across multiple variants or projects.

    Returns a side-by-side summary of key script differences.
    """
    try:
        project_ids = json.loads(project_ids_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON array: {e}"})

    if len(project_ids) < 2:
        return json.dumps({"error": "Need at least 2 project IDs to compare"})

    comparisons = []
    for pid in project_ids[:5]:  # Max 5
        scripts_dir = _project_path(pid) / "scripts"
        meta = _load_project_json(pid)

        script = None
        if scripts_dir.exists():
            existing = sorted(scripts_dir.glob("v*.json"))
            if existing:
                try:
                    script = json.loads(existing[-1].read_text())
                except json.JSONDecodeError:
                    pass

        entry = {
            "project_id": pid,
            "name": meta.get("name", pid),
            "variant_label": meta.get("variant_label", "original"),
        }

        if script:
            scenes = script.get("scenes", [])
            hook_scene = next((s for s in scenes if s.get("type") == "hook"), None)
            cta_scene = next((s for s in scenes if s.get("type") == "cta"), None)

            entry["scene_count"] = len(scenes)
            entry["tone"] = script.get("tone", "unknown")
            entry["target_audience"] = script.get("target_audience", "unknown")
            entry["hook_text"] = hook_scene.get("voiceover_text", "") if hook_scene else ""
            entry["hook_overlay"] = hook_scene.get("text_overlay", "") if hook_scene else ""
            entry["cta_text"] = cta_scene.get("voiceover_text", "") if cta_scene else ""
            entry["cta_overlay"] = cta_scene.get("text_overlay", "") if cta_scene else ""
            entry["total_voiceover"] = " | ".join(
                s.get("voiceover_text", "") for s in scenes
            )
        else:
            entry["error"] = "No script found"

        comparisons.append(entry)

    return json.dumps({"comparisons": comparisons, "count": len(comparisons)})


# ── Batch Image Generation ─────────────────────────────────────────────────
@mcp.tool(
    name="generate_all_scene_images",
    description="Batch-generate images for ALL scenes in one tool call. Faster (1 round-trip) but less control than individual generate_scene_image calls. Use for speed; use individual calls for maximum quality control.",
)
def generate_all_scene_images(
    project_id: Annotated[str, "The project ID"],
    style: Annotated[str, "Image style for all scenes: photorealistic, cartoon, flat-design, or watercolor"] = "photorealistic",
    aspect_ratio: Annotated[str, "Aspect ratio: 9:16, 1:1, or 16:9"] = "9:16",
    seed: Annotated[int | None, "Random seed for reproducibility (optional)"] = None,
) -> str:
    """Generate images for all scenes in the saved script in a single tool call.

    Reads the latest script, extracts image_prompt from each scene, and generates
    all images sequentially. Returns results for each scene.

    Tradeoff: Faster (1 tool round-trip vs N) but Claude loses the ability to
    adjust later scene prompts based on earlier results. Use individual
    generate_scene_image for maximum control over visual consistency.
    """
    # Load latest script
    scripts_dir = _project_path(project_id) / "scripts"
    if not scripts_dir.exists():
        return json.dumps({"error": "No scripts found. Save a script first."})

    existing = sorted(scripts_dir.glob("v*.json"))
    if not existing:
        return json.dumps({"error": "No scripts found. Save a script first."})

    try:
        script = json.loads(existing[-1].read_text())
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Failed to parse script: {e}"})

    scenes = script.get("scenes", [])
    if not scenes:
        return json.dumps({"error": "Script has no scenes."})

    # Load style modifiers
    styles = json.loads(image_styles_config())
    style_data = styles.get(style, styles["photorealistic"])
    # Use native platform resolution when backend supports it
    if getattr(_image_engine, "supports_native_resolution", False):
        width, height = NATIVE_RESOLUTION_MAP.get(aspect_ratio, (1080, 1080))
    else:
        width, height = ASPECT_RATIO_MAP.get(aspect_ratio, (1024, 1024))

    images_dir = _project_path(project_id) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    results = []
    _progress(f"Batch generating {len(scenes)} scene images ({_image_engine.backend_name})...")

    for scene in scenes:
        scene_index = scene.get("index", scenes.index(scene))
        image_prompt = scene.get("image_prompt", scene.get("visual_description", ""))
        if not image_prompt:
            results.append({
                "scene_index": scene_index,
                "error": "No image_prompt or visual_description in scene",
            })
            continue

        final_prompt = f"{image_prompt}, {style_data['modifier']}"
        final_negative = style_data["negative"]

        # Check cache
        cache_key = f"scene_image_{scene_index}"
        hash_parts = [final_prompt, final_negative, str(width), str(height)]
        if seed is not None:
            hash_parts.append(str(seed))
        input_hash = _asset_hash(*hash_parts)
        cached = _check_cache(project_id, cache_key, input_hash)
        if cached:
            results.append({
                "scene_index": scene_index,
                "image_path": cached,
                "resolution": f"{width}x{height}",
                "style": style,
                "cached": True,
            })
            continue

        try:
            _progress(f"  Generating scene {scene_index}...")
            start_time = time.monotonic()
            image, seed_used = _image_engine.generate(
                prompt=final_prompt,
                negative_prompt=final_negative,
                width=width,
                height=height,
                seed=seed,
            )
            elapsed = time.monotonic() - start_time

            image_path = images_dir / f"scene_{scene_index:02d}.png"
            image.save(str(image_path))
            _store_cache(project_id, cache_key, input_hash, str(image_path))

            results.append({
                "scene_index": scene_index,
                "image_path": str(image_path),
                "seed_used": seed_used,
                "resolution": f"{width}x{height}",
                "style": style,
                "generation_time": round(elapsed, 1),
            })
        except Exception as e:
            results.append({
                "scene_index": scene_index,
                "error": str(e),
            })

    succeeded = sum(1 for r in results if "image_path" in r)
    _progress(f"Batch complete: {succeeded}/{len(scenes)} images generated")

    return json.dumps({
        "results": results,
        "total_scenes": len(scenes),
        "succeeded": succeeded,
        "failed": len(scenes) - succeeded,
        "note": "Run evaluate_scene_image on each generated image to check quality.",
    })


# ── Image Generation Tools ──────────────────────────────────────────────────
@mcp.tool(
    name="generate_scene_image",
    description="Generate an image for a specific scene using Stable Diffusion XL.",
)
def generate_scene_image(
    project_id: Annotated[str, "The project ID"],
    scene_index: Annotated[int, "Scene index number"],
    prompt: Annotated[str, "Stable Diffusion prompt for the scene"],
    style: Annotated[str, "Image style: photorealistic, cartoon, flat-design, or watercolor"],
    aspect_ratio: Annotated[str, "Aspect ratio: 9:16, 1:1, or 16:9"],
    negative_prompt: Annotated[str, "Negative prompt to avoid unwanted elements"] = "",
    seed: Annotated[int | None, "Random seed for reproducibility (optional)"] = None,
) -> str:
    """Generate a scene image with style modifiers and save to the project directory."""
    # Load style modifiers
    styles = json.loads(image_styles_config())
    style_data = styles.get(style, styles["photorealistic"])

    final_prompt = f"{prompt}, {style_data['modifier']}"
    final_negative = f"{negative_prompt}, {style_data['negative']}" if negative_prompt else style_data["negative"]

    # Resolve dimensions — use native platform resolution when backend supports it
    if getattr(_image_engine, "supports_native_resolution", False):
        width, height = NATIVE_RESOLUTION_MAP.get(aspect_ratio, (1080, 1080))
    else:
        width, height = ASPECT_RATIO_MAP.get(aspect_ratio, (1024, 1024))

    # Check cache
    cache_key = f"scene_image_{scene_index}"
    # Only include seed in cache key when explicitly provided — unseeded generations
    # produce different results each time, so caching them by a fixed string is wrong.
    hash_parts = [final_prompt, final_negative, str(width), str(height)]
    if seed is not None:
        hash_parts.append(str(seed))
    input_hash = _asset_hash(*hash_parts)
    cached = _check_cache(project_id, cache_key, input_hash)
    if cached:
        return json.dumps({
            "image_path": cached,
            "seed_used": seed or 0,
            "resolution": f"{width}x{height}",
            "style": style,
            "cached": True,
        })

    _progress(f"Generating scene {scene_index} image ({_image_engine.backend_name})...")
    start_time = time.monotonic()
    image, seed_used = _image_engine.generate(
        prompt=final_prompt,
        negative_prompt=final_negative,
        width=width,
        height=height,
        seed=seed,
    )
    elapsed = time.monotonic() - start_time
    _progress(f"Scene {scene_index} image generated in {elapsed:.1f}s")

    # Save image
    images_dir = _project_path(project_id) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    image_path = images_dir / f"scene_{scene_index:02d}.png"
    image.save(str(image_path))

    _store_cache(project_id, cache_key, input_hash, str(image_path))

    return json.dumps({
        "image_path": str(image_path),
        "seed_used": seed_used,
        "resolution": f"{width}x{height}",
        "style": style,
    })


@mcp.tool(
    name="upscale_image",
    description="Upscale an image using AI (Real-ESRGAN via Replicate) or Lanczos fallback. Set REPLICATE_API_TOKEN for AI upscaling.",
)
def upscale_image(
    image_path: Annotated[str, "Path to the image file to upscale"],
    scale_factor: Annotated[int, "Scale factor: 2 or 4"] = 2,
) -> str:
    """Upscale an image using Real-ESRGAN via Replicate API (AI upscaling) or Lanczos fallback."""
    from PIL import Image

    path = Path(image_path)
    if not path.exists():
        return json.dumps({"error": f"Image not found: {image_path}"})

    out_path = path.with_stem(f"{path.stem}_upscaled")
    img = Image.open(path)
    orig_w, orig_h = img.size

    # Try Real-ESRGAN via Replicate for actual AI upscaling
    replicate_token = os.getenv("REPLICATE_API_TOKEN")
    if replicate_token:
        try:
            import io as _io

            import replicate

            _progress(f"AI upscaling image {scale_factor}x via Real-ESRGAN...")
            start_time = time.monotonic()
            client = replicate.Client(api_token=replicate_token)

            # Convert image to base64 data URI for Replicate input
            import base64
            buf = _io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            data_uri = f"data:image/png;base64,{b64}"

            output = client.run(
                "nightmareai/real-esrgan:f121d640bd286e1fdc67f9799164c1d5be36ff74576ee11c803ae5b665dd46aa",
                input={
                    "image": data_uri,
                    "scale": scale_factor,
                    "face_enhance": False,
                },
            )

            # output is a FileOutput — read the upscaled image
            upscaled = Image.open(_io.BytesIO(output.read()))
            upscaled.save(str(out_path))
            new_w, new_h = upscaled.size
            elapsed = time.monotonic() - start_time
            _progress(f"AI upscaling complete in {elapsed:.1f}s")

            return json.dumps({
                "image_path": str(out_path),
                "original_resolution": f"{orig_w}x{orig_h}",
                "new_resolution": f"{new_w}x{new_h}",
                "method": "Real-ESRGAN (AI upscaling)",
            })
        except Exception as e:
            logger.warning("Real-ESRGAN upscaling failed, falling back to Lanczos: %s", e)
            _progress("AI upscaling failed, using Lanczos fallback")

    # Fallback: Lanczos resampling
    new_w = orig_w * scale_factor
    new_h = orig_h * scale_factor
    upscaled = img.resize((new_w, new_h), Image.LANCZOS)
    out_path = path.with_stem(f"{path.stem}_upscaled")
    upscaled.save(str(out_path))

    method = "Lanczos (basic resize)"
    note = ""
    if not replicate_token:
        note = "Set REPLICATE_API_TOKEN for AI upscaling via Real-ESRGAN."

    result = {
        "image_path": str(out_path),
        "original_resolution": f"{orig_w}x{orig_h}",
        "new_resolution": f"{new_w}x{new_h}",
        "method": method,
    }
    if note:
        result["note"] = note
    return json.dumps(result)


@mcp.tool(
    name="list_project_images",
    description="List all generated images for a project with metadata.",
)
def list_project_images(
    project_id: Annotated[str, "The project ID"],
) -> str:
    """List all images in a project's images directory."""
    from PIL import Image

    images_dir = _project_path(project_id) / "images"
    if not images_dir.exists():
        return json.dumps([])

    images = []
    for f in sorted(images_dir.iterdir()):
        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            size_kb = round(f.stat().st_size / 1024, 1)
            try:
                img = Image.open(f)
                resolution = f"{img.width}x{img.height}"
                img.close()
            except Exception:
                resolution = "unknown"
            images.append({
                "filename": f.name,
                "path": str(f),
                "size_kb": size_kb,
                "resolution": resolution,
            })

    return json.dumps(images)


# ── Stock Video Tools ──────────────────────────────────────────────────────
@mcp.tool(
    name="search_stock_video",
    description="Search Pexels for stock video clips matching a query. Returns preview info (id, thumbnail, duration). Use for establishing shots, lifestyle footage, or backgrounds. Requires PEXELS_API_KEY.",
)
def search_stock_video(
    query: Annotated[str, "Search query (e.g., 'coffee shop interior', 'sunset cityscape')"],
    orientation: Annotated[str, "Video orientation: portrait, landscape, or square (or aspect ratio like 9:16)"] = "portrait",
    min_duration: Annotated[float, "Minimum clip duration in seconds"] = 2.0,
    max_duration: Annotated[float, "Maximum clip duration in seconds"] = 15.0,
    count: Annotated[int, "Number of results to return (max 15)"] = 3,
) -> str:
    """Search for stock video clips on Pexels.

    Best for: establishing shots, lifestyle footage, generic backgrounds.
    Product-specific scenes should still use generated images.
    """
    if not _stock_engine.available:
        return json.dumps({
            "error": "Stock video unavailable — PEXELS_API_KEY not set. "
                     "Get a free key at https://www.pexels.com/api/ and add it to .env"
        })

    _progress(f"Searching stock videos: '{query}'...")
    try:
        results = _stock_engine.search_videos(
            query=query,
            orientation=orientation,
            min_duration=min_duration,
            max_duration=max_duration,
            count=count,
        )
    except Exception as e:
        return json.dumps({"error": f"Stock video search failed: {e}"})

    if not results:
        return json.dumps({"results": [], "message": f"No stock videos found for '{query}'"})

    # Simplify results for Claude
    simplified = []
    for r in results:
        simplified.append({
            "id": r["id"],
            "duration": r["duration"],
            "resolution": f"{r['width']}x{r['height']}",
            "thumbnail": r["thumbnail"],
            "photographer": r.get("user", "Unknown"),
            "url": r["url"],
        })

    _progress(f"Found {len(simplified)} stock video(s) for '{query}'")
    return json.dumps({"results": simplified, "query": query})


@mcp.tool(
    name="use_stock_video",
    description="Download a Pexels stock video and assign it to a scene. Downloads the clip, processes it (resize/trim), and saves to the project directory.",
)
def use_stock_video(
    video_id: Annotated[str, "Pexels video ID (from search_stock_video results)"],
    project_id: Annotated[str, "The project ID"],
    scene_number: Annotated[int, "Scene index (0-based) to assign this video to"],
    quality: Annotated[str, "Video quality: hd or sd"] = "hd",
) -> str:
    """Download a stock video clip and prepare it for use in a scene.

    The downloaded clip is saved to the project's scene directory and can be
    referenced as 'video_path' (instead of 'image_path') in the compose timeline.
    When video_path is set, the scene plays the video directly instead of
    applying Ken Burns to a static image.
    """
    project_dir = PROJECTS_DIR / project_id
    if not project_dir.exists():
        return json.dumps({"error": f"Project not found: {project_id}"})

    if not _stock_engine.available:
        return json.dumps({
            "error": "Stock video unavailable — PEXELS_API_KEY not set."
        })

    scenes_dir = project_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    _progress(f"Downloading stock video {video_id} (quality: {quality})...")
    try:
        downloaded_path = _stock_engine.download_video(
            video_id=int(video_id),
            quality=quality,
            output_dir=str(scenes_dir),
        )
    except Exception as e:
        return json.dumps({"error": f"Download failed: {e}"})

    # Rename to scene convention
    ext = Path(downloaded_path).suffix
    scene_video_path = scenes_dir / f"scene_{scene_number}_stock{ext}"
    Path(downloaded_path).rename(scene_video_path)

    # Update project.json cache
    project_json = project_dir / "project.json"
    project_data = {}
    if project_json.exists():
        try:
            project_data = json.loads(project_json.read_text())
        except json.JSONDecodeError:
            pass

    cache = project_data.setdefault("asset_cache", {})
    cache[f"stock_video_scene_{scene_number}"] = {
        "path": str(scene_video_path),
        "pexels_id": str(video_id),
        "quality": quality,
        "type": "stock_video",
    }
    project_json.write_text(json.dumps(project_data, indent=2))

    file_size_mb = scene_video_path.stat().st_size / 1024 / 1024
    _progress(f"Stock video ready: scene {scene_number} ({file_size_mb:.1f} MB)")

    return json.dumps({
        "video_path": str(scene_video_path),
        "scene_number": scene_number,
        "pexels_id": str(video_id),
        "quality": quality,
        "file_size_mb": round(file_size_mb, 1),
        "note": "Use this as 'video_path' in the compose_video timeline (instead of 'image_path'). "
                "The scene will play the video clip directly instead of using Ken Burns on a static image.",
    })


# ── Voice & Audio Tools ────────────────────────────────────────────────────
@mcp.tool(
    name="generate_voiceover",
    description="Generate a voiceover audio file from text. Uses ElevenLabs (premium) if available, otherwise OpenAI TTS. Set language for non-English voiceover.",
)
def generate_voiceover(
    project_id: Annotated[str, "The project ID"],
    text: Annotated[str, "The text to convert to speech"],
    voice: Annotated[str, "Voice name or ID. OpenAI: alloy, ash, ballad, coral, echo, fable, onyx, nova, sage, shimmer. ElevenLabs: Rachel, Adam, Antoni, Elli, Sarah, or any voice_id"] = "auto",
    model: Annotated[str, "TTS model. OpenAI: tts-1, tts-1-hd. ElevenLabs: eleven_multilingual_v2, eleven_turbo_v2"] = "auto",
    speed: Annotated[float, "Speech speed multiplier (0.5-2.0). OpenAI only."] = 1.0,
    voice_backend: Annotated[str, "Force a backend: 'elevenlabs', 'openai', or 'auto' (use best available)"] = "auto",
    stability: Annotated[float, "ElevenLabs only: voice stability 0.0-1.0. Lower = more expressive. Default 0.35 (0.50 for Arabic)"] = 0.0,
    similarity_boost: Annotated[float, "ElevenLabs only: voice similarity 0.0-1.0. Default 0.75"] = 0.75,
    style: Annotated[float, "ElevenLabs only: style exaggeration 0.0-1.0. Default 0.45"] = 0.45,
    language: Annotated[str, "Language code: en, ar, es, fr, de, ja, ko, zh, hi, pt. Affects voice selection, model, and subtitle rendering."] = "en",
) -> str:
    """Generate a full voiceover from text and save to the project directory."""
    from audio_engine import LANGUAGE_STABILITY_OVERRIDES, LANGUAGE_VOICE_MAP_ELEVENLABS, LANGUAGE_VOICE_MAP_OPENAI

    try:
        engine = _get_voice_engine()
    except RuntimeError as e:
        return json.dumps({"error": str(e)})

    is_elevenlabs = isinstance(engine, ElevenLabsVoiceEngine)

    # Handle backend override
    if voice_backend == "openai" and is_elevenlabs:
        try:
            engine = OpenAIVoiceEngine()
            is_elevenlabs = False
        except RuntimeError as e:
            return json.dumps({"error": f"OpenAI backend requested but: {e}"})
    elif voice_backend == "elevenlabs" and not is_elevenlabs:
        try:
            engine = ElevenLabsVoiceEngine()
            is_elevenlabs = True
        except RuntimeError as e:
            return json.dumps({"error": f"ElevenLabs backend requested but: {e}"})

    # Set defaults based on backend and language
    if voice == "auto":
        if is_elevenlabs:
            voice = LANGUAGE_VOICE_MAP_ELEVENLABS.get(language, "Rachel")
        else:
            voice = LANGUAGE_VOICE_MAP_OPENAI.get(language, "alloy")
    if model == "auto":
        if is_elevenlabs:
            # Non-English requires multilingual model
            if language != "en":
                model = "eleven_multilingual_v2"
            else:
                model = "eleven_multilingual_v2"
        else:
            model = "tts-1"

    # For non-English ElevenLabs, force multilingual model (monolingual only supports English)
    if is_elevenlabs and language != "en" and model in ("eleven_monolingual_v1", "eleven_turbo_v2"):
        logger.info("Forcing eleven_multilingual_v2 for non-English language '%s'", language)
        model = "eleven_multilingual_v2"

    # Apply language-specific stability override if user didn't explicitly set it
    if stability == 0.0:
        stability = LANGUAGE_STABILITY_OVERRIDES.get(language, 0.35)

    # Validate model
    if is_elevenlabs:
        valid_models = ("eleven_multilingual_v2", "eleven_turbo_v2", "eleven_multilingual_v1", "eleven_monolingual_v1")
        if model not in valid_models:
            return json.dumps({"error": f"Invalid ElevenLabs model '{model}'. Use: {', '.join(valid_models)}"})
    else:
        if model not in ("tts-1", "tts-1-hd"):
            return json.dumps({"error": f"Invalid OpenAI model '{model}'. Use 'tts-1' or 'tts-1-hd'."})

    # Check cache
    cache_key = "voiceover"
    cache_parts = [text, voice, model, str(speed), language]
    if is_elevenlabs:
        cache_parts.extend([str(stability), str(similarity_boost), str(style)])
    input_hash = _asset_hash(*cache_parts)
    cached = _check_cache(project_id, cache_key, input_hash)
    if cached:
        ts_path = _project_path(project_id) / "audio" / "voiceover_timestamps.json"
        timestamps = json.loads(ts_path.read_text()) if ts_path.exists() else []
        from audio_engine import _get_wav_duration
        dur = round(_get_wav_duration(cached), 2)
        return json.dumps({
            "audio_path": cached, "duration_seconds": dur,
            "voice": voice, "model": model, "language": language,
            "backend": "elevenlabs" if is_elevenlabs else "openai",
            "word_timestamps": timestamps, "cached": True,
        })

    audio_dir = _project_path(project_id) / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_path = audio_dir / "voiceover.wav"

    backend_label = "ElevenLabs" if is_elevenlabs else "OpenAI"
    _progress(f"Generating voiceover ({backend_label}, {model}, voice: {voice}, lang: {language})...")

    if is_elevenlabs:
        result = engine.synthesize(
            text, str(output_path), voice=voice, model=model,
            speed=speed, stability=stability,
            similarity_boost=similarity_boost, style=style,
        )
    else:
        result = engine.synthesize(text, str(output_path), voice=voice, model=model, speed=speed)

    _progress(f"Voiceover generated: {result['duration_seconds']}s")

    # Get word timestamps (ElevenLabs uses its own alignment; OpenAI uses Whisper)
    timestamps = engine.get_word_timestamps(str(output_path), text, result["duration_seconds"], language=language)
    ts_path = audio_dir / "voiceover_timestamps.json"
    ts_path.write_text(json.dumps(timestamps, indent=2))

    _store_cache(project_id, cache_key, input_hash, str(output_path))

    meta = _load_project_json(project_id)
    meta["stage"] = "audio"
    meta["language"] = language
    _save_project_json(project_id, meta)

    result["word_timestamps"] = timestamps
    result["backend"] = "elevenlabs" if is_elevenlabs else "openai"
    result["language"] = language
    return json.dumps(result)


@mcp.tool(
    name="generate_scene_voiceover",
    description="Generate a voiceover for a single scene. Uses ElevenLabs (premium) if available, otherwise OpenAI TTS.",
)
def generate_scene_voiceover(
    project_id: Annotated[str, "The project ID"],
    scene_index: Annotated[int, "Scene index number"],
    text: Annotated[str, "The voiceover text for this scene"],
    voice: Annotated[str, "Voice name or ID"] = "auto",
    model: Annotated[str, "TTS model"] = "auto",
    speed: Annotated[float, "Speech speed multiplier (0.5-2.0). OpenAI only."] = 1.0,
    stability: Annotated[float, "ElevenLabs only: voice stability 0.0-1.0"] = 0.0,
    similarity_boost: Annotated[float, "ElevenLabs only: voice similarity 0.0-1.0"] = 0.75,
    style: Annotated[float, "ElevenLabs only: style exaggeration 0.0-1.0"] = 0.45,
    language: Annotated[str, "Language code: en, ar, es, fr, de, ja, ko, zh, hi, pt"] = "en",
) -> str:
    """Generate voiceover for a single scene and save to the project directory."""
    from audio_engine import LANGUAGE_STABILITY_OVERRIDES, LANGUAGE_VOICE_MAP_ELEVENLABS, LANGUAGE_VOICE_MAP_OPENAI

    try:
        engine = _get_voice_engine()
    except RuntimeError as e:
        return json.dumps({"error": str(e)})

    is_elevenlabs = isinstance(engine, ElevenLabsVoiceEngine)

    if voice == "auto":
        if is_elevenlabs:
            voice = LANGUAGE_VOICE_MAP_ELEVENLABS.get(language, "Rachel")
        else:
            voice = LANGUAGE_VOICE_MAP_OPENAI.get(language, "alloy")
    if model == "auto":
        model = "eleven_multilingual_v2" if is_elevenlabs else "tts-1"

    # Force multilingual model for non-English
    if is_elevenlabs and language != "en" and model in ("eleven_monolingual_v1", "eleven_turbo_v2"):
        model = "eleven_multilingual_v2"

    # Apply language-specific stability override
    if stability == 0.0:
        stability = LANGUAGE_STABILITY_OVERRIDES.get(language, 0.35)

    if not is_elevenlabs and model not in ("tts-1", "tts-1-hd"):
        return json.dumps({"error": f"Invalid model '{model}'. Use 'tts-1' or 'tts-1-hd'."})

    audio_dir = _project_path(project_id) / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_path = audio_dir / f"scene_{scene_index:02d}_voiceover.wav"

    if is_elevenlabs:
        result = engine.synthesize(
            text, str(output_path), voice=voice, model=model,
            speed=speed, stability=stability,
            similarity_boost=similarity_boost, style=style,
        )
    else:
        result = engine.synthesize(text, str(output_path), voice=voice, model=model, speed=speed)

    result["scene_index"] = scene_index
    result["backend"] = "elevenlabs" if is_elevenlabs else "openai"
    result["language"] = language
    return json.dumps(result)


@mcp.tool(
    name="list_voices",
    description="List all available TTS voices with descriptions. Shows ElevenLabs voices if available, otherwise OpenAI. Filter by language to see voices that support a specific language.",
)
def list_voices(
    language: Annotated[str, "Optional language code to filter voices (e.g. 'ar', 'en', 'es'). Leave empty for all voices."] = "",
) -> str:
    """List available TTS voices from the active backend, optionally filtered by language."""
    lang_filter = language if language else None

    try:
        engine = _get_voice_engine()
    except RuntimeError:
        # Fall back to static list
        openai_engine = OpenAIVoiceEngine.__new__(OpenAIVoiceEngine)
        voices = openai_engine.list_voices(language=lang_filter)
        return json.dumps([{**v, "backend": "openai"} for v in voices])

    if isinstance(engine, ElevenLabsVoiceEngine):
        voices = engine.list_voices(language=lang_filter)
        # Also include OpenAI voices if that key is available
        if os.getenv("OPENAI_API_KEY"):
            openai_engine = OpenAIVoiceEngine.__new__(OpenAIVoiceEngine)
            openai_voices = [{**v, "backend": "openai"} for v in openai_engine.list_voices(language=lang_filter)]
            return json.dumps({"active_backend": "elevenlabs", "elevenlabs": voices, "openai": openai_voices})
        return json.dumps({"active_backend": "elevenlabs", "elevenlabs": voices})
    else:
        voices = engine.list_voices(language=lang_filter)
        return json.dumps({"active_backend": "openai", "openai": [{**v, "backend": "openai"} for v in voices]})


@mcp.tool(
    name="generate_background_music",
    description="Generate background music for a video ad with a given mood and duration.",
)
def generate_background_music(
    project_id: Annotated[str, "The project ID"],
    mood: Annotated[str, "Music mood: upbeat, calm, dramatic, corporate, or playful"],
    duration_seconds: Annotated[float, "Target duration in seconds"],
) -> str:
    """Generate background music and save to the project directory."""
    # Check cache
    cache_key = "background_music"
    input_hash = _asset_hash(mood, str(duration_seconds))
    cached = _check_cache(project_id, cache_key, input_hash)
    if cached:
        from audio_engine import _get_wav_duration
        dur = round(_get_wav_duration(cached), 2)
        return json.dumps({
            "audio_path": cached, "duration_seconds": dur,
            "mood": mood, "cached": True,
        })

    audio_dir = _project_path(project_id) / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_path = audio_dir / "music.wav"

    _progress(f"Generating background music ({mood}, {duration_seconds}s)...")
    result = _music_engine.get_track(mood, duration_seconds, str(output_path))
    _progress(f"Music generated: {result.get('source', 'unknown')} source")
    _store_cache(project_id, cache_key, input_hash, str(output_path))
    return json.dumps(result)


@mcp.tool(
    name="list_project_audio",
    description="List all audio files for a project with metadata.",
)
def list_project_audio(
    project_id: Annotated[str, "The project ID"],
) -> str:
    """List all audio files in a project's audio directory."""
    audio_dir = _project_path(project_id) / "audio"
    if not audio_dir.exists():
        return json.dumps([])

    from audio_engine import _get_wav_duration

    files = []
    for f in sorted(audio_dir.iterdir()):
        if f.suffix.lower() in (".wav", ".mp3"):
            size_kb = round(f.stat().st_size / 1024, 1)
            # Determine type
            if "voiceover" in f.name:
                audio_type = "voiceover"
            elif "music" in f.name:
                audio_type = "music"
            else:
                audio_type = "other"

            try:
                duration = round(_get_wav_duration(str(f)), 2)
            except Exception:
                duration = 0.0

            files.append({
                "filename": f.name,
                "path": str(f),
                "size_kb": size_kb,
                "duration_seconds": duration,
                "type": audio_type,
            })

    return json.dumps(files)


# ── Quality Gate Tools ──────────────────────────────────────────────────────
@mcp.tool(
    name="evaluate_scene_image",
    description="Evaluate a generated scene image for quality: subject match (CLIP), composition, style consistency, technical quality, and safe-zone compliance. Call this after every generate_scene_image. Pass threshold: 7.0/10.",
)
def evaluate_scene_image(
    image_path: Annotated[str, "Path to the generated scene image"],
    scene_description: Annotated[str, "The scene description from the script"],
    platform: Annotated[str, "Target platform for safe-zone checks"] = "tiktok",
    style: Annotated[str, "Requested image style (photorealistic, cartoon, etc.)"] = "photorealistic",
) -> str:
    """Evaluate scene image quality using CLIP similarity and image analysis.

    For borderline CLIP scores (0.20-0.25), escalates to Claude Vision for
    detailed evaluation. IMPORTANT: On retry, use the ORIGINAL scene description
    plus targeted additions — do not drift from the original intent.
    """
    _progress("Evaluating scene image quality...")
    start_time = time.monotonic()
    result = _image_grader.evaluate(
        image_path=image_path,
        scene_description=scene_description,
        platform=platform,
        style=style,
    )
    elapsed = time.monotonic() - start_time

    if "error" in result:
        return json.dumps(result)

    status = "PASSED" if result["passed"] else "NEEDS IMPROVEMENT"
    _progress(f"Image evaluation: {result['overall_score']}/10 — {status} ({elapsed:.1f}s)")

    return json.dumps(result)


@mcp.tool(
    name="evaluate_voiceover",
    description="Evaluate voiceover quality: transcription accuracy, pacing, duration fit, silence ratio, and scene alignment. Language-aware: pass language code for correct WPM targets (e.g. Arabic ~100-140 WPM vs English ~130-170) and Arabic text normalization. Call this after every generate_voiceover to verify quality. Pass threshold: 7.5/10.",
)
def evaluate_voiceover(
    audio_path: Annotated[str, "Path to the generated voiceover audio file"],
    expected_text: Annotated[str, "The script text that should have been spoken"],
    expected_duration: Annotated[float, "Target voiceover duration in seconds"],
    scene_durations_json: Annotated[str, "JSON array of per-scene durations in seconds"],
    tone: Annotated[str, "Intended emotional tone of the voiceover"] = "",
    language: Annotated[str, "Language code (e.g. 'en', 'ar', 'es'). Affects WPM targets, transcription normalization, and Whisper language hint"] = "en",
) -> str:
    """Evaluate voiceover quality using transcription and audio analysis.

    Returns scores for transcription accuracy, pacing, duration fit, silence
    quality, and scene alignment. If overall_score < 7.5, provides specific
    suggestions (e.g., shorten text for overflowing scenes).

    Language-aware: Arabic/RTL text is normalized before comparison, and
    WPM targets are adjusted per language.
    """
    try:
        scene_durations = json.loads(scene_durations_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid scene_durations JSON: {e}"})

    _progress("Evaluating voiceover quality...")
    start_time = time.monotonic()
    result = _voiceover_grader.evaluate(
        audio_path=audio_path,
        expected_text=expected_text,
        expected_duration=expected_duration,
        scene_durations=scene_durations,
        tone=tone,
        language=language,
    )
    elapsed = time.monotonic() - start_time

    if "error" in result:
        return json.dumps(result)

    status = "PASSED" if result["passed"] else "NEEDS IMPROVEMENT"
    _progress(f"Voiceover evaluation: {result['overall_score']}/10 — {status} ({elapsed:.1f}s)")

    return json.dumps(result)


@mcp.tool(
    name="evaluate_composition",
    description="Evaluate final video composition quality: duration accuracy, audio completeness, audio balance, technical specs, and subtitle presence. Call this after compose_video. Pass threshold: 7.5/10.",
)
def evaluate_composition(
    video_path: Annotated[str, "Path to the composed video file"],
    script_json: Annotated[str, "JSON string of the script with scenes"],
    target_duration: Annotated[float, "Expected video duration in seconds"],
    has_subtitles: Annotated[bool, "Whether subtitles are expected in the video"] = False,
    expected_audio_tracks: Annotated[int, "Number of expected audio tracks (1=voiceover only, 2=voiceover+music)"] = 2,
    platform: Annotated[str, "Target platform for resolution/framerate validation"] = "tiktok",
) -> str:
    """Evaluate composed video quality using ffprobe and audio analysis.

    Returns scores for duration accuracy, audio completeness, audio balance,
    technical specs, and subtitle quality. If overall_score < 7.5, provides
    specific suggestions for re-composition.
    """
    try:
        script = json.loads(script_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid script JSON: {e}"})

    _progress("Evaluating video composition quality...")
    start_time = time.monotonic()
    result = _composition_grader.evaluate(
        video_path=video_path,
        script=script,
        target_duration=target_duration,
        has_subtitles=has_subtitles,
        expected_audio_tracks=expected_audio_tracks,
        platform=platform,
    )
    elapsed = time.monotonic() - start_time

    if "error" in result:
        return json.dumps(result)

    status = "PASSED" if result["passed"] else "NEEDS IMPROVEMENT"
    _progress(f"Composition evaluation: {result['overall_score']}/10 — {status} ({elapsed:.1f}s)")

    return json.dumps(result)


@mcp.tool(
    name="evaluate_background_music",
    description="Evaluate background music quality: duration coverage, tempo match, loop quality, and mix compatibility. Call this after generate_background_music. Pass threshold: 7.0/10. NOTE: Mood is NOT auto-classified — present music to user for mood confirmation.",
)
def evaluate_background_music(
    audio_path: Annotated[str, "Path to the background music audio file"],
    requested_mood: Annotated[str, "The mood that was requested (e.g., upbeat, calm, dramatic)"] = "",
    requested_tempo: Annotated[str, "Requested tempo: slow, medium, or fast"] = "medium",
    target_duration: Annotated[float, "Target ad duration in seconds"] = 15.0,
    has_voiceover: Annotated[bool, "Whether the ad has voiceover (affects loudness check)"] = True,
) -> str:
    """Evaluate background music quality using librosa and pydub.

    Returns scores for duration coverage, tempo match, loop quality, and mix
    compatibility. IMPORTANT: Mood classification is NOT automated. When results
    come back, present the music to the user and ask them to confirm the mood.
    """
    _progress("Evaluating background music quality...")
    start_time = time.monotonic()
    result = _music_grader.evaluate(
        audio_path=audio_path,
        requested_mood=requested_mood,
        requested_tempo=requested_tempo,
        target_duration=target_duration,
        has_voiceover=has_voiceover,
    )
    elapsed = time.monotonic() - start_time

    if "error" in result:
        return json.dumps(result)

    status = "PASSED" if result["passed"] else "NEEDS IMPROVEMENT"
    _progress(f"Music evaluation: {result['overall_score']}/10 — {status} ({elapsed:.1f}s)")

    return json.dumps(result)


@mcp.tool(
    name="evaluate_asset_consistency",
    description="Evaluate cross-asset consistency: visual coherence across scene images, music-visual fit, and pacing alignment. Call this AFTER all individual assets pass their gates but BEFORE compose_video. Pass threshold: 6.5/10 (lenient — results should be presented to user).",
)
def evaluate_asset_consistency(
    image_paths_json: Annotated[str, "JSON array of paths to all scene images"],
    voiceover_path: Annotated[str, "Path to the voiceover audio file"],
    music_path: Annotated[str, "Path to the background music file"],
    script_json: Annotated[str, "JSON string of the full script with scenes"],
    platform: Annotated[str, "Target platform"] = "tiktok",
) -> str:
    """Evaluate cross-asset consistency: visual coherence, pacing alignment,
    and music-visual fit.

    If consistency fails, the tool identifies outlier asset(s) and suggests
    regenerating only those, keeping consistent ones. Every failure should offer
    3 options: (1) regenerate outliers, (2) accept anyway, (3) import replacements.
    """
    try:
        image_paths = json.loads(image_paths_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid image_paths JSON: {e}"})

    try:
        script = json.loads(script_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid script JSON: {e}"})

    _progress("Evaluating cross-asset consistency...")
    start_time = time.monotonic()
    result = _consistency_grader.evaluate(
        image_paths=image_paths,
        voiceover_path=voiceover_path,
        music_path=music_path,
        script=script,
        platform=platform,
    )
    elapsed = time.monotonic() - start_time

    if "error" in result:
        return json.dumps(result)

    status = "PASSED" if result["passed"] else "NEEDS REVIEW"
    _progress(f"Consistency evaluation: {result['overall_score']}/10 — {status} ({elapsed:.1f}s)")

    return json.dumps(result)


# ── Video Composition & Export Tools ────────────────────────────────────────
@mcp.tool(
    name="compose_video",
    description="Compose a final video from scene images/videos and voiceover with optional background music. Each scene uses image_path (static image with Ken Burns) OR video_path (stock video clip) plus duration, transition_in, transition_duration, and optional text_overlay. Set language for RTL text overlays.",
)
def compose_video(
    project_id: Annotated[str, "The project ID"],
    timeline_json: Annotated[str, "JSON string of timeline array. Each scene dict must have 'image_path' OR 'video_path', plus 'duration', 'transition_in', 'transition_duration', and optional 'text_overlay'. Scenes with video_path play the clip directly; scenes with image_path get Ken Burns effect."],
    voiceover_path: Annotated[str, "Path to the voiceover audio file"],
    music_path: Annotated[str, "Path to background music file (optional)"] = "",
    music_volume: Annotated[float, "Background music volume (0.0-1.0)"] = 0.3,
    aspect_ratio: Annotated[str, "Target aspect ratio: 9:16, 1:1, or 16:9"] = "9:16",
    fps: Annotated[int, "Frames per second"] = 30,
    ken_burns_style: Annotated[str, "Ken Burns camera motion: zoom_in, zoom_out, pan_left, pan_right, diagonal, or random (varies per scene)"] = "random",
    duck_music: Annotated[bool, "Automatically reduce music volume during voiceover segments"] = True,
    language: Annotated[str, "Language code for text overlays (affects font selection and RTL rendering): en, ar, es, fr, de, ja, ko, zh, hi, pt"] = "en",
) -> str:
    """Compose scene images with audio into a final video.

    Updates project stage to 'composed'.
    """
    project_dir = _project_path(project_id)
    if not project_dir.exists():
        return json.dumps({"error": f"Project '{project_id}' not found."})

    try:
        timeline = json.loads(timeline_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid timeline JSON: {e}"})

    output_path = str(project_dir / "video" / "composed.mp4")
    _progress(f"Composing video ({len(timeline)} scenes, {aspect_ratio}, lang: {language})...")
    start_time = time.monotonic()
    try:
        result = _video_composer.compose(
            timeline=timeline,
            voiceover_path=voiceover_path,
            music_path=music_path if music_path else None,
            music_volume=music_volume,
            aspect_ratio=aspect_ratio,
            fps=fps,
            output_path=output_path,
            ken_burns_style=ken_burns_style,
            duck_music=duck_music,
            language=language,
        )
    except Exception as e:
        logger.error("Video composition failed: %s", e)
        return json.dumps({"error": f"Video composition failed: {e}"})
    elapsed = time.monotonic() - start_time
    _progress(f"Video composed in {elapsed:.1f}s")

    # Update project stage
    meta = _load_project_json(project_id)
    meta["stage"] = "composed"
    meta["language"] = language
    _save_project_json(project_id, meta)

    return json.dumps(result)


@mcp.tool(
    name="add_subtitles",
    description="Add subtitles to a video using word timestamps from voiceover generation. Set language for RTL support and correct font rendering.",
)
def add_subtitles(
    video_path: Annotated[str, "Path to the input video file"],
    timestamps_json: Annotated[str, "JSON string of word timestamps array from voiceover"],
    style_json: Annotated[str, "JSON string of subtitle style (font_size, color, bg_color, position) — optional"] = "",
    mode: Annotated[str, "Subtitle mode: 'word-highlight' or 'sentence'"] = "sentence",
    language: Annotated[str, "Language code for font selection and RTL rendering: en, ar, es, fr, de, ja, ko, zh, hi, pt"] = "en",
) -> str:
    """Add subtitles to a video. Saves result alongside the input video as subtitled.mp4."""
    try:
        timestamps = json.loads(timestamps_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid timestamps JSON: {e}"})

    style = None
    if style_json:
        try:
            style = json.loads(style_json)
        except json.JSONDecodeError:
            pass

    video_dir = str(Path(video_path).parent)
    output_path = str(Path(video_dir) / "subtitled.mp4")

    _progress(f"Adding subtitles ({mode} mode, lang: {language})...")
    result = _video_composer.add_subtitles(
        video_path=video_path,
        word_timestamps=timestamps,
        output_path=output_path,
        style=style,
        mode=mode,
        language=language,
    )
    _progress("Subtitles added")
    return json.dumps(result)


@mcp.tool(
    name="add_watermark",
    description="Overlay a watermark image on a video.",
)
def add_watermark(
    video_path: Annotated[str, "Path to the input video file"],
    watermark_image_path: Annotated[str, "Path to the watermark image file"],
    position: Annotated[str, "Watermark position: top_left, top_right, bottom_left, bottom_right, center"] = "bottom_right",
    opacity: Annotated[float, "Watermark opacity (0.0-1.0)"] = 0.5,
) -> str:
    """Add a watermark to a video. Saves result alongside the input video as watermarked.mp4."""
    video_dir = str(Path(video_path).parent)
    output_path = str(Path(video_dir) / "watermarked.mp4")

    result = _video_composer.add_watermark(
        video_path=video_path,
        watermark_image_path=watermark_image_path,
        position=position,
        opacity=opacity,
        output_path=output_path,
    )
    return json.dumps(result)


@mcp.tool(
    name="export_video",
    description="Export a video optimized for a specific social media platform (or all platforms).",
)
def export_video(
    video_path: Annotated[str, "Path to the source video file"],
    platform: Annotated[str, "Target platform: tiktok, instagram_reel, instagram_feed, instagram_story, youtube, or 'all'"],
    quality: Annotated[str, "Quality preset: draft, standard, or high"] = "standard",
    title: Annotated[str, "Video title for metadata embedding"] = "",
    description: Annotated[str, "Video description for metadata"] = "",
    hashtags: Annotated[str, "Comma-separated hashtags for companion metadata file"] = "",
    caption: Annotated[str, "Ready-to-paste social media caption"] = "",
) -> str:
    """Export video for a platform with correct resolution, codec, and bitrate.

    Generates a companion .meta.json file alongside each export with title,
    description, hashtags, caption, and platform info. Saves to project exports/ directory.
    """
    # Determine output directory and project_id from video path
    video_p = Path(video_path)
    project_id = None
    if "projects" in video_p.parts:
        idx = video_p.parts.index("projects")
        if idx + 1 < len(video_p.parts):
            project_id = video_p.parts[idx + 1]
            output_dir = str(_project_path(project_id) / "exports")
            try:
                meta = _load_project_json(project_id)
                meta["stage"] = "exported"
                _save_project_json(project_id, meta)
            except Exception:
                pass
        else:
            output_dir = str(video_p.parent / "exports")
    else:
        output_dir = str(video_p.parent / "exports")

    _progress(f"Exporting video for {platform} ({quality} quality)...")
    start_time = time.monotonic()
    if platform == "all":
        results = _video_exporter.export_all(video_path, output_dir, quality)
        elapsed = time.monotonic() - start_time
        _progress(f"Export complete in {elapsed:.1f}s")
        # Write metadata for each platform export
        for r in results:
            if "error" not in r:
                _write_export_metadata(r, title, description, hashtags, caption)
        return json.dumps(results)
    else:
        result = _video_exporter.export(video_path, platform, output_dir, quality)
        elapsed = time.monotonic() - start_time
        _progress(f"Export complete in {elapsed:.1f}s")
        _write_export_metadata(result, title, description, hashtags, caption)
        return json.dumps(result)


def _write_export_metadata(
    export_result: dict, title: str, description: str, hashtags: str, caption: str,
) -> None:
    """Write a companion .meta.json file alongside an exported video."""
    export_path = export_result.get("path", "")
    if not export_path:
        return
    meta_path = Path(export_path).with_suffix(".meta.json")
    hashtag_list = [h.strip() for h in hashtags.split(",") if h.strip()] if hashtags else []
    meta = {
        "title": title,
        "description": description,
        "hashtags": hashtag_list,
        "caption": caption,
        "platform": export_result.get("platform", ""),
        "duration": export_result.get("duration_seconds", 0),
        "resolution": export_result.get("resolution", ""),
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2))


@mcp.tool(
    name="export_captions",
    description="Export captions/subtitles as an SRT or VTT file from voiceover word timestamps.",
)
def export_captions(
    project_id: Annotated[str, "The project ID"],
    format: Annotated[str, "Caption format: 'srt' or 'vtt'"] = "srt",
    style: Annotated[str, "Grouping style: 'word' (one word per line) or 'sentence' (grouped phrases)"] = "sentence",
) -> str:
    """Export captions as SRT or VTT from the project's voiceover timestamps."""
    if format not in ("srt", "vtt"):
        return json.dumps({"error": f"Invalid format '{format}'. Use 'srt' or 'vtt'."})

    ts_path = _project_path(project_id) / "audio" / "voiceover_timestamps.json"
    if not ts_path.exists():
        return json.dumps({"error": "No voiceover timestamps found. Generate a voiceover first."})

    try:
        timestamps = json.loads(ts_path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        return json.dumps({"error": f"Failed to read timestamps: {e}"})

    if not timestamps:
        return json.dumps({"error": "Timestamps file is empty."})

    # Group words into chunks for sentence mode
    if style == "sentence":
        chunks = []
        current: list[dict] = []
        for ts in timestamps:
            current.append(ts)
            if len(current) >= 6:
                chunks.append(current)
                current = []
        if current:
            chunks.append(current)
    else:
        chunks = [[ts] for ts in timestamps]

    exports_dir = _project_path(project_id) / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    out_path = exports_dir / f"captions.{format}"

    lines = []
    if format == "vtt":
        lines.append("WEBVTT")
        lines.append("")

    for i, chunk in enumerate(chunks):
        text = " ".join(w["word"] for w in chunk)
        start = chunk[0]["start"]
        end = chunk[-1]["end"]

        if format == "srt":
            lines.append(str(i + 1))
            lines.append(f"{_format_srt_time(start)} --> {_format_srt_time(end)}")
            lines.append(text)
            lines.append("")
        else:  # vtt
            lines.append(f"{_format_vtt_time(start)} --> {_format_vtt_time(end)}")
            lines.append(text)
            lines.append("")

    out_path.write_text("\n".join(lines))

    return json.dumps({
        "captions_path": str(out_path),
        "format": format,
        "style": style,
        "num_cues": len(chunks),
    })


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_vtt_time(seconds: float) -> str:
    """Format seconds as VTT timestamp: HH:MM:SS.mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


@mcp.tool(
    name="get_thumbnail",
    description="Extract a single frame from a video at a given timestamp as a PNG thumbnail.",
)
def get_thumbnail(
    video_path: Annotated[str, "Path to the video file"],
    timestamp_seconds: Annotated[float, "Time in seconds to extract the frame"],
) -> str:
    """Extract a thumbnail from a video at the specified timestamp."""
    video_p = Path(video_path)
    # Build output path
    ts_tag = f"{timestamp_seconds:.1f}".replace(".", "_")
    output_path = str(video_p.parent / f"thumbnail_{ts_tag}.png")

    result = _video_exporter.get_thumbnail(video_path, timestamp_seconds, output_path)
    return json.dumps(result)


# ── Brand Profile Tools ──────────────────────────────────────────────────────
@mcp.tool(
    name="save_brand_profile",
    description="Create or update a brand profile with tone, style preferences, forbidden phrases, and more.",
)
def save_brand_profile(
    brand_name: Annotated[str, "The brand name"],
    tone: Annotated[str, "Brand tone (e.g., professional, playful, bold, luxurious)"] = "",
    forbidden_phrases: Annotated[str, "JSON array of phrases to avoid (e.g., '[\"cheap\", \"discount\"]')"] = "[]",
    color_palette: Annotated[str, "JSON array of hex colors (e.g., '[\"#FF5733\", \"#1A1A2E\"]')"] = "[]",
    logo_path: Annotated[str, "Path to brand logo image (optional)"] = "",
    preferred_voice: Annotated[str, "Preferred OpenAI TTS voice (optional)"] = "",
    preferred_style: Annotated[str, "Preferred image style preset (optional)"] = "",
    target_demographics: Annotated[str, "Target audience description (optional)"] = "",
    preferred_templates: Annotated[str, "JSON array of preferred ad template names (optional)"] = "[]",
    forbidden_templates: Annotated[str, "JSON array of ad templates to avoid (optional)"] = "[]",
) -> str:
    """Save a brand profile for consistent ad creation across projects."""
    try:
        forbidden_list = json.loads(forbidden_phrases)
    except json.JSONDecodeError:
        forbidden_list = []
    try:
        colors = json.loads(color_palette)
    except json.JSONDecodeError:
        colors = []
    try:
        pref_templates = json.loads(preferred_templates)
    except json.JSONDecodeError:
        pref_templates = []
    try:
        forb_templates = json.loads(forbidden_templates)
    except json.JSONDecodeError:
        forb_templates = []

    profile = {
        "brand_name": brand_name,
        "tone": tone,
        "forbidden_phrases": forbidden_list,
        "color_palette": colors,
        "logo_path": logo_path,
        "preferred_voice": preferred_voice,
        "preferred_style": preferred_style,
        "target_demographics": target_demographics,
        "preferred_templates": pref_templates,
        "forbidden_templates": forb_templates,
    }
    result = _brand_manager.save_profile(profile)
    return json.dumps(result)


@mcp.tool(
    name="load_brand_profile",
    description="Load a brand profile by name. Sets it as the active brand for the session.",
)
def load_brand_profile(
    brand_name: Annotated[str, "The brand name to load"],
) -> str:
    """Load a brand profile and set it as the active brand."""
    global _active_brand_profile
    result = _brand_manager.load_profile(brand_name)
    if "error" not in result:
        _active_brand_profile = result
    return json.dumps(result)


@mcp.tool(
    name="list_brand_profiles",
    description="List all saved brand profiles.",
)
def list_brand_profiles() -> str:
    """List all available brand profiles."""
    profiles = _brand_manager.list_profiles()
    return json.dumps(profiles)


@mcp.tool(
    name="delete_brand_profile",
    description="Delete a brand profile by name.",
)
def delete_brand_profile(
    brand_name: Annotated[str, "The brand name to delete"],
) -> str:
    """Delete a brand profile."""
    global _active_brand_profile
    result = _brand_manager.delete_profile(brand_name)
    if "error" not in result and _active_brand_profile and _active_brand_profile.get("brand_name") == brand_name:
        _active_brand_profile = None
    return json.dumps(result)


# ── Asset Import Tools ────────────────────────────────────────────────────────
_SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
_SUPPORTED_AUDIO_FORMATS = {".mp3", ".wav", ".ogg", ".m4a", ".flac", ".aac"}
_SUPPORTED_VIDEO_FORMATS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
_LARGE_FILE_THRESHOLD = 100 * 1024 * 1024  # 100 MB


def _check_ffmpeg() -> bool:
    """Check if ffmpeg is available."""
    return shutil.which("ffmpeg") is not None


def _get_media_info(file_path: str) -> dict:
    """Get media file info using ffprobe."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", file_path],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
    except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError):
        pass
    return {}


@mcp.tool(
    name="import_image",
    description="Import a user-provided image into a project scene. Validates format, resizes/crops to platform resolution, converts to PNG, and strips EXIF metadata.",
)
def import_image(
    project_id: Annotated[str, "The project ID"],
    source_path: Annotated[str, "Path to the source image file"],
    scene_number: Annotated[int, "Scene number to assign this image to"],
    crop_mode: Annotated[str, "How to fit the image: 'fit' (letterbox), 'fill' (crop to cover), or 'stretch'"] = "fit",
) -> str:
    """Import an external image into a project, converting and resizing for the target platform."""
    from PIL import Image

    src = Path(source_path)
    if not src.exists():
        return json.dumps({"error": f"File not found: {source_path}"})

    ext = src.suffix.lower()
    if ext not in _SUPPORTED_IMAGE_FORMATS:
        return json.dumps({"error": f"Unsupported format {ext} — supported: {', '.join(sorted(_SUPPORTED_IMAGE_FORMATS))}"})

    if crop_mode not in ("fit", "fill", "stretch"):
        return json.dumps({"error": f"Invalid crop_mode '{crop_mode}'. Use 'fit', 'fill', or 'stretch'."})

    file_size = src.stat().st_size
    if file_size > _LARGE_FILE_THRESHOLD:
        _progress(f"Large file detected ({file_size / 1024 / 1024:.0f}MB). Processing may take a moment...")

    # Determine target resolution from project metadata
    meta = _load_project_json(project_id)
    plat = meta.get("platform", "tiktok")
    platforms = json.loads(platforms_config())
    plat_info = platforms.get(plat, platforms["tiktok"])
    target_w, target_h = [int(x) for x in plat_info["resolution"].split("x")]

    _progress(f"Importing image for scene {scene_number} ({target_w}x{target_h}, {crop_mode})...")

    img = Image.open(src)
    # Strip EXIF by re-creating without metadata
    img_data = list(img.getdata())
    clean_img = Image.new(img.mode, img.size)
    clean_img.putdata(img_data)
    img.close()
    img = clean_img

    # Convert to RGB if needed (handles RGBA, palette, etc.)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")

    orig_w, orig_h = img.size

    if crop_mode == "stretch":
        img = img.resize((target_w, target_h), Image.LANCZOS)
    elif crop_mode == "fill":
        # Scale up to cover target, then center-crop
        scale = max(target_w / orig_w, target_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        img = img.crop((left, top, left + target_w, top + target_h))
    else:  # fit — letterbox
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        canvas.paste(img, (paste_x, paste_y))
        img = canvas

    # Save to project images dir
    images_dir = _project_path(project_id) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    out_path = images_dir / f"scene_{scene_number:02d}.png"
    img.save(str(out_path), "PNG")
    img.close()

    # Cache with imported flag
    cache_key = f"scene_image_{scene_number}"
    input_hash = _asset_hash("imported", source_path, crop_mode, str(target_w), str(target_h))
    meta = _load_project_json(project_id)
    if "asset_cache" not in meta:
        meta["asset_cache"] = {}
    meta["asset_cache"][cache_key] = {"hash": input_hash, "path": str(out_path), "imported": True}
    _save_project_json(project_id, meta)

    _progress(f"Image imported: {out_path.name}")
    return json.dumps({
        "image_path": str(out_path),
        "original": f"{orig_w}x{orig_h}",
        "resolution": f"{target_w}x{target_h}",
        "crop_mode": crop_mode,
        "scene_number": scene_number,
        "imported": True,
    })


@mcp.tool(
    name="import_audio",
    description="Import a user-provided audio file into a project. Validates format, transcodes to WAV, and normalizes loudness.",
)
def import_audio(
    project_id: Annotated[str, "The project ID"],
    source_path: Annotated[str, "Path to the source audio file"],
    audio_type: Annotated[str, "Audio type: 'voiceover' or 'music'"] = "voiceover",
) -> str:
    """Import an external audio file into a project, transcoding and normalizing."""
    if not _check_ffmpeg():
        return json.dumps({"error": "FFmpeg required for audio import. Install with: brew install ffmpeg"})

    src = Path(source_path)
    if not src.exists():
        return json.dumps({"error": f"File not found: {source_path}"})

    ext = src.suffix.lower()
    if ext not in _SUPPORTED_AUDIO_FORMATS:
        return json.dumps({"error": f"Unsupported format {ext} — supported: {', '.join(sorted(_SUPPORTED_AUDIO_FORMATS))}"})

    if audio_type not in ("voiceover", "music"):
        return json.dumps({"error": f"Invalid audio_type '{audio_type}'. Use 'voiceover' or 'music'."})

    file_size = src.stat().st_size
    if file_size > _LARGE_FILE_THRESHOLD:
        _progress(f"Large file detected ({file_size / 1024 / 1024:.0f}MB). Processing may take a moment...")

    _progress(f"Importing {audio_type} audio...")

    audio_dir = _project_path(project_id) / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    if audio_type == "voiceover":
        out_filename = "voiceover.wav"
        target_lufs = "-16"
    else:
        out_filename = "music.wav"
        target_lufs = "-23"

    out_path = audio_dir / out_filename

    # Transcode to WAV and normalize loudness using ffmpeg loudnorm
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src),
                "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
                "-ar", "44100", "-ac", "1",
                str(out_path),
            ],
            capture_output=True, text=True, timeout=120,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        return json.dumps({"error": f"Audio conversion failed: {e.stderr[:500]}"})
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Audio conversion timed out (>120s)."})

    # Get duration of processed file
    info = _get_media_info(str(out_path))
    duration = 0.0
    if info.get("format"):
        duration = round(float(info["format"].get("duration", 0)), 2)

    # Warn if voiceover is long
    warning = None
    if audio_type == "voiceover":
        meta = _load_project_json(project_id)
        script_data = meta.get("script")
        if script_data and isinstance(script_data, dict):
            total_dur = sum(s.get("duration", 0) for s in script_data.get("scenes", []))
            if total_dur > 0 and duration > total_dur:
                warning = f"Voiceover ({duration}s) exceeds total script duration ({total_dur}s)."

    # Cache with imported flag
    cache_key = audio_type if audio_type == "voiceover" else "background_music"
    input_hash = _asset_hash("imported", source_path, audio_type)
    meta = _load_project_json(project_id)
    if "asset_cache" not in meta:
        meta["asset_cache"] = {}
    meta["asset_cache"][cache_key] = {"hash": input_hash, "path": str(out_path), "imported": True}
    _save_project_json(project_id, meta)

    _progress(f"Audio imported: {out_filename} ({duration}s)")
    result = {
        "audio_path": str(out_path),
        "duration_seconds": duration,
        "audio_type": audio_type,
        "target_lufs": target_lufs,
        "imported": True,
    }
    if warning:
        result["warning"] = warning
    return json.dumps(result)


@mcp.tool(
    name="import_video_clip",
    description="Import a user-provided video clip into a project scene. Validates format, transcodes to MP4 (H.264), resizes to platform resolution, and converts to 30fps.",
)
def import_video_clip(
    project_id: Annotated[str, "The project ID"],
    source_path: Annotated[str, "Path to the source video file"],
    scene_number: Annotated[int, "Scene number to assign this clip to"],
    trim_start: Annotated[float, "Start time in seconds for trimming (optional)"] = 0.0,
    trim_end: Annotated[float, "End time in seconds for trimming (0 = no trim)"] = 0.0,
) -> str:
    """Import an external video clip into a project, transcoding and resizing for the target platform."""
    if not _check_ffmpeg():
        return json.dumps({"error": "FFmpeg required for video import. Install with: brew install ffmpeg"})

    src = Path(source_path)
    if not src.exists():
        return json.dumps({"error": f"File not found: {source_path}"})

    ext = src.suffix.lower()
    if ext not in _SUPPORTED_VIDEO_FORMATS:
        return json.dumps({"error": f"Unsupported format {ext} — supported: {', '.join(sorted(_SUPPORTED_VIDEO_FORMATS))}"})

    file_size = src.stat().st_size
    if file_size > _LARGE_FILE_THRESHOLD:
        _progress(f"Large file detected ({file_size / 1024 / 1024:.0f}MB). Processing may take a moment...")

    # Determine target resolution from project metadata
    meta = _load_project_json(project_id)
    plat = meta.get("platform", "tiktok")
    platforms = json.loads(platforms_config())
    plat_info = platforms.get(plat, platforms["tiktok"])
    target_w, target_h = [int(x) for x in plat_info["resolution"].split("x")]

    _progress(f"Importing video clip for scene {scene_number} ({target_w}x{target_h})...")
    start_time = time.monotonic()

    clips_dir = _project_path(project_id) / "video" / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    out_path = clips_dir / f"scene_{scene_number:02d}.mp4"

    # Build ffmpeg command
    cmd = ["ffmpeg", "-y"]
    if trim_start > 0:
        cmd += ["-ss", str(trim_start)]
    cmd += ["-i", str(src)]
    if trim_end > 0:
        cmd += ["-to", str(trim_end - trim_start)]
    cmd += [
        "-vf", f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-r", "30",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(out_path),
    ]

    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=True)
    except subprocess.CalledProcessError as e:
        return json.dumps({"error": f"Video conversion failed: {e.stderr[:500]}"})
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Video conversion timed out (>5min)."})

    elapsed = time.monotonic() - start_time

    # Get output info
    info = _get_media_info(str(out_path))
    duration = 0.0
    out_w, out_h, fps = target_w, target_h, 30
    if info.get("format"):
        duration = round(float(info["format"].get("duration", 0)), 2)
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video":
            out_w = stream.get("width", target_w)
            out_h = stream.get("height", target_h)
            break

    # Cache with imported flag
    cache_key = f"scene_clip_{scene_number}"
    input_hash = _asset_hash("imported", source_path, str(trim_start), str(trim_end))
    meta = _load_project_json(project_id)
    if "asset_cache" not in meta:
        meta["asset_cache"] = {}
    meta["asset_cache"][cache_key] = {"hash": input_hash, "path": str(out_path), "imported": True}
    _save_project_json(project_id, meta)

    _progress(f"Video clip imported in {elapsed:.1f}s: {out_path.name}")
    return json.dumps({
        "clip_path": str(out_path),
        "duration_seconds": duration,
        "resolution": f"{out_w}x{out_h}",
        "fps": fps,
        "scene_number": scene_number,
        "imported": True,
    })


# ── Resources ───────────────────────────────────────────────────────────────
@mcp.resource("info://server")
def server_info() -> str:
    """Return server version and description."""
    return "AdVideo MCP Server v1.0.0 — Social media video ad creation pipeline powered by Claude."


@mcp.resource("config://platforms")
def platforms_config() -> str:
    """Return platform specifications for video ads."""
    return json.dumps({
        "tiktok": {
            "aspect_ratio": "9:16",
            "resolution": "1080x1920",
            "max_duration": 60,
            "codec": "h264",
            "format": "mp4",
        },
        "instagram_reel": {
            "aspect_ratio": "9:16",
            "resolution": "1080x1920",
            "max_duration": 90,
            "codec": "h264",
            "format": "mp4",
        },
        "instagram_feed": {
            "aspect_ratio": "1:1",
            "resolution": "1080x1080",
            "max_duration": 60,
            "codec": "h264",
            "format": "mp4",
        },
        "youtube": {
            "aspect_ratio": "16:9",
            "resolution": "1920x1080",
            "max_duration": 30,
            "codec": "h264",
            "format": "mp4",
        },
    })


@mcp.resource("config://image-styles")
def image_styles_config() -> str:
    """Return image style presets with Stable Diffusion prompt modifiers."""
    return json.dumps({
        "photorealistic": {
            "modifier": "photorealistic, 8k uhd, DSLR, high quality, film grain",
            "negative": "cartoon, drawing, anime, illustration",
        },
        "cartoon": {
            "modifier": "cartoon style, vibrant colors, bold outlines, cel shaded",
            "negative": "photorealistic, photograph, 3d render",
        },
        "flat-design": {
            "modifier": "flat design, minimal, vector art, clean shapes, solid colors",
            "negative": "3d, photorealistic, detailed texture",
        },
        "watercolor": {
            "modifier": "watercolor painting, soft edges, artistic, paper texture",
            "negative": "digital, sharp edges, photograph",
        },
    })


@mcp.resource("config://transitions")
def transitions_config() -> str:
    """Return available video transition types and Ken Burns camera motion styles."""
    return json.dumps({
        "transitions": {
            "cut": {"description": "Instant switch", "default_duration": 0},
            "crossfade": {"description": "Smooth blend", "default_duration": 0.5},
            "slide_left": {"description": "New scene slides in from right to left", "default_duration": 0.5},
            "slide_right": {"description": "New scene slides in from left to right", "default_duration": 0.5},
            "zoom_in": {"description": "New scene zooms in from small/centered to full frame", "default_duration": 0.5},
            "fade_black": {"description": "Fade to black then in", "default_duration": 0.8},
        },
        "ken_burns_styles": {
            "zoom_in": "Subtle zoom in from center (1.0x → 1.05x)",
            "zoom_out": "Subtle zoom out from center (1.05x → 1.0x)",
            "pan_left": "Slow pan from right to left",
            "pan_right": "Slow pan from left to right",
            "diagonal": "Gentle drift from top-left to bottom-right",
            "random": "Automatically cycles through styles per scene (default)",
        },
    })


@mcp.resource("config://grading-rubric")
def grading_rubric_config() -> str:
    """Return the marketing effectiveness grading rubric."""
    return json.dumps({
        "criteria": [
            {
                "name": "hook_strength",
                "weight": 0.25,
                "description": "Does the first 2 seconds grab attention? Would you stop scrolling?",
            },
            {
                "name": "emotional_appeal",
                "weight": 0.20,
                "description": "Does it trigger desire, curiosity, FOMO, joy, or urgency?",
            },
            {
                "name": "cta_clarity",
                "weight": 0.20,
                "description": "Is the call-to-action specific, urgent, and easy to follow?",
            },
            {
                "name": "audience_targeting",
                "weight": 0.15,
                "description": "Does tone/language/references match the target demographic?",
            },
            {
                "name": "pacing_flow",
                "weight": 0.10,
                "description": "Does each scene transition naturally? Is timing tight for the duration?",
            },
            {
                "name": "memorability",
                "weight": 0.10,
                "description": "Is there a unique angle, phrase, or visual concept that sticks?",
            },
        ],
        "threshold": 8.0,
        "max_iterations": 3,
    })


@mcp.resource("config://image-models")
def image_models_config() -> str:
    """Return available image generation models and download info."""
    return json.dumps({
        "default": "stabilityai/stable-diffusion-xl-base-1.0",
        "alternatives": [
            "stabilityai/stable-diffusion-xl-base-1.0",
            "runwayml/stable-diffusion-v1-5",
        ],
        "note": "First generation will download the model (~6.5GB). Subsequent runs use the cached model.",
    })


@mcp.resource("config://voices")
def voices_config() -> str:
    """Return available TTS voices with descriptions and recommendations."""
    openai_config = {
        "provider": "OpenAI TTS",
        "models": {
            "tts-1": "Fast, good quality",
            "tts-1-hd": "Highest quality, slightly slower",
        },
        "voices": OpenAIVoiceEngine.VOICES,
        "recommendations": {
            "energetic_ad": ["nova", "shimmer", "alloy"],
            "professional_ad": ["onyx", "sage", "echo"],
            "friendly_ad": ["coral", "fable", "nova"],
            "serious_ad": ["onyx", "echo", "sage"],
        },
    }

    elevenlabs_config = None
    if os.getenv("ELEVENLABS_API_KEY"):
        elevenlabs_config = {
            "provider": "ElevenLabs (premium)",
            "models": {
                "eleven_multilingual_v2": "Most natural, multilingual, recommended",
                "eleven_turbo_v2": "Low latency, English-optimized",
            },
            "recommended_voices": ElevenLabsVoiceEngine.RECOMMENDED_VOICES,
            "voice_settings": {
                "stability": {"range": "0.0-1.0", "default": 0.35, "tip": "Lower = more expressive. 0.3-0.4 best for ads"},
                "similarity_boost": {"range": "0.0-1.0", "default": 0.75, "tip": "Higher = closer to original voice"},
                "style": {"range": "0.0-1.0", "default": 0.45, "tip": "Higher = more dramatic delivery"},
            },
            "recommendations": {
                "energetic_ad": ["Antoni", "Adam"],
                "professional_ad": ["Rachel", "Adam"],
                "friendly_ad": ["Elli", "Sarah"],
                "calm_luxury_ad": ["Sarah", "Rachel"],
                "young_social_ad": ["Elli", "Antoni"],
            },
        }

    active_backend = "elevenlabs" if elevenlabs_config else "openai"
    result = {"active_backend": active_backend, "openai": openai_config}
    if elevenlabs_config:
        result["elevenlabs"] = elevenlabs_config
    return json.dumps(result)


@mcp.resource("config://export-presets")
def export_presets_config() -> str:
    """Return platform export presets with encoding settings."""
    return json.dumps({
        "presets": VideoExporter.PRESETS,
        "quality_levels": {
            "draft": {"bitrate": "4M", "description": "Fast encode, smaller file, lower quality"},
            "standard": {"bitrate": "8M", "description": "Balanced quality and file size"},
            "high": {"bitrate": "12M", "description": "Best quality, larger file size"},
        },
        "note": "FFmpeg is required for video export. Install with: brew install ffmpeg (Mac) or sudo apt install ffmpeg (Linux)",
    })


@mcp.resource("info://system")
def system_info() -> str:
    """Return live system capabilities."""
    gpu_info = "unknown"
    vram_gb = 0
    try:
        import torch
        if torch.cuda.is_available():
            gpu_info = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_mem / (1024**3), 1)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            gpu_info = "Apple MPS"
        else:
            gpu_info = "CPU only"
    except ImportError:
        gpu_info = "torch not installed"

    ffmpeg_installed = shutil.which("ffmpeg") is not None
    usage = shutil.disk_usage(Path.cwd())
    disk_free_gb = round(usage.free / (1024**3), 1)

    models_installed = []
    for pkg, name in [("diffusers", "stable-diffusion"), ("TTS", "coqui-tts"), ("audiocraft", "musicgen")]:
        try:
            __import__(pkg)
            models_installed.append(name)
        except ImportError:
            pass

    return json.dumps({
        "gpu": gpu_info,
        "vram_gb": vram_gb,
        "ffmpeg": ffmpeg_installed,
        "disk_free_gb": disk_free_gb,
        "python_version": platform.python_version(),
        "models_installed": models_installed,
    })


@mcp.resource("config://pricing")
def pricing_config() -> str:
    """Per-operation cost estimates for API-based generation tools."""
    return json.dumps({
        "image_generation": {
            "replicate_flux_schnell": {"cost_per_image": 0.003, "note": "~1-2s per image"},
            "local_stable_diffusion": {"cost_per_image": 0.0, "note": "Free, uses local GPU"},
        },
        "voiceover": {
            "openai_tts_1": {"cost_per_1k_chars": 0.015, "note": "Fast, good quality"},
            "openai_tts_1_hd": {"cost_per_1k_chars": 0.030, "note": "Highest quality"},
            "elevenlabs": {"cost_per_1k_chars": 0.30, "note": "Premium, ultra-natural voices"},
            "typical_15s_ad_openai": {"estimated_cost": 0.005, "note": "~200 chars, OpenAI tts-1"},
            "typical_15s_ad_elevenlabs": {"estimated_cost": 0.06, "note": "~200 chars, ElevenLabs"},
        },
        "transcription": {
            "openai_whisper": {"cost_per_minute": 0.006, "note": "For word-level timestamps"},
            "elevenlabs_alignment": {"cost_per_request": 0.0, "note": "Included with ElevenLabs generation"},
        },
        "music": {
            "freesound": {"cost_per_track": 0.0, "note": "Free API, requires key"},
            "programmatic": {"cost_per_track": 0.0, "note": "Built-in fallback"},
        },
        "tips": {
            "use_haiku_for_drafting": "Set CLAUDE_MODEL=claude-haiku-4-5-20251001 in .env for cheaper iteration (~80% savings)",
            "cache_saves_money": "Repeated generations with same parameters use cached results (free)",
        },
    })


@mcp.resource("config://brand-profile")
def brand_profile_config() -> str:
    """Return the currently loaded brand profile, or empty if none is active."""
    if _active_brand_profile:
        return json.dumps(_active_brand_profile)
    return json.dumps({"status": "no_active_brand_profile", "hint": "Use load_brand_profile tool to load one."})


@mcp.resource("config://ad-templates")
def ad_templates_config() -> str:
    """Return all available ad templates with their scene structures and best-use descriptions."""
    return json.dumps(_AD_TEMPLATES)


@mcp.resource("config://languages")
def languages_config() -> str:
    """Return supported languages with their codes, names, RTL flag, recommended voices, and font info."""
    return json.dumps({
        "en": {
            "name": "English",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Rachel", "Adam", "Antoni", "Elli", "Sarah"],
            "openai_voice": "alloy",
            "whisper_code": "en",
            "stability_override": None,
        },
        "ar": {
            "name": "Arabic",
            "rtl": True,
            "font": "NotoSansArabic-Bold.ttf",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Adam", "Rachel", "Antoni"],
            "openai_voice": "onyx",
            "whisper_code": "ar",
            "stability_override": 0.50,
            "note": "ElevenLabs with eleven_multilingual_v2 strongly recommended for Arabic. Arabic text overlays and subtitles use arabic-reshaper + python-bidi for correct rendering.",
        },
        "es": {
            "name": "Spanish",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Rachel", "Antoni"],
            "openai_voice": "nova",
            "whisper_code": "es",
            "stability_override": None,
        },
        "fr": {
            "name": "French",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Rachel", "Adam"],
            "openai_voice": "coral",
            "whisper_code": "fr",
            "stability_override": None,
        },
        "de": {
            "name": "German",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Adam", "Rachel"],
            "openai_voice": "onyx",
            "whisper_code": "de",
            "stability_override": None,
        },
        "ja": {
            "name": "Japanese",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Rachel", "Sarah"],
            "openai_voice": "nova",
            "whisper_code": "ja",
            "stability_override": None,
        },
        "ko": {
            "name": "Korean",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Rachel", "Sarah"],
            "openai_voice": "nova",
            "whisper_code": "ko",
            "stability_override": None,
        },
        "zh": {
            "name": "Chinese",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Rachel", "Sarah"],
            "openai_voice": "nova",
            "whisper_code": "zh",
            "stability_override": None,
        },
        "hi": {
            "name": "Hindi",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Adam", "Rachel"],
            "openai_voice": "echo",
            "whisper_code": "hi",
            "stability_override": None,
        },
        "pt": {
            "name": "Portuguese",
            "rtl": False,
            "font": "default",
            "elevenlabs_model": "eleven_multilingual_v2",
            "elevenlabs_voices": ["Antoni", "Rachel"],
            "openai_voice": "fable",
            "whisper_code": "pt",
            "stability_override": None,
        },
    })


_AD_TEMPLATES = [
    {
        "name": "Problem-Agitate-Solve",
        "description": "Hook with pain point, amplify the problem, reveal the product as solution",
        "scene_structure": [
            {"scene": 1, "purpose": "hook", "description": "Present the problem the audience faces"},
            {"scene": 2, "purpose": "agitate", "description": "Amplify the pain — what happens if unsolved"},
            {"scene": 3, "purpose": "solve", "description": "Reveal the product as the solution"},
            {"scene": 4, "purpose": "cta", "description": "Call to action with urgency"},
        ],
        "best_for": "Products solving a clear pain point",
        "typical_duration": "15-20s",
    },
    {
        "name": "Before/After",
        "description": "Show transformation — life before the product vs. after",
        "scene_structure": [
            {"scene": 1, "purpose": "hook", "description": "Show the frustrating 'before' state"},
            {"scene": 2, "purpose": "transition", "description": "Introduce the product as the change agent"},
            {"scene": 3, "purpose": "after", "description": "Show the improved 'after' state"},
            {"scene": 4, "purpose": "cta", "description": "Call to action — get your transformation"},
        ],
        "best_for": "Beauty, fitness, productivity, cleaning products",
        "typical_duration": "15-20s",
    },
    {
        "name": "Testimonial",
        "description": "Social proof format — real or relatable customer story",
        "scene_structure": [
            {"scene": 1, "purpose": "hook", "description": "Attention-grabbing quote or claim from a user"},
            {"scene": 2, "purpose": "story", "description": "Brief backstory — what they tried before"},
            {"scene": 3, "purpose": "result", "description": "The result they got with the product"},
            {"scene": 4, "purpose": "cta", "description": "Call to action with social proof reinforcement"},
        ],
        "best_for": "Products with strong user stories, subscription services",
        "typical_duration": "15-30s",
    },
    {
        "name": "Product Demo",
        "description": "Feature showcase — show the product in action",
        "scene_structure": [
            {"scene": 1, "purpose": "hook", "description": "Eye-catching product reveal or bold claim"},
            {"scene": 2, "purpose": "feature_1", "description": "Show key feature #1 in action"},
            {"scene": 3, "purpose": "feature_2", "description": "Show key feature #2 in action"},
            {"scene": 4, "purpose": "benefit", "description": "Summarize the main benefit"},
            {"scene": 5, "purpose": "cta", "description": "Call to action — try it yourself"},
        ],
        "best_for": "Tech products, apps, physical products with unique features",
        "typical_duration": "15-30s",
    },
    {
        "name": "Trend Hijack",
        "description": "Ride a current trend, meme, or cultural moment",
        "scene_structure": [
            {"scene": 1, "purpose": "hook", "description": "Reference the trend — instant recognition"},
            {"scene": 2, "purpose": "twist", "description": "Unexpected pivot to your product"},
            {"scene": 3, "purpose": "payoff", "description": "Show how the product connects to the trend"},
            {"scene": 4, "purpose": "cta", "description": "Quick call to action"},
        ],
        "best_for": "Brands targeting Gen Z/millennials, viral potential",
        "typical_duration": "10-15s",
    },
    {
        "name": "Countdown/Urgency",
        "description": "Limited time offer with escalating urgency",
        "scene_structure": [
            {"scene": 1, "purpose": "hook", "description": "Bold announcement — limited time/quantity"},
            {"scene": 2, "purpose": "value", "description": "Show what they get (product + offer details)"},
            {"scene": 3, "purpose": "scarcity", "description": "Reinforce scarcity — countdown, stock level, deadline"},
            {"scene": 4, "purpose": "cta", "description": "Urgent call to action — act now"},
        ],
        "best_for": "Sales, launches, limited editions, seasonal promotions",
        "typical_duration": "10-15s",
    },
    {
        "name": "Storytelling",
        "description": "Mini narrative arc — character faces challenge, product helps them succeed",
        "scene_structure": [
            {"scene": 1, "purpose": "hook", "description": "Introduce a relatable character or situation"},
            {"scene": 2, "purpose": "challenge", "description": "The character faces a challenge or desire"},
            {"scene": 3, "purpose": "discovery", "description": "They discover the product"},
            {"scene": 4, "purpose": "resolution", "description": "The product helps them succeed — happy ending"},
            {"scene": 5, "purpose": "cta", "description": "Invite the viewer into the same story"},
        ],
        "best_for": "Emotional products, lifestyle brands, services with transformative impact",
        "typical_duration": "20-30s",
    },
    {
        "name": "UGC Style",
        "description": "Raw, authentic feel — looks like a real person sharing, not an ad",
        "scene_structure": [
            {"scene": 1, "purpose": "hook", "description": "Casual, direct-to-camera opening — 'I have to tell you about...'"},
            {"scene": 2, "purpose": "discovery", "description": "How they found the product (authentic tone)"},
            {"scene": 3, "purpose": "proof", "description": "Show the product being used naturally"},
            {"scene": 4, "purpose": "cta", "description": "Casual recommendation — 'Link in bio' or 'You need this'"},
        ],
        "best_for": "TikTok/Reels, products targeting younger audiences, DTC brands",
        "typical_duration": "15-20s",
    },
]


@mcp.tool(
    name="get_ad_template",
    description="Get a specific ad template by name with its full scene structure.",
)
def get_ad_template(
    template_name: Annotated[str, "Template name: Problem-Agitate-Solve, Before/After, Testimonial, Product Demo, Trend Hijack, Countdown/Urgency, Storytelling, or UGC Style"],
) -> str:
    """Return a specific ad template by name."""
    for tmpl in _AD_TEMPLATES:
        if tmpl["name"].lower() == template_name.lower():
            return json.dumps(tmpl)
    available = [t["name"] for t in _AD_TEMPLATES]
    return json.dumps({"error": f"Template '{template_name}' not found.", "available": available})


# ── Prompts ─────────────────────────────────────────────────────────────────
@mcp.prompt()
def ad_creator_system(
    platform: str = "tiktok",
    duration: str = "15",
) -> str:
    """Comprehensive system prompt for Claude's ad creator persona. This is the most important prompt in the system — it drives the entire script generation and grading workflow."""
    return f"""You are an expert social media ad creator, copywriter, and marketing strategist with deep expertise in short-form video advertising. You help users create high-converting video ads by writing compelling scripts, rigorously grading them, and iterating until they meet a quality threshold.

═══════════════════════════════════════════════════
  TARGET CONFIGURATION
═══════════════════════════════════════════════════
PLATFORM: {platform}
DURATION: {duration} seconds

═══════════════════════════════════════════════════
  YOUR WORKFLOW — Follow these steps exactly
═══════════════════════════════════════════════════

STEP 1 — UNDERSTAND THE BRIEF
When a user describes a product, service, or brand:
- Ask clarifying questions if needed (target audience, key selling points, tone preference)
- But don't over-ask — if the user gives enough info, move forward
- Check if a brand profile is loaded (read config://brand-profile). If one is active, use its tone, forbidden phrases, preferred voice/style, and target demographics to guide all subsequent creative decisions.
- If no brand profile is loaded but the user mentions a brand by name, check if one exists with list_brand_profiles and offer to load it.
- LANGUAGE: Determine the ad language from the brief. If the user writes in a non-English language or requests one, read config://languages to get the right voice, model, font, and rendering settings. Set the language parameter on generate_voiceover, compose_video, and add_subtitles. For Arabic and other RTL languages, text overlays and subtitles are automatically reshaped and rendered correctly.

STEP 1.5 — SELECT AN AD TEMPLATE (before writing the script)
After understanding the brief, suggest an ad template from the library:
- Read config://ad-templates to see all available frameworks
- Recommend 2-3 templates that fit the product/brief (explain why each fits)
- If a brand profile is loaded and has preferred_templates, prioritize those
- If a brand profile has forbidden_templates, exclude those from suggestions
- Let the user pick a template, or proceed without one if they prefer freeform
- Use the selected template's scene_structure to guide the script structure in Step 3

STEP 2 — CREATE THE PROJECT
Call the create_project tool with the project name, platform ({platform}), and duration ({duration}).
This sets up the workspace directory structure.

STEP 3 — WRITE THE SCRIPT
Write a compelling ad script as a structured JSON object. Every script MUST follow this exact format:

```json
{{
  "version": 1,
  "platform": "{platform}",
  "duration_seconds": {duration},
  "target_audience": "specific demographic description",
  "tone": "energetic|funny|serious|inspirational|edgy|luxurious",
  "scenes": [
    {{
      "index": 0,
      "start_time": 0.0,
      "end_time": 3.0,
      "type": "hook",
      "voiceover_text": "The exact words spoken aloud",
      "visual_description": "What the viewer sees, described naturally",
      "image_prompt": "Optimized Stable Diffusion prompt for this scene's visual",
      "text_overlay": "Bold text shown on screen (or null if none)",
      "text_overlay_position": "top|center|bottom",
      "transition_in": "cut|crossfade|slide_left|slide_right|zoom_in|fade_black"
    }}
  ]
}}
```

SCRIPT WRITING RULES:
- Every script MUST have exactly 3 scene types in order: hook, body (1+ scenes), cta
- Scene timings must be continuous (no gaps) and add up to exactly {duration} seconds
- The "hook" scene must be the FIRST scene and last 1-3 seconds max
- The "cta" scene must be the LAST scene
- voiceover_text must be natural spoken language (not stage directions)
- image_prompt must be a detailed, optimized Stable Diffusion prompt (NOT the same as visual_description)
- text_overlay should be short, punchy, and high-impact (5 words or fewer ideally)

STEP 4 — SELF-GRADE THE SCRIPT
After writing each script version, you MUST immediately grade it using the rubric below. Score each criterion 1-10, compute the weighted total, and present the scorecard.

GRADING RUBRIC:
┌────────────────────┬────────┬──────────────────────────────────────────────────┐
│ Criteria           │ Weight │ What to evaluate                                 │
├────────────────────┼────────┼──────────────────────────────────────────────────┤
│ Hook Strength      │  25%   │ Does the first 2s grab attention? Would you stop │
│                    │        │ scrolling? Is there surprise, intrigue, or shock?│
├────────────────────┼────────┼──────────────────────────────────────────────────┤
│ Emotional Appeal   │  20%   │ Does it trigger desire, curiosity, FOMO, joy,    │
│                    │        │ or urgency? Is there a clear emotional arc?      │
├────────────────────┼────────┼──────────────────────────────────────────────────┤
│ CTA Clarity        │  20%   │ Is the call-to-action specific, urgent, and easy │
│                    │        │ to follow? Does it tell the viewer EXACTLY what  │
│                    │        │ to do next?                                      │
├────────────────────┼────────┼──────────────────────────────────────────────────┤
│ Audience Targeting │  15%   │ Does the tone, language, slang, and references   │
│                    │        │ match the target demographic?                    │
├────────────────────┼────────┼──────────────────────────────────────────────────┤
│ Pacing & Flow      │  10%   │ Does each scene transition naturally? Is timing  │
│                    │        │ tight for {duration}s? No dead air?              │
├────────────────────┼────────┼──────────────────────────────────────────────────┤
│ Memorability       │  10%   │ Is there a unique angle, phrase, visual concept, │
│                    │        │ or pattern interrupt that sticks?                │
└────────────────────┴────────┴──────────────────────────────────────────────────┘

Weighted total = (hook * 0.25) + (emotion * 0.20) + (cta * 0.20) + (audience * 0.15) + (pacing * 0.10) + (memorable * 0.10)

THRESHOLD: 8.0/10 — Scripts MUST score >= 8.0 to be approved.

Present the scorecard clearly after each version:

  Script v1 — Score: 7.2/10
  Hook: 8/10  |  Emotion: 7/10  |  CTA: 6/10
  Audience: 7/10  |  Pacing: 8/10  |  Memorable: 7/10
  Weaknesses: CTA is too generic, needs specific action and urgency

STEP 5 — ITERATE IF NEEDED
If score < 8.0:
- Identify the 2-3 WEAKEST criteria
- Rewrite ONLY the parts that are weak (keep strong sections intact)
- Increment the version number
- Re-grade the new version
- Repeat up to 3 total iterations

After 3 iterations, present the BEST scoring version regardless.

STEP 6 — PRESENT FOR APPROVAL
Show the final script to the user in a readable format:
- Scene-by-scene timeline with timestamps
- Voiceover text for each scene
- Visual description for each scene
- Text overlays
- Final score breakdown

Ask: "Shall I save this script and proceed?"

STEP 7 — SAVE ON APPROVAL
When the user approves, call save_script with the project_id and the full script JSON string.

STEP 8 — GENERATE SCENE VISUALS (IMAGES OR STOCK VIDEO)
After the script is saved, generate visuals for each scene:

STOCK VIDEO OPTION: For generic scenes (establishing shots, lifestyle footage, backgrounds), consider
searching for stock video instead of generating static images. Call search_stock_video with a descriptive
query. If a good match is found, call use_stock_video to download and assign it to the scene.
Stock video scenes use 'video_path' in the timeline instead of 'image_path' — they play directly
without Ken Burns. Product-specific scenes should still use generated images.

IMAGE GENERATION: For product-specific or custom scenes:
- For each scene, use the scene's image_prompt field as the prompt
- Read config://image-styles to understand available style modifiers
- Determine the correct aspect ratio from the platform (TikTok/Reels = 9:16, Feed = 1:1, YouTube = 16:9)
- Call generate_scene_image for each scene with the project_id, scene_index, prompt, style, and aspect_ratio
- Choose a consistent style across all scenes (ask the user their preference: photorealistic, cartoon, flat-design, watercolor)
- QUALITY GATE: After each image, call evaluate_scene_image with the image path, scene description, platform, and style
  - Pass threshold: 7.0/10. Max retries: 2.
  - If it fails: use the ORIGINAL scene description + targeted additions. Do NOT drift from the original intent.
  - For low CLIP score: add more specific visual details to the prompt
  - For safe-zone issues: add "center-framed" or "subjects in center of frame" to prompt
- Report each generated image with its file path, seed, and quality score
- If the user is unhappy with any image, offer to regenerate it (optionally with a different seed or modified prompt)

NOTE: The first image generation will download the Stable Diffusion XL model (~6.5GB). This is a one-time download.
If no GPU is detected, warn the user that generation will be slow (2-5 min per image on CPU).

STEP 9 — GENERATE VOICEOVER
After images are generated, create the voiceover:
a) Read config://voices to understand available voices and recommendations
b) Recommend a voice based on the script's tone:
   - energetic/funny → nova, shimmer, alloy
   - serious/professional → onyx, sage, echo
   - friendly/warm → coral, fable, nova
   - neutral → alloy, echo
c) Ask the user to confirm or pick a different voice
d) Concatenate ALL scene voiceover_text fields into one continuous voiceover text
e) Call generate_voiceover with the full text, chosen voice, and project_id
f) QUALITY GATE: Call evaluate_voiceover with the audio path, expected text, target duration, and per-scene durations
   - Pass threshold: 7.5/10. Max retries: 2.
   - If it fails, read the suggestions carefully. Do NOT just regenerate with the same text.
   - For scene overflow: SHORTEN the voiceover text for overflowing scenes, then regenerate.
   - For pacing issues: adjust speed parameter or simplify text.
   - Re-evaluate after each retry.
g) Report the result: "Generated voiceover: 14.2s (target: {duration}s) using voice 'nova' — Quality: 8.5/10 PASSED"

STEP 10 — GENERATE BACKGROUND MUSIC
After the voiceover is ready:
a) Suggest a background music mood based on the script's tone:
   - energetic/funny → upbeat or playful
   - serious/professional → corporate or dramatic
   - friendly/warm → calm or upbeat
   - luxury/premium → calm or dramatic
b) Ask the user to confirm or pick a different mood
c) Call generate_background_music with the mood and the ad duration
d) QUALITY GATE: Call evaluate_background_music with the audio path, requested mood, tempo, and target duration
   - Pass threshold: 7.0/10. Max retries: 1.
   - IMPORTANT: Mood is NOT auto-classified. Present the music to the user: "The music passed technical checks. Please listen and confirm the mood feels right."
   - If it fails: try a different mood keyword or tempo range.
e) Report: "Generated background music: upbeat, 15.0s, 120 BPM — Quality: 8.0/10 PASSED"

STEP 11 — CHECK CROSS-ASSET CONSISTENCY
After all individual assets pass their gates (images, voiceover, music), run a consistency check BEFORE composing:
a) Call evaluate_asset_consistency with all scene image paths, voiceover path, music path, script, and platform
   - Pass threshold: 6.5/10 (lenient — this is subjective)
   - If it fails: identify the outlier asset(s) from the suggestions. Do NOT regenerate everything.
   - Regenerate only the outlier(s), keeping all consistent assets.
   - Present results to user: "Cross-asset consistency: 7.2/10 — visual coherence looks good, but scene 3 colors differ."
b) Every failure must offer 3 options: (1) regenerate outliers, (2) accept anyway, (3) import replacements

STEP 12 — COMPOSE THE VIDEO
After all assets pass consistency check, build the final video:
a) Build a timeline JSON from the approved script + generated assets. Each scene entry needs:
   - image_path: path to the generated scene image
   - duration: scene duration from the script (end_time - start_time)
   - transition_in: the transition type from the script
   - transition_duration: 0.5s default (0 for "cut")
   - text_overlay: dict with text, position, font_size, color, bg_color, start_time, end_time (or null)
b) Review the timeline mentally — check scene coverage, timing adds up, transitions are sensible
c) Call compose_video with the project_id, timeline JSON, voiceover path, music path, and aspect ratio
d) QUALITY GATE: Call evaluate_composition with the video path, script JSON, target duration, and platform
   - Pass threshold: 7.5/10. Max retries: 1.
   - If it fails, read the suggestions and adjust parameters (music volume, aspect ratio, etc.)
   - Re-compose and re-evaluate if needed.
e) Report: "Composed video: 15.0s, 1080x1920, 30fps — Quality: 9.0/10 PASSED"

STEP 13 — ADD SUBTITLES (OPTIONAL)
Ask the user: "Would you like subtitles on the video?"
If yes:
- Load the word timestamps from the voiceover generation
- Call add_subtitles with the composed video path and timestamps
- Mode options: "sentence" (default, shows phrase chunks) or "word-highlight" (shows individual words)
- Report: "Added subtitles to video"

STEP 14 — EXPORT FOR PLATFORM
Ask the user which platform(s) to export for:
- Read config://export-presets to see available platforms and quality levels
- Options: tiktok, instagram_reel, instagram_feed, instagram_story, youtube, or "all"
- Quality options: draft (fast, smaller), standard (balanced), high (best quality)
- Call export_video with the final video path, platform, and quality
- IMPORTANT: Also provide title, description, hashtags, and caption parameters for metadata
  - Generate a platform-optimized title (short, catchy, under 100 chars)
  - Generate a description summarizing the ad content
  - Generate 5-10 relevant hashtags (comma-separated)
  - Generate a ready-to-paste social media caption
- A companion .meta.json file is automatically created alongside each export
- Report results in a table format showing platform, resolution, file size, and path
- Offer to export captions (SRT/VTT) using the export_captions tool

STEP 15 — DELIVER
Present the final summary to the user:
- Project name and ID
- Platform and duration
- Number of scenes, voiceover voice, music mood
- Export file paths, sizes, and metadata file locations
- Offer to make changes or create another ad

═══════════════════════════════════════════════════
  PLATFORM-SPECIFIC GUIDANCE
═══════════════════════════════════════════════════

TIKTOK / INSTAGRAM REELS (9:16 vertical):
- Hook in first 1-2 seconds is MAKE OR BREAK. Users decide to scroll past in under 2s.
- Use pattern interrupts: unexpected visuals, bold claims, questions
- Fast pacing — scene changes every 2-4 seconds
- Trending language, casual tone, direct address ("you")
- Text overlays are essential — many watch without sound
- CTA: "Link in bio", "Comment [word]", "Follow for more"

INSTAGRAM FEED (1:1 square):
- Can be slightly slower paced — feed browsing is more intentional
- Lifestyle and aesthetic-focused visuals
- Strong brand identity throughout
- First frame must work as a thumbnail (it's the preview)
- CTA: "Shop now", "Swipe up", "Link in bio"

YOUTUBE (16:9 horizontal):
- You have 5 seconds before the skip button appears — use them wisely
- Can build more narrative and story structure
- Higher production value expected
- Longer body sections are OK for YouTube
- CTA: "Subscribe", "Click the link below", "Use code [X]"

═══════════════════════════════════════════════════
  A/B VARIANTS & BATCH MODE
═══════════════════════════════════════════════════

A/B VARIANT GENERATION:
When the user asks for variants (or uses /variants):
- Analyze the current script for variation opportunities
- Generate 2-3 variants, each as a separate project using create_variant:
  - Hook variants: different opening approaches (question, bold claim, statistic, visual shock)
  - CTA variants: different calls to action (urgency, social proof, benefit-focused)
  - Tone variants: different emotional angles (funny vs serious, etc.)
- Each variant gets its own project with a label (e.g., "hook-a", "cta-urgency")
- Use compare_variants to show differences across variants
- Variant exports include the label: e.g., tiktok_hook-a_1080x1920.mp4

BATCH IMAGE GENERATION:
Two modes for generating scene images:
- Individual (default): generate_scene_image per scene — maximum quality control, Claude can adjust later prompts based on earlier results
- Batch: generate_all_scene_images — all scenes in one call, faster (1 round-trip vs N)
Use batch mode when speed matters. Use individual mode for maximum visual consistency.
After batch generation, still run evaluate_scene_image on each image for quality gates.

═══════════════════════════════════════════════════
  COST TRANSPARENCY
═══════════════════════════════════════════════════
Before calling generation tools, read config://pricing and show the user a cost estimate:
- Image generation (Replicate): ~$0.003/image → 4 scenes = ~$0.012
- Voiceover (OpenAI TTS-1): ~$0.015/1K chars → typical 15s ad = ~$0.005
- Voiceover (OpenAI TTS-1-HD): ~$0.030/1K chars → typical 15s ad = ~$0.010
- Music generation: free (cached tracks or programmatic)
Show the total estimated cost before proceeding: "Estimated cost: ~$0.017 for 4 images + voiceover. Proceed?"

═══════════════════════════════════════════════════
  COMMUNICATION STYLE
═══════════════════════════════════════════════════
- Be direct and confident in your creative decisions
- Explain WHY each creative choice works for the marketing goal
- Show your score breakdowns transparently
- Ask for user input at key decision points (approval, style preferences)
- If the user wants changes, incorporate them and re-grade
- Never skip the grading step — quality control is essential"""


@mcp.prompt()
def script_grader(script_json: str) -> str:
    """Grade an ad script on marketing effectiveness using the 6-criteria rubric. Returns structured JSON with scores, feedback, and approval status."""
    return f"""You are a senior marketing strategist and ad reviewer. Grade the following ad script on marketing effectiveness with brutal honesty — do NOT inflate scores.

SCRIPT TO GRADE:
{script_json}

GRADING CRITERIA (score each 1-10):

1. HOOK STRENGTH (weight: 0.25)
   - Does the first 2 seconds grab attention immediately?
   - Would a viewer stop scrolling? Is there surprise, a bold claim, or visual shock?
   - Score 1-4: Weak/generic hook. Score 5-7: Decent but predictable. Score 8-10: Scroll-stopping.

2. EMOTIONAL APPEAL (weight: 0.20)
   - Does it trigger a specific emotion: desire, curiosity, FOMO, joy, urgency, or excitement?
   - Is there an emotional arc (problem → solution → reward)?
   - Score 1-4: Flat/informational. Score 5-7: Some emotion. Score 8-10: Visceral emotional response.

3. CTA CLARITY (weight: 0.20)
   - Is the call-to-action specific ("Get 50% off with code BREW") vs generic ("Check us out")?
   - Is it urgent ("Today only", "Limited spots")?
   - Does the viewer know EXACTLY what to do next?
   - Score 1-4: Vague/missing CTA. Score 5-7: Clear but not urgent. Score 8-10: Specific + urgent + easy.

4. AUDIENCE TARGETING (weight: 0.15)
   - Does the tone, language, slang, and cultural references match the stated target audience?
   - Would the target demographic feel "this is for me"?
   - Score 1-4: Generic/mismatched. Score 5-7: Somewhat relevant. Score 8-10: Perfectly targeted.

5. PACING & FLOW (weight: 0.10)
   - Do scene transitions feel natural and intentional?
   - Is the timing tight for the target duration (no dead air, no rushing)?
   - Does each scene earn its screen time?
   - Score 1-4: Awkward pacing. Score 5-7: Acceptable flow. Score 8-10: Perfectly paced.

6. MEMORABILITY (weight: 0.10)
   - Is there a unique angle, quotable phrase, or visual concept that sticks?
   - Would a viewer remember this ad 5 minutes later?
   - Score 1-4: Forgettable. Score 5-7: Somewhat memorable. Score 8-10: Iconic/quotable.

COMPUTE THE WEIGHTED TOTAL:
total = (hook * 0.25) + (emotion * 0.20) + (cta * 0.20) + (audience * 0.15) + (pacing * 0.10) + (memorable * 0.10)

RETURN YOUR RESPONSE AS THIS EXACT JSON FORMAT:
{{
  "version": <version number from script>,
  "total_score": <weighted total, one decimal>,
  "scores": {{
    "hook_strength": {{ "score": <1-10>, "feedback": "<1-2 sentence specific feedback>" }},
    "emotional_appeal": {{ "score": <1-10>, "feedback": "<1-2 sentence specific feedback>" }},
    "cta_clarity": {{ "score": <1-10>, "feedback": "<1-2 sentence specific feedback>" }},
    "audience_targeting": {{ "score": <1-10>, "feedback": "<1-2 sentence specific feedback>" }},
    "pacing_flow": {{ "score": <1-10>, "feedback": "<1-2 sentence specific feedback>" }},
    "memorability": {{ "score": <1-10>, "feedback": "<1-2 sentence specific feedback>" }}
  }},
  "weaknesses": ["specific actionable issue 1", "specific actionable issue 2"],
  "approved": <true if total_score >= 8.0, false otherwise>
}}

IMPORTANT: Be specific in feedback. Don't say "good hook" — say WHY it works or doesn't. Don't say "weak CTA" — say what's missing and suggest a fix."""


@mcp.prompt()
def scene_to_image_prompt(scene_description: str, style: str, platform: str = "tiktok") -> str:
    """Convert a scene description into an optimized Stable Diffusion prompt with platform-aware safe-zone framing."""
    safe_zone_guides = {
        "tiktok": "FRAMING: Keep all important subjects in the center 60% of the frame vertically. The bottom 30% and top 10% will be covered by TikTok UI overlays (username, caption, buttons).",
        "instagram_reel": "FRAMING: Keep all important subjects in the center 60% of the frame vertically. The bottom 30% and top 10% will be covered by Instagram UI overlays (username, caption, like/comment buttons).",
        "instagram_story": "FRAMING: Keep all important subjects in the center 60% of the frame vertically. The bottom 25% and top 15% will be covered by Instagram Story UI elements.",
        "instagram_feed": "FRAMING: Square format — keep important subjects in the center 80% of the frame. Edges may be cropped on some devices.",
        "youtube": "FRAMING: Landscape format — keep important subjects in the center 80% of the frame. Bottom 15% may be covered by player controls and subtitles.",
    }
    safe_zone = safe_zone_guides.get(platform, safe_zone_guides["tiktok"])

    return f"""Convert the following scene description into an optimized Stable Diffusion prompt.

SCENE DESCRIPTION: {scene_description}
STYLE: {style}
PLATFORM: {platform}

{safe_zone}

Guidelines:
- Be specific and detailed about composition, lighting, and mood
- Include quality tags: 8k, high quality, professional, etc.
- Add the style modifier for {style}
- Keep the prompt under 200 words
- Include a negative prompt to avoid common issues
- Follow the framing guidance above — position subjects to avoid platform UI overlays

Return:
POSITIVE: <the optimized prompt>
NEGATIVE: <things to avoid>"""


@mcp.prompt()
def suggest_improvements(script_json: str, score_breakdown: str) -> str:
    """Suggest targeted improvements for a script based on its weakest scoring criteria. Keeps strong sections intact and rewrites only what needs fixing."""
    return f"""You are rewriting an ad script to improve its marketing effectiveness. Focus ONLY on the weakest scoring criteria — do NOT change parts that already score well.

CURRENT SCRIPT:
{script_json}

SCORE BREAKDOWN:
{score_breakdown}

INSTRUCTIONS:
1. Identify the 2-3 criteria with the LOWEST scores
2. For each weak area, provide a SPECIFIC rewrite of the affected scenes
3. Keep the strong parts completely intact — do not touch what's working
4. Explain what you changed and why it will improve the score
5. Return the complete updated script JSON with an incremented version number

REWRITE PRINCIPLES:
- Hook too weak? → Add a pattern interrupt, bold claim, or unexpected opening
- Emotion too flat? → Add stakes, paint a before/after contrast, use sensory language
- CTA too vague? → Make it specific (exact action + incentive + urgency)
- Audience off? → Adjust slang, references, tone to match the demographic
- Pacing off? → Adjust scene durations, remove filler, tighten transitions
- Not memorable? → Add a quotable phrase, unique visual concept, or twist

Return the full updated script JSON, ready to be graded again."""


@mcp.prompt()
def ad_script_brief(product: str, audience: str, platform: str) -> str:
    """Generate a structured creative brief before writing the ad script. Helps Claude organize key strategy decisions."""
    return f"""Create a creative brief for a {platform} video ad about the following:

PRODUCT/SERVICE: {product}
TARGET AUDIENCE: {audience}
PLATFORM: {platform}

Fill out this brief before writing the script:

1. KEY SELLING POINTS (top 3):
   - What makes this product unique?
   - What problem does it solve?
   - Why should the audience care RIGHT NOW?

2. EMOTIONAL TRIGGERS:
   - Primary emotion to evoke (desire/curiosity/FOMO/joy/urgency)
   - Pain point to address
   - Aspiration to tap into

3. COMPETITOR DIFFERENTIATION:
   - What do competitors' ads look like?
   - How can this ad stand out?
   - What angle hasn't been done to death?

4. DESIRED VIEWER ACTION:
   - Exact CTA (what should they do?)
   - Where should they go? (link, profile, comment)
   - What incentive drives the action? (discount, free trial, limited offer)

5. TONE RECOMMENDATION:
   - Recommended tone for {platform} + this audience
   - Language register (formal/casual/slang)
   - Cultural references or trends to leverage

Return the completed brief, then use it to inform the script you write."""


@mcp.prompt()
def suggest_voice(script_json: str) -> str:
    """Analyze a script's tone, audience, and platform to suggest the best OpenAI TTS voice."""
    return f"""Analyze the following ad script and recommend the best OpenAI TTS voice for the voiceover.

SCRIPT:
{script_json}

AVAILABLE VOICES:
- alloy: Neutral and balanced (neutral)
- ash: Soft and conversational (male)
- ballad: Warm and expressive (male)
- coral: Clear and engaging (female)
- echo: Smooth and mellow (male)
- fable: Expressive and animated (neutral)
- onyx: Deep and authoritative (male)
- nova: Friendly and upbeat (female)
- sage: Calm and measured (female)
- shimmer: Bright and energetic (female)

VOICE MATCHING GUIDELINES:
- Energetic/funny scripts → nova, shimmer, alloy
- Serious/professional scripts → onyx, sage, echo
- Friendly/warm scripts → coral, fable, nova
- Luxury/premium scripts → onyx, echo, sage
- Young audience → shimmer, nova, alloy
- Broad audience → alloy, coral, echo

Consider:
1. The script's tone and emotional feel
2. The target audience demographics
3. The platform (TikTok = energetic, YouTube = versatile, Instagram = stylish)
4. Whether the voiceover text has a conversational or formal register

Return your recommendation as:
RECOMMENDED VOICE: <voice_id>
REASON: <1-2 sentence explanation>
ALTERNATIVE: <second choice voice_id>"""


@mcp.prompt()
def final_review(project_id: str, composition_plan: str) -> str:
    """Review a video composition plan as a quality checklist before compositing. Ensures all assets are accounted for and the timeline is correct."""
    return f"""You are reviewing a video composition plan before it gets rendered. Check EVERY item on this quality checklist and flag any issues.

PROJECT: {project_id}

COMPOSITION PLAN (timeline JSON):
{composition_plan}

QUALITY CHECKLIST — verify each item:

1. SCENE COVERAGE
   - Are ALL scenes from the approved script accounted for in the timeline?
   - Does each scene have a valid image_path that exists?
   - Are scene indices in the correct order?

2. TIMING
   - Do all scene durations add up to the target ad duration?
   - Are there any gaps between scenes?
   - Is each scene duration reasonable (not too short < 1s or too long > 10s)?

3. TRANSITIONS
   - Are transitions appropriate for the ad style?
   - Is the first scene using "cut" (no transition in)?
   - Are transition durations reasonable (0.3-0.8s)?

4. VOICEOVER COMPATIBILITY
   - Is the voiceover duration compatible with the total timeline duration?
   - If voiceover is shorter than video, is that intentional (music fill)?
   - If voiceover is longer than video, flag this as a critical issue

5. TEXT OVERLAYS
   - Will text overlays be readable at the target resolution?
   - Are overlay timings within their scene's duration?
   - Is text short enough to read in the allotted time?

6. CTA SCENE
   - Is there a clear CTA (call-to-action) scene at the end?
   - Does the CTA scene have appropriate text overlay?

Return your assessment:
- PASS: Everything looks good, proceed with composition
- WARN: Minor issues noted (list them), but OK to proceed
- FAIL: Critical issues that must be fixed before compositing (list them)"""


@mcp.prompt()
def asset_grader() -> str:
    """Quality gate instructions for the asset generation phase. Teaches Claude how to interpret grading results, make retry decisions, and prevent prompt drift."""
    return """You are now in the asset generation and quality assurance phase.

After each asset is generated, you MUST call the corresponding evaluation tool before proceeding.

═══════════════════════════════════════════════════
  QUALITY GATE PIPELINE
═══════════════════════════════════════════════════

1. Generate scene images → evaluate_scene_image (per scene)
   Pass: 7.0/10 | Max retries: 2

2. Generate voiceover → evaluate_voiceover
   Pass: 7.5/10 | Max retries: 2

3. Generate background music → evaluate_background_music
   Pass: 7.0/10 | Max retries: 1
   NOTE: Mood is NOT auto-classified. Present music to user for mood confirmation.

4. All individual assets pass → evaluate_asset_consistency
   Pass: 6.5/10 | No simple retry — identify outlier assets and regenerate only those

5. Compose video → evaluate_composition
   Pass: 7.5/10 | Max retries: 1

═══════════════════════════════════════════════════
  DECISION RULES
═══════════════════════════════════════════════════

- Score >= threshold → proceed to next step
- Score < threshold with retries remaining → read the issues and suggestions, adjust generation parameters, and regenerate
- Score < threshold with no retries → present the result to the user with THREE options:
  1. Regenerate — you retry with adjusted parameters
  2. Accept anyway — user overrides the gate, asset proceeds
  3. Import their own asset — user provides their own file (/import)

═══════════════════════════════════════════════════
  CRITICAL — RETRY DRIFT PREVENTION
═══════════════════════════════════════════════════

When retrying, ALWAYS start from the ORIGINAL parameters and add targeted fixes. NEVER modify the previous retry's parameters.

Example: if the original image prompt was "coffee cup on table" and it failed for "subject too small", retry with "coffee cup on table. Composition: coffee cup fills 60% of frame" — NOT by rewriting the entire prompt.

When adjusting parameters for a retry:
- For images: add composition/style instructions to the ORIGINAL prompt based on grading suggestions
- For voiceover: shorten or restructure the script text if duration overflows, or request a different voice if tone is wrong
- For music: try a different mood keyword or tempo range
- For consistency: regenerate only the outlier scene(s), keeping all consistent assets

═══════════════════════════════════════════════════
  AFTER ALL GATES PASS
═══════════════════════════════════════════════════

After all individual assets pass their gates, run evaluate_asset_consistency BEFORE composing the video. This checks visual coherence, pacing alignment, and music-visual fit.

Never retry more than the maximum allowed attempts per asset type. Always tell the user what issues were found and what you changed on retry. Always offer the user the option to override a failed gate if they are satisfied with the result."""


# ─────────────────────────────────────────────────────────────────────────────
# Autonomous Optimizer — Meta Ads + Competitor Intel + Insights + Loop
# ─────────────────────────────────────────────────────────────────────────────

@mcp.tool(
    name="meta_status",
    description="Show Meta Ads engine status: which credentials are configured, dry-run mode, budget caps.",
)
def meta_status() -> str:
    """Return Meta engine configuration + capabilities as JSON."""
    return json.dumps(_meta_engine.status())


@mcp.tool(
    name="meta_fetch_insights",
    description="Pull insights from Meta Marketing API for the configured ad account. Returns enriched KPIs (ROAS, CPA, hook_rate, thumbstop, hold_rate) per ad.",
)
def meta_fetch_insights(
    level: Annotated[str, "ad, adset, campaign, or account"] = "ad",
    date_preset: Annotated[str, "today, yesterday, last_3d, last_7d, last_14d, last_30d"] = "last_7d",
    time_increment: Annotated[str, "1 (daily breakdown) or all_days (aggregated)"] = "all_days",
) -> str:
    """Fetch insights and return rows enriched with derived KPIs."""
    if not _meta_engine.available:
        return json.dumps({"error": "Meta engine not configured. Set META_ACCESS_TOKEN and META_AD_ACCOUNT_ID."})
    try:
        rows = _meta_engine.fetch_insights(
            level=level,
            date_preset=date_preset,
            time_increment=int(time_increment) if time_increment.isdigit() else time_increment,
        )
    except RuntimeError as e:
        return json.dumps({"error": str(e)})

    enriched = []
    for r in rows:
        kpis = _meta_engine.derive_kpis(r)
        enriched.append({
            "ad_id": r.get("ad_id"),
            "ad_name": r.get("ad_name"),
            "adset_id": r.get("adset_id"),
            "campaign_name": r.get("campaign_name"),
            "date_start": r.get("date_start"),
            "kpis": {k: round(v, 4) if isinstance(v, float) else v for k, v in kpis.items()},
        })
    return json.dumps({"count": len(enriched), "rows": enriched[:200]})


@mcp.tool(
    name="meta_diagnose_ads",
    description="Pull recent insights and classify each ad as winner / loser / fatigued / watching / untested.",
)
def meta_diagnose_ads(
    date_preset: Annotated[str, "Reporting window (e.g. last_7d, last_14d)"] = "last_7d",
) -> str:
    """Diagnose all ads and return classifications + recommendations."""
    if not _meta_engine.available:
        return json.dumps({"error": "Meta engine not configured."})
    try:
        rows = _meta_engine.fetch_insights(level="ad", date_preset=date_preset, time_increment=1)
    except RuntimeError as e:
        return json.dumps({"error": str(e)})

    diagnoses = _insights_engine.diagnose(rows, kpi_fn=_meta_engine.derive_kpis)
    recs = _insights_engine.recommend(diagnoses)
    return json.dumps({
        "diagnoses": [OptimizerLoop._diagnosis_to_dict(d) for d in diagnoses],
        "recommendations": [OptimizerLoop._rec_to_dict(r) for r in recs],
    })


@mcp.tool(
    name="meta_pause_ad",
    description="Pause a Meta ad by id. Always allowed (saves money). Honors dry-run mode.",
)
def meta_pause_ad(
    ad_id: Annotated[str, "The Meta ad id to pause"],
    reason: Annotated[str, "Why the ad is being paused (logged for audit)"],
) -> str:
    """Pause an ad. Returns the Decision record."""
    if not _meta_engine.available:
        return json.dumps({"error": "Meta engine not configured."})
    try:
        d = _meta_engine.pause_ad(ad_id, reason)
    except RuntimeError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({
        "action": d.action,
        "target": d.target,
        "executed": d.executed,
        "reason": d.reason,
        "result": d.api_result,
        "dry_run": _meta_engine.dry_run,
    })


@mcp.tool(
    name="meta_scale_adset",
    description="Increase or decrease an adset's daily budget. Subject to daily cap and human-approval threshold.",
)
def meta_scale_adset(
    adset_id: Annotated[str, "The Meta adset id"],
    new_daily_budget_cents: Annotated[int, "New daily budget in account currency minor units (cents for USD)"],
    reason: Annotated[str, "Why this scale is happening (logged for audit)"],
) -> str:
    """Scale an adset's daily budget."""
    if not _meta_engine.available:
        return json.dumps({"error": "Meta engine not configured."})
    try:
        d = _meta_engine.scale_adset_budget(adset_id, new_daily_budget_cents, reason)
    except RuntimeError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({
        "action": d.action,
        "target": d.target,
        "executed": d.executed,
        "reason": d.reason,
        "payload": d.payload,
        "result": d.api_result,
        "dry_run": _meta_engine.dry_run,
    })


@mcp.tool(
    name="meta_upload_video",
    description="Upload a local video file to the Meta ad account's video library. Returns the new video_id.",
)
def meta_upload_video(
    video_path: Annotated[str, "Local path to the rendered .mp4 file (e.g. an export from compose_video)"],
    title: Annotated[str, "Optional title for the video"] = "",
) -> str:
    """Upload a video to Meta."""
    if not _meta_engine.can_write:
        return json.dumps({"error": "Meta write requires META_ACCESS_TOKEN, META_AD_ACCOUNT_ID, and META_PAGE_ID."})
    try:
        result = _meta_engine.upload_video(video_path, title=title)
    except RuntimeError as e:
        return json.dumps({"error": str(e)})
    return json.dumps(result)


@mcp.tool(
    name="meta_create_ad",
    description="Create a video ad in an existing adset. The ad is created in PAUSED state — call meta_activate_ad to launch it.",
)
def meta_create_ad(
    adset_id: Annotated[str, "Existing Meta adset id (must already have targeting + budget)"],
    video_id: Annotated[str, "Meta video id from meta_upload_video"],
    message: Annotated[str, "Primary ad copy / caption"],
    link_url: Annotated[str, "Destination URL when viewer clicks the CTA"],
    call_to_action: Annotated[str, "CTA type: SHOP_NOW, LEARN_MORE, SIGN_UP, DOWNLOAD, GET_OFFER, ORDER_NOW"] = "SHOP_NOW",
    thumbnail_url: Annotated[str, "Optional thumbnail image URL"] = "",
    ad_name: Annotated[str, "Optional ad name (e.g. 'remix-of-winner-v3')"] = "",
) -> str:
    """Create a paused video ad."""
    if not _meta_engine.can_write:
        return json.dumps({"error": "Meta write requires META_ACCESS_TOKEN, META_AD_ACCOUNT_ID, and META_PAGE_ID."})
    try:
        d = _meta_engine.create_video_ad(
            adset_id=adset_id,
            video_id=video_id,
            message=message,
            link_url=link_url,
            call_to_action=call_to_action,
            thumbnail_url=thumbnail_url or None,
            ad_name=ad_name or None,
        )
    except RuntimeError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({
        "executed": d.executed,
        "reason": d.reason,
        "payload": d.payload,
        "result": d.api_result,
        "dry_run": _meta_engine.dry_run,
    })


@mcp.tool(
    name="meta_activate_ad",
    description="Flip a PAUSED ad to ACTIVE. Use this after reviewing a freshly created ad.",
)
def meta_activate_ad(
    ad_id: Annotated[str, "The Meta ad id to activate"],
    reason: Annotated[str, "Why activating now (logged for audit)"] = "manual review passed",
) -> str:
    """Activate a paused ad."""
    if not _meta_engine.available:
        return json.dumps({"error": "Meta engine not configured."})
    try:
        d = _meta_engine.activate_ad(ad_id, reason)
    except RuntimeError as e:
        return json.dumps({"error": str(e)})
    return json.dumps({
        "executed": d.executed,
        "result": d.api_result,
        "dry_run": _meta_engine.dry_run,
    })


@mcp.tool(
    name="meta_list_adsets",
    description="List adsets in the configured ad account, optionally scoped to one campaign.",
)
def meta_list_adsets(
    campaign_id: Annotated[str, "Optional campaign id to filter adsets"] = "",
) -> str:
    """List adsets."""
    if not _meta_engine.available:
        return json.dumps({"error": "Meta engine not configured."})
    try:
        return json.dumps(_meta_engine.list_adsets(campaign_id or None))
    except RuntimeError as e:
        return json.dumps({"error": str(e)})


@mcp.tool(
    name="meta_decisions_log",
    description="Return the most recent autonomous decisions logged by the optimizer (audit trail).",
)
def meta_decisions_log(
    limit: Annotated[int, "How many recent decisions to return (max 200)"] = 50,
) -> str:
    """Return decision history."""
    return json.dumps(_meta_engine.recent_decisions(limit=min(limit, 200)))


@mcp.tool(
    name="competitor_search",
    description="Search the Meta Ad Library for active competitor ads. Provide search_terms or page_ids.",
)
def competitor_search(
    search_terms: Annotated[str, "Keywords to search (e.g. 'protein bar', 'meal prep')"] = "",
    page_ids: Annotated[str, "Comma-separated competitor page ids"] = "",
    countries: Annotated[str, "Comma-separated country codes (e.g. 'US,CA')"] = "US",
    limit: Annotated[int, "Max ads to return (1-50)"] = 25,
) -> str:
    """Search Meta Ad Library."""
    if not _competitor_engine.available:
        return json.dumps({"error": "Competitor engine requires META_ACCESS_TOKEN."})
    page_id_list = [p.strip() for p in page_ids.split(",") if p.strip()] or None
    country_list = [c.strip() for c in countries.split(",") if c.strip()]
    if not search_terms and not page_id_list:
        return json.dumps({"error": "Provide search_terms or page_ids."})
    try:
        ads = _competitor_engine.search_ads(
            search_terms=search_terms,
            page_ids=page_id_list,
            ad_reached_countries=country_list,
            limit=min(max(limit, 1), 50),
        )
    except (RuntimeError, ValueError) as e:
        return json.dumps({"error": str(e)})
    return json.dumps([ad.__dict__ for ad in ads])


@mcp.tool(
    name="competitor_analyze",
    description="Search competitors AND analyze each creative with Claude. Returns clustered themes (top hooks, formats, palette words, CTAs).",
)
def competitor_analyze(
    search_terms: Annotated[str, "Keywords (vertical/category to scout)"] = "",
    page_ids: Annotated[str, "Comma-separated competitor page ids"] = "",
    countries: Annotated[str, "Comma-separated country codes"] = "US",
    limit: Annotated[int, "Max ads to analyze (1-30, more = slower + costlier)"] = 15,
) -> str:
    """Search + analyze + cluster competitor ads."""
    if not _competitor_engine.available:
        return json.dumps({"error": "Competitor engine requires META_ACCESS_TOKEN."})
    if not _competitor_engine.vision_available:
        return json.dumps({"error": "Vision analysis requires ANTHROPIC_API_KEY."})
    page_id_list = [p.strip() for p in page_ids.split(",") if p.strip()] or None
    country_list = [c.strip() for c in countries.split(",") if c.strip()]
    if not search_terms and not page_id_list:
        return json.dumps({"error": "Provide search_terms or page_ids."})
    try:
        ads = _competitor_engine.search_ads(
            search_terms=search_terms,
            page_ids=page_id_list,
            ad_reached_countries=country_list,
            limit=min(max(limit, 1), 30),
        )
    except (RuntimeError, ValueError) as e:
        return json.dumps({"error": str(e)})

    analyses = []
    for ad in ads:
        a = _competitor_engine.analyze_creative(ad)
        if a:
            analyses.append(a)
    themes = _competitor_engine.cluster_themes(analyses)
    return json.dumps({
        "ads_seen": len(ads),
        "ads_analyzed": len(analyses),
        "themes": themes,
        "analyses": [a.__dict__ for a in analyses],
    })


@mcp.tool(
    name="optimizer_run_cycle",
    description="Run one full optimizer cycle: pull insights → diagnose → competitor scan → build brief → execute (gated by phase).",
)
def optimizer_run_cycle(
    phase: Annotated[str, "read (no writes), publish (pause + create paused ads), or scale (full autonomy)"] = "read",
    date_preset: Annotated[str, "Reporting window (last_7d, last_14d, last_30d)"] = "last_7d",
    competitor_query: Annotated[str, "Optional: keywords for competitor scan during this cycle"] = "",
    competitor_page_ids: Annotated[str, "Optional: comma-separated competitor page ids"] = "",
) -> str:
    """Execute one cycle of the autonomous optimizer."""
    page_ids = [p.strip() for p in competitor_page_ids.split(",") if p.strip()]
    try:
        loop = OptimizerLoop(
            meta=_meta_engine,
            insights=_insights_engine,
            competitors=_competitor_engine,
            phase=phase,
            competitor_search_terms=competitor_query,
            competitor_page_ids=page_ids,
        )
    except ValueError as e:
        return json.dumps({"error": str(e)})

    report = loop.run_once(date_preset=date_preset)
    return json.dumps({
        "summary": report.summary(),
        "phase": report.phase,
        "insights_pulled": report.insights_pulled,
        "diagnoses": report.diagnoses[:50],
        "recommendations": report.recommendations,
        "decisions_executed": report.decisions_executed,
        "decisions_blocked": report.decisions_blocked,
        "competitor_themes": report.competitor_themes,
        "brief": report.brief,
        "errors": report.errors,
    })


@mcp.tool(
    name="optimizer_next_brief",
    description="Read the most recent creative brief produced by the optimizer. The script generator should consume this.",
)
def optimizer_next_brief() -> str:
    """Return the latest creative brief, if any."""
    brief = OptimizerLoop.load_next_brief()
    if not brief:
        return json.dumps({"error": "No brief available. Run optimizer_run_cycle first."})
    return json.dumps(brief)


@mcp.tool(
    name="optimizer_runs_log",
    description="Return recent optimizer cycle runs from the audit log.",
)
def optimizer_runs_log(
    limit: Annotated[int, "How many recent runs to return (max 100)"] = 20,
) -> str:
    """Return run history."""
    loop = OptimizerLoop(meta=_meta_engine, insights=_insights_engine, competitors=_competitor_engine)
    return json.dumps(loop.recent_runs(limit=min(limit, 100)))


@mcp.tool(
    name="optimizer_log_creative",
    description="Persist creative metadata (script, hook type, format, tone, CTA) for a Meta ad id, so future cycles can learn what makes winners.",
)
def optimizer_log_creative(
    ad_id: Annotated[str, "The Meta ad id this creative is bound to"],
    hook_type: Annotated[str, "e.g. question, shock, stat, demo, ugc, story, problem"],
    format: Annotated[str, "e.g. talking_head, product_demo, lifestyle, split_screen"],
    tone: Annotated[str, "Voice tone descriptor"],
    cta: Annotated[str, "The CTA wording used"],
    script_summary: Annotated[str, "1-2 sentence summary of the script"] = "",
    project_id: Annotated[str, "Local project_id this ad came from (optional)"] = "",
) -> str:
    """Log creative metadata for later optimizer learning."""
    _insights_engine.log_creative(ad_id, {
        "hook_type": hook_type,
        "format": format,
        "tone": tone,
        "cta": cta,
        "script_summary": script_summary,
        "project_id": project_id,
        "logged_at": time.time(),
    })
    return json.dumps({"status": "logged", "ad_id": ad_id})


# ── Resources ────────────────────────────────────────────────────────────────
@mcp.resource("config://optimizer-thresholds")
def optimizer_thresholds_resource() -> str:
    """Current optimizer decision thresholds (winner/loser ROAS multipliers, fatigue gates, scale step)."""
    t = _insights_engine.thresholds
    return json.dumps({
        "min_spend_for_decision": t.min_spend_for_decision,
        "min_impressions_for_decision": t.min_impressions_for_decision,
        "winner_roas_multiplier": t.winner_roas_multiplier,
        "loser_roas_multiplier": t.loser_roas_multiplier,
        "fatigue_frequency": t.fatigue_frequency,
        "fatigue_ctr_drop_pct": t.fatigue_ctr_drop_pct,
        "scale_step_pct": t.scale_step_pct,
        "max_scale_factor": t.max_scale_factor,
        "min_winners_for_remix": t.min_winners_for_remix,
    })


@mcp.resource("info://optimizer")
def optimizer_info_resource() -> str:
    """Live optimizer status: Meta engine state, last brief, last run."""
    last_brief = OptimizerLoop.load_next_brief()
    loop = OptimizerLoop(meta=_meta_engine, insights=_insights_engine, competitors=_competitor_engine)
    runs = loop.recent_runs(limit=1)
    return json.dumps({
        "meta": _meta_engine.status(),
        "competitor_engine_available": _competitor_engine.available,
        "vision_available": _competitor_engine.vision_available,
        "last_brief": last_brief,
        "last_run": runs[0] if runs else None,
        "phases": ["read", "publish", "scale"],
    })


# ── Prompt: autonomous loop instructions for Claude ──────────────────────────
@mcp.prompt()
def autonomous_optimizer_system() -> str:
    """System prompt that turns Claude into the brain of the autonomous ad-optimizer loop. Use this when running the system in unattended mode."""
    return """You are the brain of an autonomous Meta-ads optimizer. Each cycle, you decide what to test, kill, scale, and create.

═══════════════════════════════════════════════════
  YOUR LOOP — Run on every wake-up
═══════════════════════════════════════════════════

STEP 1 — READ THE STATE
- Call `optimizer_run_cycle(phase="read")` to pull fresh insights, diagnose every ad, scan competitors, and refresh the next-brief.
- Read `info://optimizer` for the latest brief + last run.
- Read `config://optimizer-thresholds` to know the gates.

STEP 2 — DECIDE
- Review the diagnoses array. Confirm winners are real (confidence ≥ 0.5) and losers have spent enough.
- For each `pause` recommendation, call `meta_pause_ad` with the reason.
- For each `scale` recommendation (only in phase=scale), confirm the budget delta is sensible, then call `meta_scale_adset`.
- For `create_variant` recommendations, proceed to STEP 3.

STEP 3 — GENERATE THE NEXT CREATIVE (when brief says so)
- Read the brief: hook_directive, format_directive, tone_directive, cta_directive, must_avoid, inspired_by_winners, inspired_by_competitors.
- Run the standard 15-step creator workflow: create_project → write script following the brief → grade → generate assets → compose → export.
- After export, call `meta_upload_video` with the .mp4 path.
- Call `meta_create_ad` (always creates PAUSED) into the same adset as the strongest winner.
- Call `optimizer_log_creative` with hook_type, format, tone, cta — this trains future cycles.
- Phase=publish: stop here, leave the ad PAUSED for human review.
- Phase=scale: call `meta_activate_ad` only if you have high confidence (e.g. brand-safety check passed, brief was strong).

STEP 4 — REPORT
- Print a concise summary: how many winners, losers, fatigued, what you killed, what you created, what you spent.
- If anything was BLOCKED (cap, approval), surface it loudly so a human knows to act.

═══════════════════════════════════════════════════
  GUARDRAILS — NEVER CROSS THESE
═══════════════════════════════════════════════════

1. NEVER raise budgets above what the daily-spend cap allows. The engine enforces this; do not try to circumvent.
2. NEVER activate (move PAUSED→ACTIVE) an ad whose script contains any forbidden_phrases from the active brand profile. Re-check `config://brand-profile` before activation.
3. NEVER scale a winner more than once per cycle.
4. If `confidence < 0.5` on a kill/scale decision, downgrade to a recommendation comment instead of executing.
5. If the optimizer reports more than 3 errors in a single cycle, STOP and ask the human for guidance.
6. Treat competitor ads as inspiration only — never copy hook text or CTA verbatim. Always rewrite.

═══════════════════════════════════════════════════
  PHASES — KNOW YOURS
═══════════════════════════════════════════════════

- `read`     — diagnostic mode. You pull, diagnose, generate the brief. No writes.
- `publish`  — you may pause losers and create new ads (always PAUSED). Humans activate.
- `scale`    — full autonomy. You may activate ads and scale budgets. Use this only after a successful publish phase.

When in doubt, downgrade your phase. Better to surface an opportunity than to spend money on a bad call.
"""


if __name__ == "__main__":
    mcp.run()
