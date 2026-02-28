"""Video composition and export engine using MoviePy."""

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from utils import get_video_duration

logger = logging.getLogger(__name__)

# ── Language & Font Configuration ──────────────────────────────────────────
FONTS_DIR = Path(__file__).parent / "fonts"

RTL_LANGUAGES = {"ar", "he", "fa", "ur"}

_BUNDLED_ARABIC_FONT = str(FONTS_DIR / "NotoSansArabic-Bold.ttf")

# System fonts with both Arabic AND Latin glyphs (needed for mixed text like
# "Death Wish Coffee — أقوى قهوة في العالم"). Arabic-only fonts like
# NotoSansArabic render English as squares (missing glyph tofu).
_DUAL_SCRIPT_CANDIDATES = [
    # macOS
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    # Linux
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    # Windows
    "C:/Windows/Fonts/arialuni.ttf",
    "C:/Windows/Fonts/seguibl.ttf",
]


def _find_dual_script_font() -> str:
    """Find a font with both Arabic and Latin glyphs.

    Falls back to the bundled NotoSansArabic if no dual-script font is found
    (English text will show as squares, but Arabic will work).
    """
    for path in _DUAL_SCRIPT_CANDIDATES:
        if Path(path).exists():
            return path
    logger.warning(
        "No dual-script font found — mixed Arabic+English text may render "
        "English as squares. Install Arial Unicode or Noto Sans."
    )
    return _BUNDLED_ARABIC_FONT


_ARABIC_DUAL_FONT: str = _find_dual_script_font()

LANGUAGE_FONT_MAP: dict[str, str] = {
    "ar": _ARABIC_DUAL_FONT,
    "he": _ARABIC_DUAL_FONT,
    "fa": _ARABIC_DUAL_FONT,
    "ur": _ARABIC_DUAL_FONT,
}


def _prepare_text_for_rendering(text: str, language: str) -> str:
    """Prepare text for rendering.

    For RTL languages, this is now a NO-OP — Pillow's HarfBuzz backend handles
    Arabic shaping (letter connections/ligatures) and bidi reordering natively
    when ``direction='rtl'`` is passed to ``draw.text()``.

    The previous approach (arabic-reshaper + python-bidi) converted text to
    Arabic Presentation Form codepoints, which bypassed the font's OpenType
    shaping tables and produced disconnected/garbled letters.

    Args:
        text: The text to prepare.
        language: Language code (e.g. "ar", "he", "fa").

    Returns:
        The text unchanged — shaping is handled by Pillow at render time.
    """
    # No manual reshaping needed — Pillow + HarfBuzz handles Arabic shaping
    # and bidi natively via the direction='rtl' parameter on draw.text().
    logger.debug("Text prep [%s]: %r", language, text)
    return text


def _get_font_for_language(language: str) -> str | None:
    """Get the font path for a given language. Returns None to use default."""
    font_path = LANGUAGE_FONT_MAP.get(language)
    if font_path and Path(font_path).exists():
        return font_path
    return None


# ── VideoComposer ──────────────────────────────────────────────────────────
class VideoComposer:
    """Composites scene images, voiceover, music, and text overlays into a final video."""

    def __init__(self, fps: int = 30) -> None:
        """Initialize the video composer.

        Args:
            fps: Default frames per second for output videos.
        """
        self.fps = fps

    def compose(
        self,
        timeline: list[dict],
        voiceover_path: str,
        music_path: str | None = None,
        music_volume: float = 0.3,
        aspect_ratio: str = "9:16",
        fps: int | None = None,
        output_path: str = "output.mp4",
        ken_burns_style: str = "random",
        duck_music: bool = True,
        language: str = "en",
    ) -> dict:
        """Composite a timeline of scene images with audio into a final video.

        Each scene in the timeline uses image_path (static image with Ken Burns effect).

        Args:
            timeline: List of scene dicts. Each must have 'image_path',
                      plus duration, transition_in, transition_duration,
                      and optional text_overlay.
            voiceover_path: Path to the voiceover audio file.
            music_path: Optional path to background music audio file.
            music_volume: Volume level for background music (0.0-1.0).
            aspect_ratio: Target aspect ratio (9:16, 1:1, 16:9).
            fps: Frames per second (uses instance default if not specified).
            output_path: Where to save the composed video.
            ken_burns_style: Ken Burns style for scene images — "zoom_in", "zoom_out",
                "pan_left", "pan_right", "diagonal", or "random" (cycles per scene).
            duck_music: If True, reduce music volume during voiceover segments.

        Returns:
            Dict with video_path, duration_seconds, resolution, and fps.
        """
        from moviepy import (
            AudioFileClip,
            CompositeAudioClip,
            CompositeVideoClip,
            ImageClip,
            VideoFileClip,
        )

        _check_ffmpeg()
        fps = fps or self.fps
        target_w, target_h = _resolution_from_aspect_ratio(aspect_ratio)

        # Pre-calculate master duration so the last scene is built with the
        # correct length (Ken Burns + text overlays need the final duration).
        vo_clip = AudioFileClip(voiceover_path)
        scenes_duration = sum(s["duration"] for s in timeline)
        master_duration = max(scenes_duration, vo_clip.duration)
        if scenes_duration < master_duration:
            gap = master_duration - scenes_duration
            logger.info(
                "Extending last scene by %.1fs to match voiceover duration (%.1fs → %.1fs)",
                gap, scenes_duration, master_duration,
            )
            timeline[-1] = {**timeline[-1], "duration": timeline[-1]["duration"] + gap}

        # Build scene clips (without transition effects — applied in phase 2)
        raw_scene_clips = []
        for i, scene in enumerate(timeline):
            duration = scene["duration"]

            video_clip_path = scene.get("video_path")
            img_path = scene.get("image_path")

            if video_clip_path and Path(video_clip_path).exists():
                # Scene is a stock video clip — use directly (no Ken Burns)
                raw_clip = VideoFileClip(video_clip_path)
                # Trim to scene duration
                if raw_clip.duration > duration:
                    raw_clip = raw_clip.subclipped(0, duration)
                elif raw_clip.duration < duration:
                    # Loop short clips to fill scene duration
                    from moviepy import vfx
                    raw_clip = raw_clip.with_effects([vfx.Loop(duration=duration)])
                # Resize to target resolution
                raw_clip = raw_clip.resized((target_w, target_h))
                clip = raw_clip.with_fps(fps)
            elif img_path and Path(img_path).exists():
                # Scene is a static image
                img = PILImage.open(img_path).convert("RGB")
                img = _smart_resize(img, target_w, target_h)
                img_array = np.array(img)
                clip = ImageClip(img_array).with_duration(duration).with_fps(fps)
                # Apply Ken Burns effect (subtle zoom/pan) for static images
                clip = _apply_ken_burns(clip, duration, variant=i, style=ken_burns_style)
            else:
                raise FileNotFoundError(
                    f"Scene {i}: no 'video_path' or 'image_path' found. "
                    f"Got video_path={video_clip_path}, image_path={img_path}"
                )

            # Add text overlay if present
            text_overlay = scene.get("text_overlay")
            if text_overlay:
                # Normalize: accept string or dict
                if isinstance(text_overlay, str):
                    text_overlay = {
                        "text": text_overlay,
                        "position": scene.get("text_overlay_position", "center"),
                    }
                if isinstance(text_overlay, dict) and text_overlay.get("text"):
                    clip = _add_text_overlay(clip, text_overlay, target_w, target_h, language=language)

            raw_scene_clips.append(clip)

        if not raw_scene_clips:
            raise ValueError("No scene clips to compose — timeline is empty.")

        # Apply transitions with proper clip overlapping to prevent flashing.
        # Instead of concatenate_videoclips (which places clips sequentially
        # with no overlap, causing black frames during fade-ins), we use
        # CompositeVideoClip with explicit start times and overlapping clips.
        scene_clips = list(raw_scene_clips)
        current_time = 0.0
        clip_starts = [0.0]

        for i in range(1, len(scene_clips)):
            scene = timeline[i]
            transition_in = scene.get("transition_in", "cut")
            transition_dur = scene.get("transition_duration", 0.5)
            prev_duration = scene_clips[i - 1].duration

            # Clamp transition duration to half the shorter clip
            max_trans = min(prev_duration, scene_clips[i].duration) * 0.5
            transition_dur = min(transition_dur, max_trans)

            overlap = 0.0
            if transition_in != "cut" and transition_dur > 0:
                if transition_in == "crossfade":
                    # Crossfade: both clips overlap, outgoing fades out while incoming fades in
                    overlap = transition_dur
                    scene_clips[i - 1] = scene_clips[i - 1].with_effects(
                        [_crossfade_out(transition_dur)]
                    )
                    scene_clips[i] = _apply_transition_in(
                        scene_clips[i], transition_in, transition_dur
                    )
                elif transition_in in ("slide_left", "slide_right", "zoom_in"):
                    # Slide/zoom: incoming clip moves OVER the outgoing clip.
                    # Do NOT fade out the outgoing — it stays fully visible
                    # underneath until the incoming clip covers it.
                    overlap = transition_dur
                    scene_clips[i] = _apply_transition_in(
                        scene_clips[i], transition_in, transition_dur
                    )
                elif transition_in == "fade_black":
                    # Fade through black: short crossfade with overlap to
                    # minimize visible black frames.
                    overlap = transition_dur * 0.5
                    scene_clips[i - 1] = scene_clips[i - 1].with_effects(
                        [_crossfade_out(transition_dur * 0.5)]
                    )
                    scene_clips[i] = scene_clips[i].with_effects(
                        [_crossfade_in(transition_dur * 0.5)]
                    )

            current_time = clip_starts[i - 1] + prev_duration - overlap
            clip_starts.append(current_time)

        # Set start times and build composite
        positioned_clips = []
        for i, clip in enumerate(scene_clips):
            positioned_clips.append(clip.with_start(clip_starts[i]))

        total_duration = clip_starts[-1] + scene_clips[-1].duration

        # Transition overlaps can shrink total_duration below the voiceover
        # length.  When that happens the audio gets clipped → voiceover cut
        # off, black screen at the end.  Fix: rebuild the last scene with
        # the extended duration (fresh clip, no stale crossfade_out effects).
        if total_duration < vo_clip.duration:
            gap = vo_clip.duration - total_duration
            logger.info(
                "Video (%.1fs) shorter than voiceover (%.1fs) after transitions — "
                "extending last scene by %.1fs",
                total_duration, vo_clip.duration, gap,
            )
            new_dur = scene_clips[-1].duration + gap
            last_idx = len(timeline) - 1
            last_scene = timeline[last_idx]

            # Rebuild last scene clip from scratch with the extended duration
            # so Ken Burns and text overlays use the correct duration.
            last_video_path = last_scene.get("video_path")
            last_img_path = last_scene.get("image_path")
            if last_video_path and Path(last_video_path).exists():
                from moviepy import vfx
                rebuilt = VideoFileClip(last_video_path)
                if rebuilt.duration > new_dur:
                    rebuilt = rebuilt.subclipped(0, new_dur)
                elif rebuilt.duration < new_dur:
                    rebuilt = rebuilt.with_effects([vfx.Loop(duration=new_dur)])
                rebuilt = rebuilt.resized((target_w, target_h)).with_fps(fps)
            elif last_img_path and Path(last_img_path).exists():
                img = PILImage.open(last_img_path).convert("RGB")
                img = _smart_resize(img, target_w, target_h)
                rebuilt = ImageClip(np.array(img)).with_duration(new_dur).with_fps(fps)
                rebuilt = _apply_ken_burns(rebuilt, new_dur, variant=last_idx, style=ken_burns_style)
            else:
                # Fallback: just extend duration (may show freeze frame)
                rebuilt = scene_clips[-1].with_duration(new_dur)

            # Re-add text overlay if present
            text_overlay = last_scene.get("text_overlay")
            if text_overlay:
                if isinstance(text_overlay, str):
                    text_overlay = {"text": text_overlay, "position": last_scene.get("text_overlay_position", "center")}
                if isinstance(text_overlay, dict) and text_overlay.get("text"):
                    rebuilt = _add_text_overlay(rebuilt, text_overlay, target_w, target_h, language=language)

            positioned_clips[-1] = rebuilt.with_start(clip_starts[-1])
            total_duration = clip_starts[-1] + new_dur

        video = CompositeVideoClip(
            positioned_clips, size=(target_w, target_h)
        ).with_duration(total_duration)

        # Add voiceover audio
        audio_tracks = [vo_clip]

        # Add background music if provided
        if music_path and Path(music_path).exists():
            music_clip = AudioFileClip(music_path)
            # Trim or loop music to match video duration
            if music_clip.duration > video.duration:
                music_clip = music_clip.subclipped(0, video.duration)
            music_clip = music_clip.with_volume_scaled(music_volume)

            # Apply audio ducking — reduce music during voiceover
            if duck_music:
                music_clip = _apply_audio_ducking(music_clip, vo_clip)

            audio_tracks.append(music_clip)

        # Mix audio tracks
        if len(audio_tracks) > 1:
            mixed_audio = CompositeAudioClip(audio_tracks)
        else:
            mixed_audio = audio_tracks[0]

        # Trim audio only if it genuinely exceeds video (should not happen
        # after the extension above, but kept as a safety net).
        if mixed_audio.duration and mixed_audio.duration > video.duration:
            mixed_audio = mixed_audio.subclipped(0, video.duration)

        video = video.with_audio(mixed_audio)

        # Write output
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Writing composed video to %s...", output_path)
        video.write_videofile(
            str(out),
            codec="libx264",
            audio_codec="aac",
            fps=fps,
            logger=None,
        )

        # Save duration before closing clips
        final_duration = float(video.duration)

        # Clean up
        video.close()
        vo_clip.close()
        for clip in scene_clips:
            clip.close()

        return {
            "video_path": str(out),
            "duration_seconds": round(final_duration, 2),
            "resolution": f"{target_w}x{target_h}",
            "fps": fps,
        }

    def add_subtitles(
        self,
        video_path: str,
        word_timestamps: list[dict],
        output_path: str,
        style: dict | None = None,
        mode: str = "sentence",
        language: str = "en",
    ) -> dict:
        """Add subtitles to a video using word timestamps.

        Args:
            video_path: Path to the input video.
            word_timestamps: List of dicts with word, start, and end times.
            output_path: Where to save the subtitled video.
            style: Optional subtitle style dict (font_size, color, bg_color, position).
            mode: Subtitle mode — 'word-highlight' or 'sentence'.
            language: Language code for font selection and RTL handling.

        Returns:
            Dict with video_path.
        """
        from moviepy import CompositeVideoClip, VideoFileClip

        _check_ffmpeg()
        default_style = {
            "font_size": 40,
            "color": "white",
            "bg_color": "black",
            "position": "bottom",
        }
        if style:
            default_style.update(style)

        video = VideoFileClip(video_path)
        is_rtl = language in RTL_LANGUAGES
        subtitle_clips = []

        if mode == "word-highlight":
            # Show each word individually
            for ts in word_timestamps:
                word = _prepare_text_for_rendering(ts["word"], language)
                start = ts["start"]
                end = ts["end"]
                duration = max(end - start, 0.05)

                bar_rgba = _render_text_bar(
                    word, default_style["font_size"], video.w,
                    color=default_style["color"], language=language,
                )
                clip = _subtitle_clip_from_rgba(
                    bar_rgba, duration, start, video.w, video.h,
                    position=default_style["position"], is_rtl=is_rtl,
                )
                subtitle_clips.append(clip)
        else:
            # Sentence mode: group words into chunks and display
            chunks = _group_words_into_chunks(word_timestamps, max_words=6)
            for chunk in chunks:
                text = " ".join(w["word"] for w in chunk)
                text = _prepare_text_for_rendering(text, language)
                start = chunk[0]["start"]
                end = chunk[-1]["end"]
                duration = max(end - start, 0.1)

                bar_rgba = _render_text_bar(
                    text, default_style["font_size"], video.w,
                    color=default_style["color"], language=language,
                )
                clip = _subtitle_clip_from_rgba(
                    bar_rgba, duration, start, video.w, video.h,
                    position=default_style["position"], is_rtl=is_rtl,
                )
                subtitle_clips.append(clip)

        final = CompositeVideoClip([video, *subtitle_clips])

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        final.write_videofile(
            str(out),
            codec="libx264",
            audio_codec="aac",
            fps=video.fps,
            logger=None,
        )
        final.close()
        video.close()

        return {"video_path": str(out)}

    def add_watermark(
        self,
        video_path: str,
        watermark_image_path: str,
        position: str = "bottom_right",
        opacity: float = 0.5,
        output_path: str = "watermarked.mp4",
    ) -> dict:
        """Overlay a watermark image on a video.

        Args:
            video_path: Path to the input video.
            watermark_image_path: Path to the watermark image.
            position: Watermark position (top_left, top_right, bottom_left, bottom_right, center).
            opacity: Watermark opacity (0.0-1.0).
            output_path: Where to save the watermarked video.

        Returns:
            Dict with video_path.
        """
        from moviepy import CompositeVideoClip, ImageClip, VideoFileClip

        _check_ffmpeg()
        video = VideoFileClip(video_path)

        # Load watermark and scale to ~15% of video width
        wm_img = PILImage.open(watermark_image_path).convert("RGBA")
        max_wm_w = int(video.w * 0.15)
        ratio = max_wm_w / wm_img.width
        wm_img = wm_img.resize(
            (max_wm_w, int(wm_img.height * ratio)), PILImage.LANCZOS
        )
        wm_array = np.array(wm_img)

        wm_clip = (
            ImageClip(wm_array)
            .with_duration(video.duration)
            .with_opacity(opacity)
        )

        # Position mapping
        margin = 20
        pos_map = {
            "top_left": (margin, margin),
            "top_right": (video.w - max_wm_w - margin, margin),
            "bottom_left": (margin, video.h - wm_img.height - margin),
            "bottom_right": (video.w - max_wm_w - margin, video.h - wm_img.height - margin),
            "center": ("center", "center"),
        }
        wm_clip = wm_clip.with_position(pos_map.get(position, pos_map["bottom_right"]))

        final = CompositeVideoClip([video, wm_clip])

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        final.write_videofile(
            str(out),
            codec="libx264",
            audio_codec="aac",
            fps=video.fps,
            logger=None,
        )
        final.close()
        video.close()

        return {"video_path": str(out)}


# ── VideoExporter ──────────────────────────────────────────────────────────
class VideoExporter:
    """Export videos optimized for specific social media platforms.

    Supports hardware-accelerated encoding when available (NVENC, VideoToolbox, VAAPI).
    Falls back to software encoding (libx264) automatically.
    """

    PRESETS: dict[str, dict] = {
        "tiktok": {"width": 1080, "height": 1920, "codec": "libx264", "bitrate": "8M", "format": "mp4", "fps": 30},
        "instagram_reel": {"width": 1080, "height": 1920, "codec": "libx264", "bitrate": "8M", "format": "mp4", "fps": 30},
        "instagram_feed": {"width": 1080, "height": 1080, "codec": "libx264", "bitrate": "8M", "format": "mp4", "fps": 30},
        "instagram_story": {"width": 1080, "height": 1920, "codec": "libx264", "bitrate": "8M", "format": "mp4", "fps": 30},
        "youtube": {"width": 1920, "height": 1080, "codec": "libx264", "bitrate": "12M", "format": "mp4", "fps": 30},
    }

    QUALITY_BITRATES: dict[str, str] = {
        "draft": "4M",
        "standard": "8M",
        "high": "12M",
    }

    def __init__(self) -> None:
        """Initialize VideoExporter and detect hardware encoders."""
        self._hw_encoder: str | None = None
        self._hw_encoder_detected = False

    def _detect_hw_encoder(self) -> str | None:
        """Detect available hardware H.264 encoders. Caches the result for the session."""
        if self._hw_encoder_detected:
            return self._hw_encoder

        self._hw_encoder_detected = True

        if shutil.which("ffmpeg") is None:
            return None

        try:
            result = subprocess.run(
                ["ffmpeg", "-encoders"],
                capture_output=True, text=True, timeout=10,
            )
            encoders_output = result.stdout
        except Exception:
            return None

        # Check for hardware encoders in priority order
        hw_encoders = [
            ("h264_nvenc", "NVIDIA NVENC"),
            ("h264_videotoolbox", "Apple VideoToolbox"),
            ("h264_vaapi", "VAAPI"),
        ]

        for encoder, name in hw_encoders:
            if encoder in encoders_output:
                # Verify the encoder actually works with a quick probe
                if self._verify_encoder(encoder):
                    self._hw_encoder = encoder
                    logger.info("Hardware encoder detected: %s (%s)", encoder, name)
                    return self._hw_encoder

        logger.info("No hardware encoder available, using software encoding (libx264)")
        return None

    @staticmethod
    def _verify_encoder(encoder: str) -> bool:
        """Verify a hardware encoder works by running a minimal encode test."""
        try:
            result = subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "nullsrc=s=64x64:d=0.1",
                    "-c:v", encoder, "-f", "null", "-",
                ],
                capture_output=True, text=True, timeout=10,
            )
            return result.returncode == 0
        except Exception:
            return False

    def get_hw_encoder_info(self) -> dict:
        """Return information about the detected hardware encoder."""
        encoder = self._detect_hw_encoder()
        encoder_names = {
            "h264_nvenc": "NVIDIA NVENC (GPU accelerated)",
            "h264_videotoolbox": "Apple VideoToolbox (GPU accelerated)",
            "h264_vaapi": "VAAPI (GPU accelerated)",
        }
        return {
            "encoder": encoder or "libx264",
            "name": encoder_names.get(encoder, "libx264 (software)") if encoder else "libx264 (software)",
            "hardware_accelerated": encoder is not None,
        }

    def export(
        self,
        video_path: str,
        platform: str,
        output_dir: str,
        quality: str = "standard",
    ) -> dict:
        """Export a video optimized for a specific platform.

        Uses hardware-accelerated encoding when available (NVENC, VideoToolbox, VAAPI),
        with automatic fallback to software encoding.

        Args:
            video_path: Path to the source video.
            platform: Target platform (tiktok, instagram_reel, instagram_feed, instagram_story, youtube).
            output_dir: Directory to save the exported video.
            quality: Quality preset (draft, standard, high).

        Returns:
            Dict with platform, path, resolution, codec, size_mb, duration_seconds, encoder_used.
        """
        _check_ffmpeg()

        preset = self.PRESETS.get(platform)
        if not preset:
            raise ValueError(f"Unknown platform: {platform}. Available: {', '.join(self.PRESETS.keys())}")

        bitrate = self.QUALITY_BITRATES.get(quality, self.QUALITY_BITRATES["standard"])
        w, h = preset["width"], preset["height"]
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{platform}_{w}x{h}.mp4"

        # Detect hardware encoder
        hw_encoder = self._detect_hw_encoder()
        codec = hw_encoder or preset["codec"]

        # Build FFmpeg command
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black",
            "-c:v", codec,
            "-b:v", bitrate,
            "-c:a", "aac",
            "-b:a", "128k",
            "-r", str(preset["fps"]),
            "-movflags", "+faststart",
            str(out_file),
        ]

        encoder_label = codec
        logger.info("Exporting for %s (%dx%d, %s, encoder: %s)...", platform, w, h, bitrate, codec)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        # If hardware encoding fails, retry with software encoding
        if result.returncode != 0 and hw_encoder:
            logger.warning(
                "Hardware encoder %s failed, retrying with libx264: %s",
                hw_encoder, result.stderr[:200],
            )
            cmd[cmd.index(hw_encoder)] = "libx264"
            encoder_label = "libx264 (fallback from " + hw_encoder + ")"
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg export failed: {result.stderr[:500]}")

        # Get file size and duration
        size_mb = round(out_file.stat().st_size / (1024 * 1024), 2)
        duration = get_video_duration(str(out_file))

        return {
            "platform": platform,
            "path": str(out_file),
            "resolution": f"{w}x{h}",
            "codec": preset["codec"],
            "encoder_used": encoder_label,
            "size_mb": size_mb,
            "duration_seconds": round(duration, 2),
        }

    def export_all(
        self,
        video_path: str,
        output_dir: str,
        quality: str = "standard",
    ) -> list[dict]:
        """Export a video for all supported platforms.

        Args:
            video_path: Path to the source video.
            output_dir: Directory to save the exported videos.
            quality: Quality preset (draft, standard, high).

        Returns:
            List of export result dicts.
        """
        results = []
        for platform in self.PRESETS:
            try:
                result = self.export(video_path, platform, output_dir, quality)
                results.append(result)
            except Exception as e:
                logger.error("Failed to export for %s: %s", platform, e)
                results.append({"platform": platform, "error": str(e)})
        return results

    def get_thumbnail(
        self,
        video_path: str,
        timestamp_seconds: float,
        output_path: str,
    ) -> dict:
        """Extract a single frame from a video at the given timestamp.

        Args:
            video_path: Path to the video file.
            timestamp_seconds: Time in seconds to extract the frame.
            output_path: Where to save the thumbnail PNG.

        Returns:
            Dict with image_path.
        """
        from moviepy import VideoFileClip

        _check_ffmpeg()
        video = VideoFileClip(video_path)

        # Clamp timestamp to video duration
        t = min(timestamp_seconds, video.duration - 0.01)
        t = max(t, 0)

        frame = video.get_frame(t)
        video.close()

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        img = PILImage.fromarray(frame)
        img.save(str(out), "PNG")

        return {"image_path": str(out)}


# ── Helper Functions ───────────────────────────────────────────────────────
def _check_ffmpeg() -> None:
    """Check that FFmpeg is installed. Raises RuntimeError if not found."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg is required for video operations. "
            "Install with: brew install ffmpeg (Mac) or sudo apt install ffmpeg (Linux)"
        )


def _resolution_from_aspect_ratio(aspect_ratio: str) -> tuple[int, int]:
    """Map aspect ratio string to pixel dimensions."""
    mapping = {
        "9:16": (1080, 1920),
        "1:1": (1080, 1080),
        "16:9": (1920, 1080),
    }
    return mapping.get(aspect_ratio, (1080, 1920))


def _smart_resize(img: PILImage.Image, target_w: int, target_h: int) -> PILImage.Image:
    """Resize and crop an image to fit target dimensions (center crop)."""
    src_ratio = img.width / img.height
    tgt_ratio = target_w / target_h

    if src_ratio > tgt_ratio:
        # Image is wider — scale by height, crop width
        new_h = target_h
        new_w = int(img.width * (target_h / img.height))
    else:
        # Image is taller — scale by width, crop height
        new_w = target_w
        new_h = int(img.height * (target_w / img.width))

    img = img.resize((new_w, new_h), PILImage.LANCZOS)

    # Center crop
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    img = img.crop((left, top, left + target_w, top + target_h))

    return img


_KEN_BURNS_STYLES = ["zoom_in", "zoom_out", "pan_left", "pan_right", "diagonal"]


def _apply_ken_burns(clip, duration: float, variant: int = 0, style: str | None = None):
    """Apply a Ken Burns effect to an image clip.

    Args:
        clip: The image clip to apply the effect to.
        duration: Duration of the clip in seconds.
        variant: Scene index — used to auto-select style when style is None or "random".
        style: Ken Burns style — "zoom_in", "zoom_out", "pan_left", "pan_right",
               "diagonal", or "random". None defaults to cycling through styles.
    """
    if style == "random" or style is None:
        effect_name = _KEN_BURNS_STYLES[variant % len(_KEN_BURNS_STYLES)]
    else:
        effect_name = style if style in _KEN_BURNS_STYLES else "zoom_in"

    def ken_burns_transform(get_frame, t):
        frame = get_frame(t)
        h, w = frame.shape[:2]
        # Clamp progress to [0, 1] so extending the clip beyond its original
        # duration just holds the final Ken Burns position (no out-of-bounds crop).
        progress = min(1.0, t / duration) if duration > 0 else 0

        if effect_name == "zoom_in":
            scale = 1.0 + 0.05 * progress
            new_w = int(w / scale)
            new_h = int(h / scale)
            x_offset = (w - new_w) // 2
            y_offset = (h - new_h) // 2
        elif effect_name == "zoom_out":
            scale = 1.05 - 0.05 * progress
            new_w = int(w / scale)
            new_h = int(h / scale)
            x_offset = (w - new_w) // 2
            y_offset = (h - new_h) // 2
        elif effect_name == "pan_left":
            scale = 1.05
            new_w = int(w / scale)
            new_h = int(h / scale)
            max_x_offset = w - new_w
            x_offset = int(max_x_offset * (1.0 - progress))
            y_offset = (h - new_h) // 2
        elif effect_name == "pan_right":
            scale = 1.05
            new_w = int(w / scale)
            new_h = int(h / scale)
            max_x_offset = w - new_w
            x_offset = int(max_x_offset * progress)
            y_offset = (h - new_h) // 2
        else:
            # diagonal: drift from top-left to bottom-right
            scale = 1.08
            new_w = int(w / scale)
            new_h = int(h / scale)
            max_x = w - new_w
            max_y = h - new_h
            x_offset = int(max_x * progress)
            y_offset = int(max_y * progress)

        cropped = frame[y_offset:y_offset + new_h, x_offset:x_offset + new_w]
        img = PILImage.fromarray(cropped)
        img = img.resize((w, h), PILImage.LANCZOS)
        return np.array(img)

    return clip.transform(ken_burns_transform)


def _apply_audio_ducking(music_clip, voiceover_clip, duck_level: float = 0.3, fade_dur: float = 0.1):
    """Reduce music volume during voiceover segments.

    Analyzes the voiceover to detect non-silent regions, then applies a volume
    envelope to the music that ducks (reduces) during speech.

    Args:
        music_clip: The background music AudioFileClip.
        voiceover_clip: The voiceover AudioFileClip.
        duck_level: Volume multiplier during speech (0.3 = 30% of original).
        fade_dur: Duration of volume transition fades in seconds.
    """
    vo_duration = voiceover_clip.duration
    sample_rate = 44100

    # Sample voiceover to detect speech regions
    try:
        vo_frames = voiceover_clip.to_soundarray(fps=sample_rate)
    except Exception:
        return music_clip

    # Compute RMS energy in 50ms windows
    window_size = int(0.05 * sample_rate)
    silence_threshold = 0.01
    n_windows = len(vo_frames) // window_size

    # Build per-window speech mask
    speech_mask = []
    for i in range(n_windows):
        chunk = vo_frames[i * window_size:(i + 1) * window_size]
        rms = np.sqrt(np.mean(chunk ** 2))
        speech_mask.append(rms > silence_threshold)

    if not any(speech_mask):
        return music_clip

    # Build volume envelope for music (vectorized — t may be a numpy array)
    def volume_filter(get_frame, t):
        frame = get_frame(t)
        t_arr = np.atleast_1d(t)

        # Build per-sample gain array
        gains = np.ones(t_arr.shape, dtype=np.float64)
        for idx, t_val in enumerate(t_arr.flat):
            if t_val >= vo_duration:
                continue  # No ducking beyond voiceover length
            window_idx = min(int(t_val / 0.05), len(speech_mask) - 1)
            look_ahead = int(fade_dur / 0.05)
            is_speech = any(
                speech_mask[max(0, min(j, len(speech_mask) - 1))]
                for j in range(window_idx - look_ahead, window_idx + look_ahead + 1)
            )
            if is_speech:
                gains.flat[idx] = duck_level

        # Apply gains — reshape to broadcast over audio channels
        if frame.ndim == 1:
            return frame * gains
        # frame shape: (n_samples, n_channels), gains shape: (n_samples,)
        return frame * gains.reshape(-1, 1)

    return music_clip.transform(volume_filter, keep_duration=True)


def _apply_transition_in(clip, transition_type: str, duration: float):
    """Apply a transition-in effect to a clip."""
    if transition_type == "crossfade":
        return clip.with_effects([_crossfade_in(duration)])
    elif transition_type == "fade_black":
        return clip.with_effects([_crossfade_in(duration)])
    elif transition_type == "slide_left":
        return _slide_transition(clip, duration, direction="left")
    elif transition_type == "slide_right":
        return _slide_transition(clip, duration, direction="right")
    elif transition_type == "zoom_in":
        return _zoom_in_transition(clip, duration)
    return clip


def _slide_transition(clip, duration: float, direction: str = "left"):
    """Apply a slide-in transition: the clip slides into view over the given duration.

    For 'left', the clip starts off-screen to the right and slides left into place.
    For 'right', the clip starts off-screen to the left and slides right into place.
    """
    w = clip.w

    def slide_position(t):
        if t < duration:
            progress = t / duration
            # Ease-out cubic for smooth deceleration
            progress = 1.0 - (1.0 - progress) ** 3
            if direction == "left":
                return (int(w * (1.0 - progress)), 0)
            else:
                return (int(-w * (1.0 - progress)), 0)
        return (0, 0)

    return clip.with_position(slide_position)


def _zoom_in_transition(clip, duration: float):
    """Apply a zoom-in transition: the clip starts slightly zoomed out and scales to fill the frame.

    Uses a blurred background instead of black borders for a professional look.
    """
    from PIL import ImageFilter

    def zoom_transform(get_frame, t):
        frame = get_frame(t)
        if t >= duration:
            return frame
        h, w = frame.shape[:2]
        progress = t / duration
        # Ease-out cubic for smooth deceleration
        progress = 1.0 - (1.0 - progress) ** 3
        # Scale from 0.7x to 1.0x (subtler zoom — 0.3x was too extreme)
        scale = 0.7 + 0.3 * progress
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        img = PILImage.fromarray(frame)
        small = img.resize((new_w, new_h), PILImage.LANCZOS)
        # Use a heavily blurred version of the frame as background (not black)
        canvas = img.filter(ImageFilter.GaussianBlur(radius=30))
        paste_x = (w - new_w) // 2
        paste_y = (h - new_h) // 2
        canvas.paste(small, (paste_x, paste_y))
        return np.array(canvas)

    return clip.transform(zoom_transform)


def _crossfade_in(duration: float):
    """Create a crossfade-in effect."""
    from moviepy.video.fx import CrossFadeIn
    return CrossFadeIn(duration)


def _crossfade_out(duration: float):
    """Create a crossfade-out effect."""
    from moviepy.video.fx import CrossFadeOut
    return CrossFadeOut(duration)


def _sanitize_color(color: str, fallback: str = "white") -> str:
    """Sanitize a color value for MoviePy/Pillow compatibility.

    Accepts named colors, hex codes, and rgb() format.
    Rejects rgba(), CSS opacity syntax, and other unsupported formats.
    """
    if not isinstance(color, str):
        return fallback
    color = color.strip()
    # Reject rgba() and opacity syntax — Pillow doesn't support them
    if color.startswith("rgba(") or "@" in color:
        # Extract the base color if possible
        if color.startswith("rgba("):
            # rgba(0,0,0,0.7) → rgb(0,0,0)
            inner = color[5:].rstrip(")")
            parts = [p.strip() for p in inner.split(",")]
            if len(parts) >= 3:
                return f"rgb({parts[0]},{parts[1]},{parts[2]})"
        if "@" in color:
            return color.split("@")[0].strip()
        return fallback
    return color


def _find_bold_font() -> str | None:
    """Find a bold/heavy system font suitable for video overlays."""
    candidates = [
        # macOS
        "/System/Library/Fonts/SFCompact.ttf",          # SF Compact Black
        "/System/Library/Fonts/Helvetica.ttc",           # Helvetica (Regular, but wide)
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        # Windows
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/impact.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


_BOLD_FONT: str | None = _find_bold_font()


def _render_text_bar(
    text: str, font_size: int, video_w: int, color: str = "white",
    language: str = "en",
) -> np.ndarray:
    """Render text with a semi-transparent background bar using Pillow.

    Returns an RGBA numpy array ready for compositing.
    """
    from PIL import ImageDraw, ImageFont

    # Select font based on language
    lang_font = _get_font_for_language(language)
    font_path = lang_font or _BOLD_FONT

    # Load font
    try:
        font = ImageFont.truetype(font_path, size=font_size) if font_path else ImageFont.load_default(size=font_size)
    except Exception:
        font = ImageFont.load_default(size=font_size)

    # Use Pillow's native direction parameter for RTL languages.
    # HarfBuzz handles Arabic shaping (letter connections) and bidi reordering.
    direction = "rtl" if language in RTL_LANGUAGES else None
    text_kwargs: dict = {"font": font, "stroke_width": 2}
    if direction:
        text_kwargs["direction"] = direction

    # Measure text with stroke accounted for
    stroke_w = 2
    pad_x, pad_y = 48, 24
    max_text_w = video_w - 2 * pad_x - 40  # max text width that fits comfortably
    min_font_size = 20

    dummy = PILImage.new("RGBA", (1, 1))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, **text_kwargs)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # Auto-reduce font size if text is wider than available space
    while text_w > max_text_w and font_size > min_font_size:
        font_size = max(min_font_size, font_size - 2)
        try:
            font = ImageFont.truetype(font_path, size=font_size) if font_path else ImageFont.load_default(size=font_size)
        except Exception:
            font = ImageFont.load_default(size=font_size)
        text_kwargs["font"] = font
        bbox = draw.textbbox((0, 0), text, **text_kwargs)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

    if text_w > max_text_w:
        logger.warning("Text still exceeds available width after font reduction to %dpx", font_size)

    # Build canvas: text + generous padding for the bar
    bar_w = text_w + pad_x * 2
    bar_h = text_h + pad_y * 2
    # Clamp to video width (last-resort safety net)
    bar_w = min(bar_w, video_w - 40)

    canvas = PILImage.new("RGBA", (bar_w, bar_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # Draw semi-transparent rounded background (high opacity for contrast)
    radius = min(bar_h // 3, 18)
    draw.rounded_rectangle(
        [(0, 0), (bar_w - 1, bar_h - 1)],
        radius=radius,
        fill=(0, 0, 0, 200),
    )

    # Draw text centered on the bar — single call with stroke
    tx = (bar_w - text_w) // 2 - bbox[0]
    ty = (bar_h - text_h) // 2 - bbox[1]
    draw.text(
        (tx, ty), text, font=font,
        fill=color, stroke_width=stroke_w, stroke_fill=(0, 0, 0, 200),
        **({"direction": direction} if direction else {}),
    )

    return np.array(canvas)


def _add_text_overlay(clip, overlay: dict, video_w: int, video_h: int, language: str = "en"):
    """Add a text overlay to a clip with a semi-transparent background bar."""
    from moviepy import CompositeVideoClip, ImageClip

    text = overlay.get("text", "")
    position = overlay.get("position", "center")
    default_font_size = max(52, video_w // 12)
    font_size = overlay.get("font_size", default_font_size)
    color = _sanitize_color(overlay.get("color", "white"), "white")
    start_time = overlay.get("start_time", 0)
    end_time = overlay.get("end_time", clip.duration)

    # Apply RTL text processing for Arabic and similar languages
    text = _prepare_text_for_rendering(text, language)

    try:
        bar_rgba = _render_text_bar(text, font_size, video_w, color, language=language)
    except Exception as e:
        logger.warning("Text overlay render failed: %s — skipping", e)
        return clip

    duration = min(end_time, clip.duration) - start_time
    if duration <= 0:
        return clip

    bar_h, bar_w = bar_rgba.shape[:2]

    # Create RGB + mask ImageClips from the RGBA array
    rgb = bar_rgba[:, :, :3]
    alpha = bar_rgba[:, :, 3].astype(np.float64) / 255.0

    bar_clip = ImageClip(rgb).with_duration(duration).with_start(start_time)
    mask_clip = ImageClip(alpha, is_mask=True).with_duration(duration).with_start(start_time)
    bar_clip = bar_clip.with_mask(mask_clip)

    # Position: center horizontally, map vertical by keyword
    is_rtl = language in RTL_LANGUAGES
    x = (video_w - bar_w) // 2  # center works for both RTL and LTR
    y_map = {
        "top": int(video_h * 0.06),
        "center": int(video_h * 0.45) - bar_h // 2,
        "bottom": int(video_h * 0.78),
    }
    y = y_map.get(position, y_map["center"])
    bar_clip = bar_clip.with_position((x, y))

    return CompositeVideoClip([clip, bar_clip])


def _subtitle_clip_from_rgba(
    bar_rgba: np.ndarray, duration: float, start: float,
    video_w: int, video_h: int, position: str = "bottom", is_rtl: bool = False,
):
    """Create a positioned subtitle ImageClip from an RGBA array.

    Args:
        bar_rgba: RGBA numpy array from _render_text_bar.
        duration: Display duration in seconds.
        start: Start time in seconds.
        video_w: Video width.
        video_h: Video height.
        position: Vertical position keyword (top, center, bottom).
        is_rtl: Whether the text is RTL (affects horizontal alignment).
    """
    from moviepy import ImageClip

    bar_h, bar_w = bar_rgba.shape[:2]

    rgb = bar_rgba[:, :, :3]
    alpha = bar_rgba[:, :, 3].astype(np.float64) / 255.0

    bar_clip = ImageClip(rgb).with_duration(duration).with_start(start)
    mask_clip = ImageClip(alpha, is_mask=True).with_duration(duration).with_start(start)
    bar_clip = bar_clip.with_mask(mask_clip)

    # Center horizontally (works for both RTL and LTR)
    x = (video_w - bar_w) // 2
    y_map = {
        "top": int(video_h * 0.06),
        "center": int(video_h * 0.45) - bar_h // 2,
        "bottom": int(video_h * 0.85),
    }
    y = y_map.get(position, y_map["bottom"])
    bar_clip = bar_clip.with_position((x, y))

    return bar_clip


def _group_words_into_chunks(timestamps: list[dict], max_words: int = 6) -> list[list[dict]]:
    """Group word timestamps into display chunks."""
    chunks = []
    current_chunk: list[dict] = []
    for ts in timestamps:
        current_chunk.append(ts)
        if len(current_chunk) >= max_words:
            chunks.append(current_chunk)
            current_chunk = []
    if current_chunk:
        chunks.append(current_chunk)
    return chunks


def _get_video_duration(path: str) -> float:
    """Get the duration of a video file in seconds."""
    try:
        from moviepy import VideoFileClip
        clip = VideoFileClip(path)
        duration = clip.duration
        clip.close()
        return duration
    except Exception:
        return 0.0
