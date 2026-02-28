"""Quality gate grading engines for the AdVideo pipeline."""

import json
import logging
import os
import re
import subprocess
import unicodedata
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Language-specific WPM ranges for voiceover grading ───────────────────────
# Natural ad-read pacing varies by language. English default: 130-170 WPM.
LANGUAGE_WPM_RANGES: dict[str, tuple[int, int]] = {
    "en": (130, 170),
    "ar": (100, 140),
    "he": (110, 150),
    "fa": (100, 140),
    "ur": (100, 140),
    "zh": (80, 120),
    "ja": (80, 120),
    "ko": (90, 130),
    "de": (120, 160),
    "fr": (120, 160),
    "es": (130, 170),
    "pt": (130, 170),
    "it": (120, 160),
    "ru": (110, 150),
    "hi": (110, 150),
    "tr": (120, 160),
}

# Arabic/Farsi/Urdu text normalization patterns (for transcription comparison)
_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")  # tashkeel + superscript alef
_ARABIC_TATWEEL = re.compile(r"\u0640")  # kashida
_HAMZA_MAP = str.maketrans({
    "\u0623": "\u0627",  # أ → ا
    "\u0625": "\u0627",  # إ → ا
    "\u0622": "\u0627",  # آ → ا
    "\u0624": "\u0648",  # ؤ → و
    "\u0626": "\u064A",  # ئ → ي
})


def _normalize_arabic_text(text: str) -> str:
    """Normalize Arabic/Farsi/Urdu text for comparison.

    Strips diacritics (tashkeel), normalizes hamza variants, and removes
    tatweel (kashida). Whisper output typically lacks these marks, so raw
    comparison against the original script fails.
    """
    text = _ARABIC_DIACRITICS.sub("", text)
    text = text.translate(_HAMZA_MAP)
    text = _ARABIC_TATWEEL.sub("", text)
    return text


# Languages that need Arabic text normalization before comparison
_ARABIC_SCRIPT_LANGUAGES = {"ar", "fa", "ur"}


# ── Voiceover Grader ──────────────────────────────────────────────────────────
class VoiceoverGrader:
    """Evaluate voiceover quality using transcription and audio analysis.

    Uses OpenAI Whisper API for transcription (preferred) or faster-whisper
    as a local fallback. Uses pydub/wave for audio analysis.

    Supports language-aware grading: per-language WPM ranges, Arabic text
    normalization for transcription comparison, and language hints for Whisper.
    """

    # Target WPM range for ad voiceovers (English default)
    WPM_MIN = 130
    WPM_MAX = 170

    # Silence ratio target (5-15% for natural speech)
    SILENCE_MIN = 0.05
    SILENCE_MAX = 0.15

    # Pass threshold
    PASS_THRESHOLD = 7.5
    MAX_RETRIES = 2

    def evaluate(
        self,
        audio_path: str,
        expected_text: str,
        expected_duration: float,
        scene_durations: list[float],
        tone: str = "",
        language: str = "en",
    ) -> dict:
        """Evaluate a voiceover audio file against the expected script.

        Args:
            audio_path: Path to the voiceover WAV/MP3 file.
            expected_text: The script text that should have been spoken.
            expected_duration: Target duration in seconds.
            scene_durations: Per-scene durations from the script.
            tone: Intended emotional tone (for reference only).
            language: Language code (e.g. "en", "ar"). Affects WPM targets,
                transcription comparison normalization, and Whisper language hints.

        Returns:
            Full evaluation dict with scores, issues, and suggestions.
        """
        path = Path(audio_path)
        if not path.exists():
            return {"error": f"Audio file not found: {audio_path}"}

        # Look up language-specific WPM range (fallback to English defaults)
        wpm_min, wpm_max = LANGUAGE_WPM_RANGES.get(language, (self.WPM_MIN, self.WPM_MAX))

        # Measure actual duration
        actual_duration = self._get_duration(audio_path)

        # Transcribe audio with language hint
        transcription = self._transcribe(audio_path, language=language)

        # Compute metrics (language-aware)
        transcription_match = self._score_transcription(transcription, expected_text, language=language)
        wpm = self._compute_wpm(transcription, actual_duration)
        pacing_score = self._score_pacing(wpm, wpm_min=wpm_min, wpm_max=wpm_max)
        duration_score = self._score_duration(actual_duration, expected_duration)
        silence_ratio = self._compute_silence_ratio(audio_path)
        silence_score = self._score_silence(silence_ratio)
        scene_overflow = self._check_scene_overflow(
            transcription, actual_duration, scene_durations, expected_text,
        )
        alignment_score = self._score_alignment(scene_overflow)

        # Weighted overall score
        overall = (
            transcription_match * 0.30
            + pacing_score * 0.25
            + duration_score * 0.25
            + silence_score * 0.10
            + alignment_score * 0.10
        )
        overall = round(overall, 2)

        # Build issues and suggestions
        issues = []
        suggestions = []

        if transcription_match < 7.0:
            issues.append(f"Transcription accuracy is low ({transcription_match:.1f}/10)")
            suggestions.append("Regenerate voiceover — TTS may have mispronounced or skipped words")

        if pacing_score < 7.0:
            if wpm < wpm_min:
                issues.append(f"Speech is too slow ({wpm:.0f} WPM, target: {wpm_min}-{wpm_max})")
                suggestions.append("Increase speech speed parameter or shorten pauses")
            elif wpm > wpm_max:
                issues.append(f"Speech is too fast ({wpm:.0f} WPM, target: {wpm_min}-{wpm_max})")
                suggestions.append("Reduce speech speed parameter or shorten text")

        if duration_score < 7.0:
            diff = actual_duration - expected_duration
            if diff > 0:
                issues.append(f"Voiceover is {diff:.1f}s too long ({actual_duration:.1f}s vs {expected_duration:.1f}s)")
                words_to_cut = max(1, int(diff * wpm / 60)) if wpm > 0 else 5
                suggestions.append(f"Shorten voiceover text by ~{words_to_cut} words")
            else:
                issues.append(f"Voiceover is {abs(diff):.1f}s too short ({actual_duration:.1f}s vs {expected_duration:.1f}s)")
                suggestions.append("Add more text or reduce speech speed")

        if silence_score < 7.0:
            if silence_ratio > self.SILENCE_MAX:
                issues.append(f"Too much silence ({silence_ratio:.0%}) — may have awkward gaps")
                suggestions.append("Check for unintended pauses in the text")
            elif silence_ratio < self.SILENCE_MIN:
                issues.append(f"Too little silence ({silence_ratio:.0%}) — speech may sound rushed")
                suggestions.append("Add natural breathing pauses (commas, periods) in text")

        for overflow in scene_overflow:
            scene_idx = overflow["scene"]
            over_by = overflow["overflow_seconds"]
            issues.append(f"Scene {scene_idx} voiceover overflows by {over_by:.1f}s")
            words_to_cut = max(1, int(over_by * wpm / 60)) if wpm > 0 else 3
            suggestions.append(
                f"Shorten scene {scene_idx} text by ~{words_to_cut} words "
                f"(currently {over_by:.1f}s too long)"
            )

        return {
            "transcription_match": round(transcription_match, 2),
            "pacing_score": round(pacing_score, 2),
            "duration_accuracy": round(duration_score, 2),
            "silence_ratio": round(silence_ratio, 4),
            "silence_score": round(silence_score, 2),
            "words_per_minute": round(wpm, 1),
            "scene_overflow": scene_overflow,
            "scene_alignment_score": round(alignment_score, 2),
            "overall_score": overall,
            "passed": overall >= self.PASS_THRESHOLD,
            "issues": issues,
            "suggestions": suggestions,
            "actual_duration": round(actual_duration, 2),
            "expected_duration": expected_duration,
            "transcription": transcription,
        }

    def _transcribe(self, audio_path: str, language: str = "en") -> str:
        """Transcribe audio using OpenAI Whisper API or faster-whisper fallback."""
        # Try OpenAI Whisper API first
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                return self._transcribe_openai(audio_path, api_key, language=language)
            except Exception as e:
                logger.warning("OpenAI Whisper failed, trying fallback: %s", e)

        # Try faster-whisper local fallback
        try:
            return self._transcribe_local(audio_path, language=language)
        except ImportError:
            logger.warning("faster-whisper not installed. Install with: pip install faster-whisper")
        except Exception as e:
            logger.warning("Local transcription failed: %s", e)

        return ""

    def _transcribe_openai(self, audio_path: str, api_key: str, language: str = "en") -> str:
        """Transcribe using OpenAI Whisper API."""
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        with open(audio_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="text",
                language=language,
            )
        return result.strip() if isinstance(result, str) else str(result).strip()

    def _transcribe_local(self, audio_path: str, language: str = "en") -> str:
        """Transcribe using faster-whisper (local)."""
        from faster_whisper import WhisperModel

        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(audio_path, language=language)
        return " ".join(seg.text.strip() for seg in segments)

    def _get_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds."""
        path = Path(audio_path)
        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    channels = wf.getnchannels()
                    sample_width = wf.getsampwidth()
                    if frames >= 2147483647 or frames <= 0:
                        file_size = path.stat().st_size
                        data_size = max(0, file_size - 44)
                        bpf = channels * sample_width
                        return data_size / (bpf * rate) if bpf > 0 and rate > 0 else 0.0
                    return frames / float(rate)
            except Exception:
                pass

        # Fallback: use pydub
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(str(path))
            return len(audio) / 1000.0
        except Exception:
            return 0.0

    def _score_transcription(self, transcription: str, expected: str, language: str = "en") -> float:
        """Score transcription accuracy using word overlap ratio (0-10).

        For Arabic-script languages, normalizes both texts before comparison
        to account for diacritics, hamza variants, and tatweel differences
        between the original script and Whisper output.
        """
        if not transcription or not expected:
            return 0.0 if not expected else 0.0

        trans_text = transcription.lower()
        expected_text = expected.lower()

        # Normalize Arabic-script text before comparison
        if language in _ARABIC_SCRIPT_LANGUAGES:
            trans_text = _normalize_arabic_text(trans_text)
            expected_text = _normalize_arabic_text(expected_text)

        trans_words = set(trans_text.split())
        expected_words = set(expected_text.split())

        if not expected_words:
            return 10.0

        overlap = len(trans_words & expected_words)
        ratio = overlap / len(expected_words)

        # Score 10 if >95% match, scale down linearly
        if ratio >= 0.95:
            return 10.0
        return max(0.0, ratio / 0.95 * 10.0)

    def _compute_wpm(self, transcription: str, duration: float) -> float:
        """Compute words per minute from transcription and duration."""
        if duration <= 0:
            return 0.0
        word_count = len(transcription.split()) if transcription else 0
        return (word_count / duration) * 60.0

    def _score_pacing(self, wpm: float, wpm_min: int | None = None, wpm_max: int | None = None) -> float:
        """Score pacing based on WPM (0-10). Uses language-specific range if provided."""
        if wpm == 0:
            return 0.0
        lo = wpm_min if wpm_min is not None else self.WPM_MIN
        hi = wpm_max if wpm_max is not None else self.WPM_MAX
        if lo <= wpm <= hi:
            return 10.0
        # Penalize proportionally outside range
        if wpm < lo:
            deviation = lo - wpm
        else:
            deviation = wpm - hi
        # Lose 1 point per 10 WPM deviation
        return max(0.0, 10.0 - deviation / 10.0)

    def _score_duration(self, actual: float, expected: float) -> float:
        """Score duration accuracy (0-10). 10 if within 0.5s."""
        if expected <= 0:
            return 10.0
        diff = abs(actual - expected)
        if diff <= 0.5:
            return 10.0
        # Scale down: lose 2 points per additional second
        return max(0.0, 10.0 - (diff - 0.5) * 2.0)

    def _compute_silence_ratio(self, audio_path: str) -> float:
        """Compute the ratio of silence in the audio using pydub."""
        try:
            from pydub import AudioSegment
            from pydub.silence import detect_silence

            audio = AudioSegment.from_file(audio_path)
            total_ms = len(audio)
            if total_ms == 0:
                return 0.0

            # Detect silence (below -40 dBFS, minimum 100ms)
            silent_ranges = detect_silence(audio, min_silence_len=100, silence_thresh=-40)
            silent_ms = sum(end - start for start, end in silent_ranges)
            return silent_ms / total_ms
        except Exception:
            return 0.10  # Assume reasonable silence if analysis fails

    def _score_silence(self, ratio: float) -> float:
        """Score silence quality (0-10). Target: 5-15%."""
        if self.SILENCE_MIN <= ratio <= self.SILENCE_MAX:
            return 10.0
        if ratio < self.SILENCE_MIN:
            deviation = self.SILENCE_MIN - ratio
        else:
            deviation = ratio - self.SILENCE_MAX
        # Lose 2 points per 5% deviation
        return max(0.0, 10.0 - deviation / 0.05 * 2.0)

    def _check_scene_overflow(
        self,
        transcription: str,
        actual_duration: float,
        scene_durations: list[float],
        expected_text: str,
    ) -> list[dict]:
        """Check which scenes have voiceover overflowing their duration.

        Uses proportional word distribution to estimate per-scene timing.
        """
        if not scene_durations or not expected_text:
            return []

        # Split expected text into per-scene chunks proportionally by scene duration
        words = expected_text.split()
        total_script_dur = sum(scene_durations)
        if total_script_dur <= 0 or not words:
            return []

        overflow = []
        word_idx = 0
        for scene_idx, scene_dur in enumerate(scene_durations):
            # Proportional word count for this scene
            scene_word_count = max(1, int(len(words) * scene_dur / total_script_dur))
            scene_words = words[word_idx:word_idx + scene_word_count]
            word_idx += scene_word_count

            # Estimate this scene's voiceover duration proportionally
            if len(words) > 0:
                scene_vo_dur = actual_duration * len(scene_words) / len(words)
            else:
                scene_vo_dur = 0

            if scene_vo_dur > scene_dur + 0.3:  # 0.3s tolerance
                overflow.append({
                    "scene": scene_idx + 1,
                    "scene_duration": round(scene_dur, 2),
                    "voiceover_duration": round(scene_vo_dur, 2),
                    "overflow_seconds": round(scene_vo_dur - scene_dur, 2),
                })

        return overflow

    def _score_alignment(self, overflow: list[dict]) -> float:
        """Score scene alignment (0-10). Minus 2 per overflowing scene."""
        penalty = len(overflow) * 2.0
        return max(0.0, 10.0 - penalty)


# ── Composition Grader ────────────────────────────────────────────────────────
class CompositionGrader:
    """Evaluate final video composition quality using ffprobe and pydub.

    Checks duration accuracy, audio completeness, audio balance, technical
    specs (resolution/framerate), and subtitle presence.
    """

    PASS_THRESHOLD = 7.5
    MAX_RETRIES = 1

    # Platform specs for validation
    PLATFORM_SPECS = {
        "tiktok": {"width": 1080, "height": 1920, "fps": 30},
        "instagram_reel": {"width": 1080, "height": 1920, "fps": 30},
        "instagram_feed": {"width": 1080, "height": 1080, "fps": 30},
        "instagram_story": {"width": 1080, "height": 1920, "fps": 30},
        "youtube": {"width": 1920, "height": 1080, "fps": 30},
    }

    def evaluate(
        self,
        video_path: str,
        script: dict,
        target_duration: float,
        has_subtitles: bool = False,
        expected_audio_tracks: int = 2,
        platform: str = "tiktok",
    ) -> dict:
        """Evaluate a composed video against quality criteria.

        Args:
            video_path: Path to the composed video file.
            script: The script dict with scenes.
            target_duration: Expected video duration in seconds.
            has_subtitles: Whether subtitles are expected.
            expected_audio_tracks: Number of expected audio tracks (1=vo only, 2=vo+music).
            platform: Target platform for resolution/framerate validation.

        Returns:
            Evaluation dict with scores, issues, and suggestions.
        """
        path = Path(video_path)
        if not path.exists():
            return {"error": f"Video file not found: {video_path}"}

        # Probe video metadata
        probe = self._ffprobe(video_path)
        if not probe:
            return {"error": "ffprobe failed — is FFmpeg installed?"}

        # Extract stream info
        video_stream = None
        audio_streams = []
        for stream in probe.get("streams", []):
            if stream.get("codec_type") == "video" and video_stream is None:
                video_stream = stream
            elif stream.get("codec_type") == "audio":
                audio_streams.append(stream)

        actual_duration = float(probe.get("format", {}).get("duration", 0))

        # Score each criterion
        duration_score, duration_issues = self._score_duration(actual_duration, target_duration)
        audio_score, audio_issues = self._score_audio_completeness(audio_streams, expected_audio_tracks)
        balance_score, balance_issues = self._score_audio_balance(video_path, expected_audio_tracks)
        specs_score, specs_issues = self._score_technical_specs(video_stream, platform)
        subtitle_score, subtitle_issues = self._score_subtitles(video_path, has_subtitles, probe)

        # Weighted overall
        overall = (
            duration_score * 0.20
            + audio_score * 0.25
            + balance_score * 0.20
            + specs_score * 0.20
            + subtitle_score * 0.15
        )
        overall = round(overall, 2)

        issues = duration_issues + audio_issues + balance_issues + specs_issues + subtitle_issues
        suggestions = []
        if duration_score < 7.0:
            diff = actual_duration - target_duration
            if diff > 0:
                suggestions.append(f"Video is {diff:.1f}s too long — trim scenes or reduce durations")
            else:
                suggestions.append(f"Video is {abs(diff):.1f}s too short — extend last scene or add content")
        if audio_score < 7.0:
            suggestions.append("Re-compose with all audio tracks (voiceover + music)")
        if balance_score < 7.0:
            suggestions.append("Adjust music_volume parameter in compose_video (try 0.2-0.3)")
        if specs_score < 7.0:
            suggestions.append(f"Re-compose with correct aspect ratio for {platform}")
        if subtitle_score < 7.0 and has_subtitles:
            suggestions.append("Run add_subtitles before exporting")

        return {
            "duration_accuracy": round(duration_score, 2),
            "audio_completeness": round(audio_score, 2),
            "audio_balance": round(balance_score, 2),
            "technical_specs": round(specs_score, 2),
            "subtitle_quality": round(subtitle_score, 2),
            "overall_score": overall,
            "passed": overall >= self.PASS_THRESHOLD,
            "actual_duration": round(actual_duration, 2),
            "target_duration": target_duration,
            "audio_tracks_found": len(audio_streams),
            "resolution": f"{video_stream.get('width', '?')}x{video_stream.get('height', '?')}" if video_stream else "unknown",
            "fps": self._get_fps(video_stream),
            "issues": issues,
            "suggestions": suggestions,
        }

    def _ffprobe(self, video_path: str) -> dict:
        """Run ffprobe and return parsed JSON output."""
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "quiet", "-print_format", "json",
                    "-show_format", "-show_streams", video_path,
                ],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0:
                return json.loads(result.stdout)
        except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError):
            pass
        return {}

    def _get_fps(self, video_stream: dict | None) -> float:
        """Extract FPS from video stream metadata."""
        if not video_stream:
            return 0.0
        r_frame_rate = video_stream.get("r_frame_rate", "0/1")
        try:
            num, den = r_frame_rate.split("/")
            return round(int(num) / int(den), 2) if int(den) > 0 else 0.0
        except (ValueError, ZeroDivisionError):
            return 0.0

    def _score_duration(self, actual: float, target: float) -> tuple[float, list[str]]:
        """Score duration accuracy (0-10). 10 if within 0.5s."""
        issues = []
        if target <= 0:
            return 10.0, issues
        diff = abs(actual - target)
        if diff <= 0.5:
            return 10.0, issues
        score = max(0.0, 10.0 - (diff - 0.5) * 2.0)
        issues.append(f"Duration mismatch: {actual:.1f}s actual vs {target:.1f}s target (off by {diff:.1f}s)")
        return score, issues

    def _score_audio_completeness(
        self, audio_streams: list[dict], expected: int,
    ) -> tuple[float, list[str]]:
        """Score audio completeness (0-10). Full marks if expected streams present."""
        issues = []
        found = len(audio_streams)
        if found == 0:
            issues.append("No audio tracks found in video")
            return 0.0, issues
        if found < expected:
            issues.append(f"Expected {expected} audio track(s) but found {found}")
            return max(0.0, 10.0 * found / expected), issues
        return 10.0, issues

    def _score_audio_balance(self, video_path: str, expected_tracks: int) -> tuple[float, list[str]]:
        """Score audio balance (0-10). Checks overall loudness is reasonable."""
        issues = []
        if expected_tracks < 2:
            return 10.0, issues  # No balance check needed for single track

        try:
            from pydub import AudioSegment

            audio = AudioSegment.from_file(video_path)
            if len(audio) == 0:
                issues.append("Audio track is empty")
                return 0.0, issues

            loudness = audio.dBFS
            # Reasonable range for mixed audio: -25 to -10 dBFS
            if -25.0 <= loudness <= -10.0:
                return 10.0, issues
            elif loudness < -35.0:
                issues.append(f"Audio is very quiet ({loudness:.1f} dBFS) — voiceover may be inaudible")
                return max(0.0, 10.0 - (-25.0 - loudness) / 2.0), issues
            elif loudness > -5.0:
                issues.append(f"Audio is very loud ({loudness:.1f} dBFS) — may clip on playback")
                return max(0.0, 10.0 - (loudness + 10.0) / 2.0), issues
            else:
                # Slightly outside ideal range
                return 8.0, issues
        except Exception as e:
            logger.warning("Audio balance analysis failed: %s", e)
            return 7.0, issues  # Neutral score on failure

    def _score_technical_specs(
        self, video_stream: dict | None, platform: str,
    ) -> tuple[float, list[str]]:
        """Score technical specs (0-10). Check resolution and framerate."""
        issues = []
        if not video_stream:
            issues.append("No video stream found")
            return 0.0, issues

        spec = self.PLATFORM_SPECS.get(platform, self.PLATFORM_SPECS["tiktok"])
        score = 10.0

        actual_w = video_stream.get("width", 0)
        actual_h = video_stream.get("height", 0)
        if actual_w != spec["width"] or actual_h != spec["height"]:
            issues.append(
                f"Resolution mismatch: {actual_w}x{actual_h} vs "
                f"{spec['width']}x{spec['height']} expected for {platform}"
            )
            score -= 3.0

        actual_fps = self._get_fps(video_stream)
        if abs(actual_fps - spec["fps"]) > 1.0:
            issues.append(f"Framerate mismatch: {actual_fps} fps vs {spec['fps']} expected")
            score -= 3.0

        return max(0.0, score), issues

    def _score_subtitles(
        self, video_path: str, has_subtitles: bool, probe: dict,
    ) -> tuple[float, list[str]]:
        """Score subtitle quality (0-10)."""
        issues = []
        if not has_subtitles:
            return 10.0, issues  # Not expected, full marks

        # Check for subtitle stream in metadata
        for stream in probe.get("streams", []):
            if stream.get("codec_type") == "subtitle":
                return 10.0, issues

        # No subtitle stream — check if subtitled.mp4 exists alongside
        video_dir = Path(video_path).parent
        subtitled = video_dir / "subtitled.mp4"
        if subtitled.exists():
            return 10.0, issues

        issues.append("Subtitles expected but not found in video")
        return 0.0, issues


# ── Image Grader ──────────────────────────────────────────────────────────────
class ImageGrader:
    """Evaluate scene image quality using CLIP similarity and image analysis.

    Uses a hybrid approach:
    - CLIP (ViT-B/32) for quick text-image similarity scoring
    - Claude Vision escalation for borderline cases (requires ANTHROPIC_API_KEY)
    - Deterministic safe-zone and technical quality checks via Pillow

    Note on nested API calls: When Claude Vision escalation triggers, this creates
    a nested pattern (client -> Claude -> tool -> grading engine -> Claude Vision).
    This is intentional for borderline cases only.
    """

    PASS_THRESHOLD = 7.0
    MAX_RETRIES = 2

    # CLIP similarity thresholds
    CLIP_PASS = 0.25
    CLIP_BORDERLINE = 0.20

    # Platform safe-zone specs (fraction of image to check)
    SAFE_ZONES = {
        "tiktok": {"top": 0.10, "bottom": 0.30, "center_weight": 0.60},
        "instagram_reel": {"top": 0.10, "bottom": 0.30, "center_weight": 0.60},
        "instagram_story": {"top": 0.15, "bottom": 0.25, "center_weight": 0.60},
        "instagram_feed": {"top": 0.10, "bottom": 0.10, "center_weight": 0.80},
        "youtube": {"top": 0.05, "bottom": 0.15, "center_weight": 0.80},
    }

    def __init__(self) -> None:
        """Initialize with lazy-loaded CLIP model."""
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None

    def _load_clip(self) -> bool:
        """Lazy-load the CLIP model. Returns True if successful."""
        if self._clip_model is not None:
            return True
        try:
            import open_clip
            import torch

            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k",
            )
            model.eval()
            self._clip_model = model
            self._clip_preprocess = preprocess
            self._clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
            logger.info("CLIP model loaded: ViT-B-32")
            return True
        except Exception as e:
            logger.warning("Failed to load CLIP model: %s", e)
            return False

    def evaluate(
        self,
        image_path: str,
        scene_description: str,
        platform: str = "tiktok",
        style: str = "photorealistic",
    ) -> dict:
        """Evaluate a scene image against quality criteria.

        Args:
            image_path: Path to the generated scene image.
            scene_description: The scene description from the script.
            platform: Target platform for safe-zone checks.
            style: Requested image style.

        Returns:
            Evaluation dict with scores, issues, and suggestions.
        """
        from PIL import Image

        path = Path(image_path)
        if not path.exists():
            return {"error": f"Image file not found: {image_path}"}

        try:
            img = Image.open(path)
        except Exception as e:
            return {"error": f"Failed to open image: {e}"}

        # 1. CLIP similarity (subject match)
        clip_score = self._compute_clip_similarity(img, scene_description)
        subject_match = self._normalize_clip_to_10(clip_score)

        # 2. Vision escalation for borderline cases
        vision_feedback = None
        if self.CLIP_BORDERLINE <= clip_score < self.CLIP_PASS:
            vision_result = self._escalate_to_vision(image_path, scene_description, style)
            if vision_result:
                vision_feedback = vision_result.get("feedback", "")
                # Blend vision score with CLIP score
                vision_score = vision_result.get("score", subject_match)
                subject_match = (subject_match + vision_score) / 2.0

        # 3. Safe-zone compliance
        safe_zone_score, safe_zone_issues = self._check_safe_zone(img, platform)

        # 4. Technical quality
        tech_score, tech_issues = self._check_technical_quality(img, path)

        # 5. Composition (based on safe-zone + basic framing)
        composition_score = (safe_zone_score + self._check_framing(img)) / 2.0

        # 6. Style consistency (limited with CLIP — document this)
        style_score = self._check_style_consistency(clip_score, style)

        # Weighted overall
        overall = (
            subject_match * 0.35
            + composition_score * 0.25
            + style_score * 0.20
            + tech_score * 0.10
            + safe_zone_score * 0.10
        )
        overall = round(overall, 2)

        issues = []
        suggestions = []

        if clip_score < self.CLIP_BORDERLINE:
            issues.append(f"Low scene match (CLIP: {clip_score:.3f}) — image may not match description")
            suggestions.append("Regenerate with the ORIGINAL description plus more specific visual details")
        elif clip_score < self.CLIP_PASS:
            issues.append(f"Borderline scene match (CLIP: {clip_score:.3f})")
            if vision_feedback:
                issues.append(f"Vision feedback: {vision_feedback}")

        issues.extend(safe_zone_issues)
        issues.extend(tech_issues)

        if style_score < 7.0:
            issues.append(f"Style consistency is low for '{style}'")
            suggestions.append(f"Add stronger style keywords for '{style}' in the prompt")

        if safe_zone_score < 7.0:
            suggestions.append("Reframe subjects toward center — platform UI covers edges")

        img.close()

        result = {
            "subject_match": round(subject_match, 2),
            "composition": round(composition_score, 2),
            "style_consistency": round(style_score, 2),
            "technical_quality": round(tech_score, 2),
            "safe_zone_compliance": round(safe_zone_score, 2),
            "clip_similarity": round(clip_score, 4),
            "overall_score": overall,
            "passed": overall >= self.PASS_THRESHOLD,
            "issues": issues,
            "suggestions": suggestions,
        }
        if vision_feedback:
            result["vision_feedback"] = vision_feedback
        return result

    def _compute_clip_similarity(self, img, text: str) -> float:
        """Compute CLIP cosine similarity between image and text."""
        if not self._load_clip():
            return 0.25  # Neutral score if CLIP unavailable

        try:
            import torch

            image_input = self._clip_preprocess(img).unsqueeze(0)
            text_input = self._clip_tokenizer([text])

            with torch.no_grad():
                image_features = self._clip_model.encode_image(image_input)
                text_features = self._clip_model.encode_text(text_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                similarity = (image_features @ text_features.T).item()

            return float(similarity)
        except Exception as e:
            logger.warning("CLIP similarity failed: %s", e)
            return 0.25

    def _normalize_clip_to_10(self, clip_score: float) -> float:
        """Normalize CLIP similarity (typically 0.15-0.35) to 0-10 scale."""
        # Map: 0.15 -> 0, 0.35 -> 10
        normalized = (clip_score - 0.15) / 0.20 * 10.0
        return max(0.0, min(10.0, normalized))

    def _escalate_to_vision(
        self, image_path: str, scene_description: str, style: str,
    ) -> dict | None:
        """Escalate to Claude Vision for borderline images.

        WARNING: This creates a nested API call pattern. Only triggered for
        borderline CLIP scores (0.20-0.25) to minimize API costs.
        """
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return None

        try:
            import anthropic
            import base64

            with open(image_path, "rb") as f:
                image_data = base64.standard_b64encode(f.read()).decode("utf-8")

            suffix = Path(image_path).suffix.lower()
            media_type = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
            }.get(suffix, "image/png")

            client = anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=300,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": image_data},
                        },
                        {
                            "type": "text",
                            "text": (
                                f"Rate this image for a video ad scene on a 0-10 scale.\n"
                                f"Scene description: {scene_description}\n"
                                f"Expected style: {style}\n\n"
                                f"Evaluate: subject match, composition quality, style consistency, "
                                f"visible artifacts, and whether key subjects are centered.\n"
                                f"Reply with JSON only: {{\"score\": <0-10>, \"feedback\": \"<one sentence>\"}}"
                            ),
                        },
                    ],
                }],
            )

            text = response.content[0].text.strip()
            # Parse JSON from response
            if "{" in text:
                json_str = text[text.index("{"):text.rindex("}") + 1]
                return json.loads(json_str)
        except Exception as e:
            logger.warning("Vision escalation failed: %s", e)

        return None

    def _check_safe_zone(self, img, platform: str) -> tuple[float, list[str]]:
        """Check if key content is in the platform safe zone."""
        import numpy as np

        issues = []
        spec = self.SAFE_ZONES.get(platform, self.SAFE_ZONES["tiktok"])
        w, h = img.size
        arr = np.array(img.convert("L"), dtype=float)  # Grayscale

        # Compute variance in different regions as a proxy for visual weight
        top_h = int(h * spec["top"])
        bottom_h = int(h * spec["bottom"])
        center_start = top_h
        center_end = h - bottom_h

        if center_end <= center_start:
            return 10.0, issues

        center_region = arr[center_start:center_end, :]
        top_region = arr[:top_h, :] if top_h > 0 else np.array([])
        bottom_region = arr[h - bottom_h:, :] if bottom_h > 0 else np.array([])

        center_var = np.var(center_region) if center_region.size > 0 else 0
        edge_var = 0.0
        edge_count = 0
        if top_region.size > 0:
            edge_var += np.var(top_region)
            edge_count += 1
        if bottom_region.size > 0:
            edge_var += np.var(bottom_region)
            edge_count += 1
        if edge_count > 0:
            edge_var /= edge_count

        # Center should have higher visual weight than edges
        if center_var > 0 and edge_var > center_var * 1.2:
            issues.append("Important content may be in platform UI overlay zones (top/bottom)")
            return 5.0, issues

        return 10.0, issues

    def _check_framing(self, img) -> float:
        """Basic framing check — penalize if image is very uniform (likely failed gen)."""
        import numpy as np

        arr = np.array(img.convert("L"), dtype=float)
        variance = np.var(arr)
        # Very low variance = mostly solid color
        if variance < 100:
            return 3.0
        if variance < 500:
            return 6.0
        return 9.0

    def _check_technical_quality(self, img, path: Path) -> tuple[float, list[str]]:
        """Check technical quality: resolution, corruption, all-black/white."""
        import numpy as np

        issues = []
        score = 10.0

        # Check file size (very small = likely corrupt)
        size_kb = path.stat().st_size / 1024
        if size_kb < 5:
            issues.append(f"Image file is very small ({size_kb:.1f} KB) — may be corrupt")
            score -= 5.0

        # Check for all-black or all-white
        arr = np.array(img.convert("L"), dtype=float)
        mean_val = np.mean(arr)
        if mean_val < 5:
            issues.append("Image is nearly all black")
            score -= 5.0
        elif mean_val > 250:
            issues.append("Image is nearly all white")
            score -= 5.0

        # Check resolution (should be at least 512x512)
        w, h = img.size
        if w < 512 or h < 512:
            issues.append(f"Low resolution: {w}x{h} (minimum 512x512)")
            score -= 3.0

        return max(0.0, score), issues

    def _check_style_consistency(self, clip_score: float, style: str) -> float:
        """Estimate style consistency from CLIP score.

        Limitation: CLIP alone is weak at distinguishing specific art styles.
        A higher CLIP score generally correlates with better style adherence
        when the prompt includes style keywords, but this is approximate.
        """
        # Use CLIP score as a rough proxy — higher similarity means
        # the style keywords in the prompt were likely reflected
        base_score = self._normalize_clip_to_10(clip_score)
        # Slight boost since style keywords are embedded in generation prompt
        return min(10.0, base_score + 1.0)


# ── Music Grader ─────────────────────────────────────────────────────────────
class MusicGrader:
    """Evaluate background music quality using librosa and pydub.

    Checks duration coverage, tempo match, loop quality, and mix compatibility.
    Mood classification is NOT automated — flagged for user confirmation.
    """

    PASS_THRESHOLD = 7.0
    MAX_RETRIES = 1

    # Tempo ranges (BPM) by requested tempo
    TEMPO_RANGES = {
        "slow": (60, 90),
        "medium": (90, 120),
        "fast": (120, 160),
    }

    def evaluate(
        self,
        audio_path: str,
        requested_mood: str = "",
        requested_tempo: str = "medium",
        target_duration: float = 15.0,
        has_voiceover: bool = True,
    ) -> dict:
        """Evaluate background music quality.

        Args:
            audio_path: Path to the music audio file.
            requested_mood: What mood was requested (for reference only — not auto-classified).
            requested_tempo: Requested tempo: slow, medium, or fast.
            target_duration: Target ad duration in seconds.
            has_voiceover: Whether music will play under voiceover.

        Returns:
            Evaluation dict with scores, issues, and suggestions.
        """
        path = Path(audio_path)
        if not path.exists():
            return {"error": f"Audio file not found: {audio_path}"}

        # Get duration
        actual_duration = self._get_duration(audio_path)

        # Estimate BPM
        estimated_bpm = self._estimate_bpm(audio_path)

        # Score criteria
        duration_score, duration_issues = self._score_duration(actual_duration, target_duration)
        tempo_score, tempo_issues = self._score_tempo(estimated_bpm, requested_tempo)
        loop_score, loop_issues = self._score_loop_quality(audio_path)
        mix_score, mix_issues = self._score_mix_compatibility(audio_path, has_voiceover)

        # Weighted overall (duration 30%, tempo 25%, loop 25%, mix 20%)
        overall = (
            duration_score * 0.30
            + tempo_score * 0.25
            + loop_score * 0.25
            + mix_score * 0.20
        )
        overall = round(overall, 2)

        issues = duration_issues + tempo_issues + loop_issues + mix_issues
        suggestions = []

        if duration_score < 7.0:
            if actual_duration < target_duration:
                suggestions.append(f"Music is {target_duration - actual_duration:.1f}s too short — regenerate with longer duration")
            else:
                suggestions.append(f"Music is {actual_duration - target_duration:.1f}s too long — will be trimmed during composition")

        if tempo_score < 7.0:
            lo, hi = self.TEMPO_RANGES.get(requested_tempo, (90, 120))
            suggestions.append(f"BPM ({estimated_bpm:.0f}) doesn't match '{requested_tempo}' ({lo}-{hi} BPM) — try a different mood keyword")

        if loop_score < 7.0:
            suggestions.append("Loop seam is audible — try a different music track or mood")

        if mix_score < 7.0:
            suggestions.append("Music is too loud for voiceover mixing — will need ducking or lower volume in compose_video")

        return {
            "duration_match": round(duration_score, 2),
            "tempo_match": round(tempo_score, 2),
            "loop_quality": round(loop_score, 2),
            "mix_compatibility": round(mix_score, 2),
            "estimated_bpm": round(estimated_bpm, 1),
            "actual_duration": round(actual_duration, 2),
            "target_duration": target_duration,
            "loudness_dbfs": round(self._get_loudness(audio_path), 1),
            "voiceover_compatible": mix_score >= 7.0,
            "mood_verified": False,
            "mood_note": "Mood classification is not automated. Please confirm the mood feels right for your ad.",
            "overall_score": overall,
            "passed": overall >= self.PASS_THRESHOLD,
            "issues": issues,
            "suggestions": suggestions,
        }

    def _get_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds."""
        path = Path(audio_path)
        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    if 0 < frames < 2147483647:
                        return frames / float(rate)
                    # Fallback for large/broken frame counts
                    channels = wf.getnchannels()
                    sample_width = wf.getsampwidth()
                    data_size = max(0, path.stat().st_size - 44)
                    bpf = channels * sample_width
                    return data_size / (bpf * rate) if bpf > 0 and rate > 0 else 0.0
            except Exception:
                pass
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(str(path))
            return len(audio) / 1000.0
        except Exception:
            return 0.0

    def _estimate_bpm(self, audio_path: str) -> float:
        """Estimate BPM using librosa beat tracking."""
        try:
            import librosa
            import numpy as np

            y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=30.0)
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            # librosa may return array or scalar
            if isinstance(tempo, np.ndarray):
                return float(tempo[0])
            return float(tempo)
        except Exception as e:
            logger.warning("BPM estimation failed: %s", e)
            return 0.0

    def _score_duration(self, actual: float, target: float) -> tuple[float, list[str]]:
        """Score duration coverage (0-10). 10 if music >= target duration."""
        issues = []
        if target <= 0:
            return 10.0, issues
        if actual >= target:
            return 10.0, issues
        ratio = actual / target
        if ratio >= 0.95:
            return 9.0, issues
        score = max(0.0, ratio * 10.0)
        issues.append(f"Music duration ({actual:.1f}s) doesn't cover full ad ({target:.1f}s)")
        return score, issues

    def _score_tempo(self, bpm: float, requested_tempo: str) -> tuple[float, list[str]]:
        """Score tempo match (0-10). 10 if BPM is within requested range."""
        issues = []
        if bpm <= 0:
            issues.append("Could not estimate BPM — tempo match unknown")
            return 5.0, issues  # Neutral score

        lo, hi = self.TEMPO_RANGES.get(requested_tempo, (90, 120))
        if lo <= bpm <= hi:
            return 10.0, issues
        # Penalize by distance from range
        if bpm < lo:
            deviation = lo - bpm
        else:
            deviation = bpm - hi
        score = max(0.0, 10.0 - deviation / 10.0)
        issues.append(f"BPM ({bpm:.0f}) outside '{requested_tempo}' range ({lo}-{hi})")
        return score, issues

    def _score_loop_quality(self, audio_path: str) -> tuple[float, list[str]]:
        """Score loop quality by comparing first/last 0.3s waveforms."""
        issues = []
        try:
            import numpy as np
            from pydub import AudioSegment

            audio = AudioSegment.from_file(audio_path)
            if len(audio) < 1000:
                return 10.0, issues  # Too short to loop

            window_ms = 300
            start_chunk = audio[:window_ms]
            end_chunk = audio[-window_ms:]

            start_arr = np.array(start_chunk.get_array_of_samples(), dtype=float)
            end_arr = np.array(end_chunk.get_array_of_samples(), dtype=float)

            # Normalize
            max_start = np.max(np.abs(start_arr)) or 1.0
            max_end = np.max(np.abs(end_arr)) or 1.0
            start_arr /= max_start
            end_arr /= max_end

            # Match lengths
            min_len = min(len(start_arr), len(end_arr))
            start_arr = start_arr[:min_len]
            end_arr = end_arr[:min_len]

            # Cross-correlation coefficient
            if min_len > 0:
                correlation = np.corrcoef(start_arr, end_arr)[0, 1]
                if np.isnan(correlation):
                    correlation = 0.0
            else:
                correlation = 0.0

            # Map correlation to score: >0.7 = excellent loop, <0.3 = poor
            if correlation >= 0.7:
                return 10.0, issues
            elif correlation >= 0.5:
                return 8.0, issues
            elif correlation >= 0.3:
                issues.append(f"Loop seam may be audible (correlation: {correlation:.2f})")
                return 6.0, issues
            else:
                issues.append(f"Poor loop quality (correlation: {correlation:.2f}) — audible click likely")
                return 4.0, issues

        except Exception as e:
            logger.warning("Loop quality check failed: %s", e)
            return 7.0, issues  # Neutral on failure

    def _get_loudness(self, audio_path: str) -> float:
        """Get average loudness in dBFS."""
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(audio_path)
            return float(audio.dBFS)
        except Exception:
            return -20.0

    def _score_mix_compatibility(self, audio_path: str, has_voiceover: bool) -> tuple[float, list[str]]:
        """Score mix compatibility (0-10). For voiceover mixing, should be -23 to -18 dBFS."""
        issues = []
        if not has_voiceover:
            return 10.0, issues

        loudness = self._get_loudness(audio_path)
        # Target range for background under voiceover: -23 to -18 dBFS
        if -23.0 <= loudness <= -18.0:
            return 10.0, issues
        elif -30.0 <= loudness <= -15.0:
            return 8.0, issues  # Acceptable, ducking will handle it
        elif loudness > -15.0:
            issues.append(f"Music is loud ({loudness:.1f} dBFS) — may overpower voiceover even with ducking")
            return max(0.0, 10.0 - (loudness + 15.0) * 2.0), issues
        else:
            issues.append(f"Music is very quiet ({loudness:.1f} dBFS) — may be inaudible as background")
            return max(0.0, 10.0 - (-30.0 - loudness) / 2.0), issues


# ── Consistency Grader ───────────────────────────────────────────────────────
class ConsistencyGrader:
    """Evaluate cross-asset consistency: visual coherence, pacing alignment,
    and music-visual fit.

    This grading is inherently more subjective than per-asset grading.
    The pass threshold is set low (6.5) and results should always be
    presented to the user for final judgment.
    """

    PASS_THRESHOLD = 6.5

    def evaluate(
        self,
        image_paths: list[str],
        voiceover_path: str,
        music_path: str,
        script: dict,
        platform: str = "tiktok",
    ) -> dict:
        """Evaluate cross-asset consistency.

        Args:
            image_paths: Paths to all scene images.
            voiceover_path: Path to the voiceover audio.
            music_path: Path to the background music.
            script: Full script dict with scenes.
            platform: Target platform.

        Returns:
            Evaluation dict with scores, issues, and suggestions.
        """
        if not image_paths:
            return {"error": "No image paths provided"}

        # 1. Visual consistency — color palette coherence
        visual_score, visual_issues, color_outliers = self._score_visual_consistency(image_paths)

        # 2. Pacing alignment — music BPM vs scene transition frequency
        pacing_score, pacing_issues = self._score_pacing_alignment(music_path, script)

        # 3. Music-visual fit — energy vs brightness/saturation
        mv_score, mv_issues = self._score_music_visual_fit(music_path, image_paths)

        # Weighted overall (visual 35%, pacing 20%, music-visual 20%, + tone 25% placeholder at neutral)
        # Tone alignment would need Claude Vision or deep analysis — give neutral 7.0
        tone_score = 7.0
        overall = (
            visual_score * 0.35
            + tone_score * 0.25
            + mv_score * 0.20
            + pacing_score * 0.20
        )
        overall = round(overall, 2)

        issues = visual_issues + pacing_issues + mv_issues
        suggestions = []

        for outlier in color_outliers:
            suggestions.append(
                f"Scene {outlier['scene']} has different color temperature "
                f"— regenerate with colors matching the other scenes"
            )

        if pacing_score < 7.0:
            suggestions.append("Consider adjusting scene durations to better match music tempo")

        if mv_score < 7.0:
            suggestions.append("Music energy doesn't match image mood — try a different music mood keyword")

        return {
            "visual_consistency": round(visual_score, 2),
            "tone_alignment": round(tone_score, 2),
            "tone_note": "Tone alignment is estimated — please confirm voiceover energy matches the visual mood.",
            "music_visual_fit": round(mv_score, 2),
            "pacing_alignment": round(pacing_score, 2),
            "color_palette_coherent": len(color_outliers) == 0,
            "color_outliers": color_outliers,
            "overall_score": overall,
            "passed": overall >= self.PASS_THRESHOLD,
            "issues": issues,
            "suggestions": suggestions,
        }

    def _score_visual_consistency(
        self, image_paths: list[str],
    ) -> tuple[float, list[str], list[dict]]:
        """Score visual consistency by comparing dominant color palettes.

        Uses k-means clustering to extract dominant colors from each image,
        then computes deltaE color distance between scenes.
        """
        import numpy as np
        from PIL import Image

        issues = []
        outliers = []

        palettes = []
        for i, img_path in enumerate(image_paths):
            try:
                img = Image.open(img_path).convert("RGB")
                palette = self._extract_palette(img, n_colors=3)
                palettes.append(palette)
                img.close()
            except Exception as e:
                logger.warning("Failed to extract palette from %s: %s", img_path, e)
                palettes.append(np.array([[128, 128, 128]] * 3))

        if len(palettes) < 2:
            return 10.0, issues, outliers

        # Compute average palette across all scenes
        all_colors = np.concatenate(palettes, axis=0)
        avg_palette = np.mean(all_colors, axis=0)  # Average color

        # Compute deltaE (Euclidean in RGB — approximate) for each scene
        scene_distances = []
        for i, palette in enumerate(palettes):
            scene_avg = np.mean(palette, axis=0)
            delta = np.sqrt(np.sum((scene_avg - avg_palette) ** 2))
            scene_distances.append(delta)

        # Score: 10 if all deltaE < 20, penalize per outlier
        score = 10.0
        threshold = 40.0  # RGB Euclidean distance threshold (generous)
        for i, dist in enumerate(scene_distances):
            if dist > threshold:
                outliers.append({
                    "scene": i + 1,
                    "color_distance": round(float(dist), 1),
                    "image": image_paths[i],
                })
                score -= 2.0
                issues.append(f"Scene {i + 1} color palette deviates from the group (distance: {dist:.1f})")

        return max(0.0, score), issues, outliers

    def _extract_palette(self, img, n_colors: int = 3):
        """Extract dominant colors using k-means clustering on resized image."""
        import numpy as np

        # Resize for speed
        img_small = img.resize((64, 64))
        pixels = np.array(img_small, dtype=float).reshape(-1, 3)

        # Simple k-means (manual — avoid sklearn dependency)
        rng = np.random.default_rng(42)
        centers = pixels[rng.choice(len(pixels), n_colors, replace=False)]

        for _ in range(10):  # 10 iterations is enough for 64x64
            # Assign pixels to nearest center
            dists = np.linalg.norm(pixels[:, None] - centers[None, :], axis=2)
            labels = np.argmin(dists, axis=1)
            # Update centers
            new_centers = np.array([
                pixels[labels == k].mean(axis=0) if np.any(labels == k) else centers[k]
                for k in range(n_colors)
            ])
            if np.allclose(centers, new_centers, atol=1.0):
                break
            centers = new_centers

        return centers

    def _score_pacing_alignment(
        self, music_path: str, script: dict,
    ) -> tuple[float, list[str]]:
        """Score pacing alignment: music BPM vs scene transition frequency."""
        issues = []

        # Get music BPM
        bpm = self._estimate_bpm(music_path)
        if bpm <= 0:
            return 7.0, issues  # Can't check without BPM

        # Get scene transition frequency
        scenes = script.get("scenes", [])
        total_duration = script.get("duration_seconds", 15)
        if not scenes or total_duration <= 0:
            return 7.0, issues

        transitions_per_sec = len(scenes) / total_duration
        beats_per_sec = bpm / 60.0

        # Ratio of transitions to beats — ideal is roughly 1 transition per 4-8 beats
        transitions_per_beat = transitions_per_sec / beats_per_sec if beats_per_sec > 0 else 0

        # Ideal range: 0.12 to 0.5 (1 transition per ~2-8 beats)
        if 0.12 <= transitions_per_beat <= 0.5:
            return 10.0, issues
        elif 0.08 <= transitions_per_beat <= 0.6:
            return 8.0, issues
        else:
            if transitions_per_beat < 0.08:
                issues.append(f"Fast music ({bpm:.0f} BPM) with very few scene transitions — may feel sluggish")
            else:
                issues.append(f"Slow music ({bpm:.0f} BPM) with rapid scene transitions — may feel jarring")
            return 5.0, issues

    def _estimate_bpm(self, audio_path: str) -> float:
        """Estimate BPM using librosa."""
        try:
            import librosa
            import numpy as np

            y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=30.0)
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            if isinstance(tempo, np.ndarray):
                return float(tempo[0])
            return float(tempo)
        except Exception:
            return 0.0

    def _score_music_visual_fit(
        self, music_path: str, image_paths: list[str],
    ) -> tuple[float, list[str]]:
        """Score music-visual fit: music energy vs image brightness/saturation."""
        import numpy as np
        from PIL import Image

        issues = []

        # Music energy (RMS)
        music_energy = self._get_music_energy(music_path)

        # Image brightness + saturation
        brightnesses = []
        saturations = []
        for img_path in image_paths:
            try:
                img = Image.open(img_path)
                # Brightness from grayscale
                gray = np.array(img.convert("L"), dtype=float)
                brightnesses.append(np.mean(gray) / 255.0)
                # Saturation from HSV
                hsv = img.convert("HSV")
                s_channel = np.array(hsv)[:, :, 1]
                saturations.append(np.mean(s_channel) / 255.0)
                img.close()
            except Exception:
                brightnesses.append(0.5)
                saturations.append(0.5)

        avg_brightness = np.mean(brightnesses) if brightnesses else 0.5
        avg_saturation = np.mean(saturations) if saturations else 0.5

        # Heuristic: high-energy music + dark/muted visuals = mismatch
        # low-energy music + bright/vibrant visuals = mismatch
        # Energy is RMS in dBFS: -30 (quiet) to -5 (loud)
        # Normalize energy to 0-1 range
        energy_norm = max(0.0, min(1.0, (music_energy + 30.0) / 25.0))

        # Visual vibrancy = brightness * saturation
        vibrancy = (avg_brightness + avg_saturation) / 2.0

        # Mismatch score — lower is worse
        diff = abs(energy_norm - vibrancy)
        if diff < 0.25:
            return 10.0, issues
        elif diff < 0.4:
            return 7.5, issues
        else:
            if energy_norm > vibrancy:
                issues.append("High-energy music with dark/muted visuals — consider brighter images or calmer music")
            else:
                issues.append("Low-energy music with bright/vibrant visuals — consider more energetic music")
            return max(3.0, 10.0 - diff * 10.0), issues

    def _get_music_energy(self, audio_path: str) -> float:
        """Get average music energy in dBFS."""
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(audio_path)
            return float(audio.dBFS)
        except Exception:
            return -20.0
