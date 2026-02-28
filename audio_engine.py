"""Audio engines for voiceover (OpenAI TTS, ElevenLabs) and background music generation."""

import json
import logging
import math
import os
import struct
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

ASSETS_MUSIC_DIR = Path(__file__).parent / "assets" / "music"


# ── Language Configuration ──────────────────────────────────────────────────
RTL_LANGUAGES = {"ar", "he", "fa", "ur"}

LANGUAGE_VOICE_MAP_OPENAI: dict[str, str] = {
    "ar": "onyx",
    "en": "alloy",
    "es": "nova",
    "fr": "coral",
    "de": "onyx",
    "ja": "nova",
    "ko": "nova",
    "zh": "nova",
    "hi": "echo",
    "pt": "fable",
}

LANGUAGE_VOICE_MAP_ELEVENLABS: dict[str, str] = {
    "ar": "Adam",
    "en": "Rachel",
    "es": "Rachel",
    "fr": "Rachel",
    "de": "Adam",
    "ja": "Rachel",
    "ko": "Rachel",
    "zh": "Rachel",
    "hi": "Adam",
    "pt": "Antoni",
}

# ElevenLabs voice stability overrides per language (default is 0.35 for English)
LANGUAGE_STABILITY_OVERRIDES: dict[str, float] = {
    "ar": 0.50,
}


# ── OpenAI Voice Engine ──────────────────────────────────────────────────────
class OpenAIVoiceEngine:
    """Text-to-speech using OpenAI TTS API."""

    VOICES = [
        {"voice_id": "alloy", "name": "Alloy", "description": "Neutral and balanced", "gender": "neutral"},
        {"voice_id": "ash", "name": "Ash", "description": "Soft and conversational", "gender": "male"},
        {"voice_id": "ballad", "name": "Ballad", "description": "Warm and expressive", "gender": "male"},
        {"voice_id": "coral", "name": "Coral", "description": "Clear and engaging", "gender": "female"},
        {"voice_id": "echo", "name": "Echo", "description": "Smooth and mellow", "gender": "male"},
        {"voice_id": "fable", "name": "Fable", "description": "Expressive and animated", "gender": "neutral"},
        {"voice_id": "onyx", "name": "Onyx", "description": "Deep and authoritative", "gender": "male"},
        {"voice_id": "nova", "name": "Nova", "description": "Friendly and upbeat", "gender": "female"},
        {"voice_id": "sage", "name": "Sage", "description": "Calm and measured", "gender": "female"},
        {"voice_id": "shimmer", "name": "Shimmer", "description": "Bright and energetic", "gender": "female"},
    ]

    def __init__(self) -> None:
        """Initialize the OpenAI TTS client."""
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not found in environment. "
                "Set it in your .env file to enable voice generation."
            )
        self._client = OpenAI(api_key=api_key)

    def synthesize(
        self,
        text: str,
        output_path: str,
        voice: str = "alloy",
        model: str = "tts-1",
        speed: float = 1.0,
    ) -> dict:
        """Generate speech from text and save to file.

        Args:
            text: The text to convert to speech.
            output_path: Where to save the audio file.
            voice: OpenAI TTS voice ID.
            model: TTS model (tts-1 or tts-1-hd).
            speed: Speech speed multiplier (0.25-4.0).

        Returns:
            Dict with audio_path, duration_seconds, voice, and model.
        """
        response = self._client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
            speed=speed,
            response_format="wav",
        )

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        response.stream_to_file(str(out))

        duration = _get_wav_duration(str(out))

        return {
            "audio_path": str(out),
            "duration_seconds": round(duration, 2),
            "voice": voice,
            "model": model,
        }

    def synthesize_scenes(
        self,
        scenes: list[dict],
        output_dir: str,
        voice: str = "alloy",
        model: str = "tts-1",
        speed: float = 1.0,
    ) -> list[dict]:
        """Generate voiceover for each scene's voiceover_text.

        Args:
            scenes: List of scene dicts, each with a 'voiceover_text' field.
            output_dir: Directory to save audio files.
            voice: OpenAI TTS voice ID.
            model: TTS model.
            speed: Speech speed multiplier.

        Returns:
            List of result dicts with per-scene durations.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        results = []

        for scene in scenes:
            idx = scene.get("index", len(results))
            text = scene.get("voiceover_text", "")
            if not text:
                continue
            out_path = out_dir / f"scene_{idx:02d}_voiceover.wav"
            result = self.synthesize(text, str(out_path), voice=voice, model=model, speed=speed)
            result["scene_index"] = idx
            results.append(result)

        return results

    def get_word_timestamps(self, audio_path: str, text: str, duration_seconds: float, language: str = "en") -> list[dict]:
        """Get word-level timestamps from audio using Whisper, with proportional fallback.

        Attempts to use OpenAI Whisper API (verbose_json with word timestamps) first,
        then faster-whisper locally, then falls back to proportional estimation.

        Args:
            audio_path: Path to the voiceover audio file.
            text: The spoken text (used for fallback estimation).
            duration_seconds: Total audio duration (used for fallback estimation).
            language: Language code for Whisper hint (e.g. "en", "ar").

        Returns:
            List of dicts with word, start, and end times.
        """
        # Try OpenAI Whisper API with word-level timestamps
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                timestamps = self._whisper_word_timestamps(audio_path, api_key, language=language)
                if timestamps:
                    logger.info("Word timestamps obtained via OpenAI Whisper API (%d words)", len(timestamps))
                    return timestamps
            except Exception as e:
                logger.warning("OpenAI Whisper word timestamps failed: %s", e)

        # Try faster-whisper local with word-level timestamps
        try:
            timestamps = self._local_word_timestamps(audio_path, language=language)
            if timestamps:
                logger.info("Word timestamps obtained via faster-whisper (%d words)", len(timestamps))
                return timestamps
        except ImportError:
            logger.debug("faster-whisper not installed, using proportional estimation")
        except Exception as e:
            logger.warning("Local word timestamps failed: %s", e)

        # Fallback: proportional estimation
        logger.info("Using proportional word timestamp estimation")
        return self._estimate_word_timestamps(text, duration_seconds)

    def _whisper_word_timestamps(self, audio_path: str, api_key: str, language: str = "en") -> list[dict]:
        """Get word-level timestamps via OpenAI Whisper API."""
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        with open(audio_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="verbose_json",
                timestamp_granularities=["word"],
                language=language,
            )

        timestamps = []
        for word_info in getattr(result, "words", []):
            timestamps.append({
                "word": word_info.word.strip(),
                "start": round(word_info.start, 3),
                "end": round(word_info.end, 3),
            })
        return timestamps

    def _local_word_timestamps(self, audio_path: str, language: str = "en") -> list[dict]:
        """Get word-level timestamps via faster-whisper (local)."""
        from faster_whisper import WhisperModel

        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(audio_path, word_timestamps=True, language=language)

        timestamps = []
        for segment in segments:
            for word in segment.words or []:
                timestamps.append({
                    "word": word.word.strip(),
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                })
        return timestamps

    def _estimate_word_timestamps(self, text: str, duration_seconds: float) -> list[dict]:
        """Estimate word timestamps proportionally based on word length and total duration.

        Fallback when Whisper is not available.

        Args:
            text: The spoken text.
            duration_seconds: Total audio duration.

        Returns:
            List of dicts with word, start, and end times.
        """
        words = text.split()
        if not words:
            return []

        total_chars = sum(len(w) for w in words)
        if total_chars == 0:
            return []

        timestamps = []
        current_time = 0.0

        for word in words:
            word_duration = (len(word) / total_chars) * duration_seconds
            timestamps.append({
                "word": word,
                "start": round(current_time, 3),
                "end": round(current_time + word_duration, 3),
            })
            current_time += word_duration

        return timestamps

    def list_voices(self, language: str | None = None) -> list[dict]:
        """Return available OpenAI TTS voices with descriptions.

        Args:
            language: Optional language code. OpenAI voices support all languages,
                      so this only reorders to put the recommended voice first.
        """
        voices = list(self.VOICES)
        if language and language in LANGUAGE_VOICE_MAP_OPENAI:
            recommended = LANGUAGE_VOICE_MAP_OPENAI[language]
            # Move recommended voice to front
            voices.sort(key=lambda v: 0 if v["voice_id"] == recommended else 1)
        # Tag with supported languages (OpenAI TTS supports all)
        for v in voices:
            v["languages"] = ["en", "ar", "es", "fr", "de", "ja", "ko", "zh", "hi", "pt"]
        return voices


# ── ElevenLabs Voice Engine ──────────────────────────────────────────────────
class ElevenLabsVoiceEngine:
    """Text-to-speech using ElevenLabs API — premium, ultra-natural voices."""

    RECOMMENDED_VOICES = [
        {
            "voice_id": "pNInz6obpgDQGcFmaJgB",
            "name": "Adam",
            "description": "Deep, authoritative male narrator — great for professional ads",
            "category": "premade",
            "gender": "male",
            "use_case": "authoritative_narrator",
        },
        {
            "voice_id": "EXAVITQu4vr4xnSDxMaL",
            "name": "Sarah",
            "description": "Soft, calm female — ideal for luxury and wellness brands",
            "category": "premade",
            "gender": "female",
            "use_case": "calm_female",
        },
        {
            "voice_id": "ErXwobaYiN019PkySvjV",
            "name": "Antoni",
            "description": "Young, energetic male — suits tech and lifestyle ads",
            "category": "premade",
            "gender": "male",
            "use_case": "energetic_male",
        },
        {
            "voice_id": "MF3mGyEYCl7XYWbV9V6O",
            "name": "Elli",
            "description": "Young, casual female — perfect for social media and Gen Z",
            "category": "premade",
            "gender": "female",
            "use_case": "young_casual",
        },
        {
            "voice_id": "21m00Tcm4TlvDq8ikWAM",
            "name": "Rachel",
            "description": "Clear, professional female — polished corporate and product ads",
            "category": "premade",
            "gender": "female",
            "use_case": "professional_female",
        },
    ]

    def __init__(self) -> None:
        """Initialize the ElevenLabs TTS client."""
        self._api_key = os.getenv("ELEVENLABS_API_KEY")
        if not self._api_key:
            raise RuntimeError(
                "ELEVENLABS_API_KEY not found in environment. "
                "Set it in your .env file to enable ElevenLabs voice generation."
            )
        from elevenlabs.client import ElevenLabs

        self._client = ElevenLabs(api_key=self._api_key)
        self._voice_cache: list[dict] | None = None

    def synthesize(
        self,
        text: str,
        output_path: str,
        voice: str = "Rachel",
        model: str = "eleven_multilingual_v2",
        speed: float = 1.0,
        stability: float = 0.35,
        similarity_boost: float = 0.75,
        style: float = 0.45,
    ) -> dict:
        """Generate speech from text and save to file.

        Args:
            text: The text to convert to speech.
            output_path: Where to save the audio file.
            voice: ElevenLabs voice name or voice_id.
            model: ElevenLabs model ID.
            speed: Speech speed multiplier (not natively supported — ignored).
            stability: Voice stability (0.0-1.0). Lower = more expressive.
            similarity_boost: Voice similarity (0.0-1.0). Higher = closer to original.
            style: Style exaggeration (0.0-1.0). Higher = more dramatic.

        Returns:
            Dict with audio_path, duration_seconds, voice, and model.
        """
        from elevenlabs import VoiceSettings

        voice_settings = VoiceSettings(
            stability=stability,
            similarity_boost=similarity_boost,
            style=style,
            use_speaker_boost=True,
        )

        audio_iterator = self._client.text_to_speech.convert(
            text=text,
            voice_id=self._resolve_voice_id(voice),
            model_id=model,
            voice_settings=voice_settings,
            output_format="pcm_22050",
        )

        # Collect all audio chunks
        audio_bytes = b"".join(audio_iterator)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # Write PCM data as WAV (16-bit mono, 22050 Hz)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(audio_bytes)

        duration = _get_wav_duration(str(out))

        return {
            "audio_path": str(out),
            "duration_seconds": round(duration, 2),
            "voice": voice,
            "model": model,
            "backend": "elevenlabs",
        }

    def synthesize_scenes(
        self,
        scenes: list[dict],
        output_dir: str,
        voice: str = "Rachel",
        model: str = "eleven_multilingual_v2",
        speed: float = 1.0,
        stability: float = 0.35,
        similarity_boost: float = 0.75,
        style: float = 0.45,
    ) -> list[dict]:
        """Generate voiceover for each scene's voiceover_text.

        Args:
            scenes: List of scene dicts, each with a 'voiceover_text' field.
            output_dir: Directory to save audio files.
            voice: ElevenLabs voice name or ID.
            model: ElevenLabs model ID.
            speed: Speech speed (ignored for ElevenLabs).
            stability: Voice stability.
            similarity_boost: Voice similarity.
            style: Style exaggeration.

        Returns:
            List of result dicts with per-scene durations.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        results = []

        for scene in scenes:
            idx = scene.get("index", len(results))
            text = scene.get("voiceover_text", "")
            if not text:
                continue
            out_path = out_dir / f"scene_{idx:02d}_voiceover.wav"
            result = self.synthesize(
                text, str(out_path), voice=voice, model=model,
                speed=speed, stability=stability,
                similarity_boost=similarity_boost, style=style,
            )
            result["scene_index"] = idx
            results.append(result)

        return results

    def get_word_timestamps(self, audio_path: str, text: str, duration_seconds: float, language: str = "en") -> list[dict]:
        """Get word-level timestamps using ElevenLabs alignment API.

        Falls back to OpenAI Whisper or proportional estimation if alignment fails.

        Args:
            audio_path: Path to the voiceover audio file.
            text: The spoken text.
            duration_seconds: Total audio duration.
            language: Language code for Whisper hint (e.g. "en", "ar").

        Returns:
            List of dicts with word, start, and end times.
        """
        # Try ElevenLabs alignment endpoint first
        try:
            timestamps = self._elevenlabs_alignment(audio_path, text)
            if timestamps:
                logger.info("Word timestamps obtained via ElevenLabs alignment (%d words)", len(timestamps))
                return timestamps
        except Exception as e:
            logger.warning("ElevenLabs alignment failed: %s", e)

        # Fall back to OpenAI Whisper if available
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                engine = OpenAIVoiceEngine.__new__(OpenAIVoiceEngine)
                timestamps = engine._whisper_word_timestamps(audio_path, api_key, language=language)
                if timestamps:
                    logger.info("Word timestamps obtained via Whisper fallback (%d words)", len(timestamps))
                    return timestamps
            except Exception as e:
                logger.warning("Whisper word timestamps failed: %s", e)

        # Final fallback: proportional estimation
        logger.info("Using proportional word timestamp estimation")
        return OpenAIVoiceEngine._estimate_word_timestamps(None, text, duration_seconds)

    def _elevenlabs_alignment(self, audio_path: str, text: str) -> list[dict]:
        """Get word-level timestamps via ElevenLabs speech-to-speech alignment.

        Uses the ElevenLabs API alignment endpoint for accurate word timing.
        """
        import requests

        with open(audio_path, "rb") as f:
            audio_data = f.read()

        response = requests.post(
            "https://api.elevenlabs.io/v1/speech-to-speech/alignment",
            headers={"xi-api-key": self._api_key},
            files={"audio": ("audio.wav", audio_data, "audio/wav")},
            data={"text": text},
            timeout=30,
        )

        if response.status_code != 200:
            logger.debug("ElevenLabs alignment returned %d", response.status_code)
            return []

        data = response.json()
        alignment = data.get("alignment", {})
        chars = alignment.get("characters", [])
        char_starts = alignment.get("character_start_times_seconds", [])
        char_ends = alignment.get("character_end_times_seconds", [])

        if not chars or not char_starts or not char_ends:
            return []

        # Reconstruct words from character-level alignment
        timestamps = []
        current_word = ""
        word_start = None

        for i, char in enumerate(chars):
            if char == " ":
                if current_word and word_start is not None:
                    timestamps.append({
                        "word": current_word,
                        "start": round(word_start, 3),
                        "end": round(char_starts[i], 3),
                    })
                current_word = ""
                word_start = None
            else:
                if word_start is None:
                    word_start = char_starts[i]
                current_word += char

        # Last word
        if current_word and word_start is not None:
            timestamps.append({
                "word": current_word,
                "start": round(word_start, 3),
                "end": round(char_ends[-1], 3),
            })

        return timestamps

    def _resolve_voice_id(self, voice: str) -> str:
        """Resolve a voice name or ID to a voice_id.

        Accepts either a voice_id directly or a voice name (case-insensitive).
        """
        # Check if it's already a voice_id (contains no spaces, looks like an ID)
        for rec in self.RECOMMENDED_VOICES:
            if voice == rec["voice_id"] or voice.lower() == rec["name"].lower():
                return rec["voice_id"]

        # Try fetching from API voice list
        voices = self.list_voices()
        for v in voices:
            if voice == v["voice_id"] or voice.lower() == v["name"].lower():
                return v["voice_id"]

        # Assume it's a voice_id if we can't resolve it
        return voice

    def list_voices(self, language: str | None = None) -> list[dict]:
        """Fetch available voices from ElevenLabs API. Cached for the session.

        Args:
            language: Optional language code to filter voices by language support.
        """
        if self._voice_cache is not None:
            voices = self._voice_cache
        else:
            try:
                response = self._client.voices.get_all()
                voices = []
                for v in response.voices:
                    languages = self._extract_languages(v)
                    voices.append({
                        "voice_id": v.voice_id,
                        "name": v.name,
                        "description": getattr(v, "description", "") or "",
                        "category": getattr(v, "category", "premade") or "premade",
                        "preview_url": getattr(v, "preview_url", None),
                        "gender": self._extract_gender(v),
                        "languages": languages,
                        "backend": "elevenlabs",
                    })
                self._voice_cache = voices
                logger.info("Fetched %d voices from ElevenLabs API", len(voices))
            except Exception as e:
                logger.warning("Failed to fetch ElevenLabs voices: %s — using recommended list", e)
                self._voice_cache = list(self.RECOMMENDED_VOICES)
                voices = self._voice_cache

        if language:
            filtered = [v for v in voices if language in v.get("languages", ["en"])]
            if filtered:
                return filtered
            logger.info("No voices found for language '%s', returning all voices", language)
        return voices

    @staticmethod
    def _extract_gender(voice_obj: object) -> str:
        """Extract gender from voice labels if available."""
        labels = getattr(voice_obj, "labels", {}) or {}
        if isinstance(labels, dict):
            return labels.get("gender", "unknown")
        return "unknown"

    @staticmethod
    def _extract_languages(voice_obj: object) -> list[str]:
        """Extract supported language codes from voice metadata."""
        # ElevenLabs voices may have language info in various places
        languages = []

        # Check for fine_tuning.language or similar attributes
        fine_tuning = getattr(voice_obj, "fine_tuning", None)
        if fine_tuning:
            lang = getattr(fine_tuning, "language", None)
            if lang:
                languages.append(lang)

        # Check labels for language info
        labels = getattr(voice_obj, "labels", {}) or {}
        if isinstance(labels, dict):
            lang_label = labels.get("language", "")
            if lang_label:
                languages.append(lang_label)

        # Multilingual v2 voices generally support all languages
        # If no specific language metadata, assume multilingual support
        if not languages:
            languages = ["en", "ar", "es", "fr", "de", "ja", "ko", "zh", "hi", "pt"]

        return languages


# ── Music Engine ─────────────────────────────────────────────────────────────
class MusicEngine:
    """Background music via Freesound API (royalty-free tracks) with local cache.

    Searches Freesound by mood keyword, downloads the preview MP3, converts
    to WAV, trims/loops to the requested duration, and caches for reuse.
    Falls back to programmatic tone generation if no API key is set.
    """

    MOOD_QUERIES = {
        "upbeat": {"query": "upbeat background music loop", "description": "Upbeat and energetic"},
        "calm": {"query": "calm ambient background music", "description": "Calm and relaxing"},
        "dramatic": {"query": "dramatic cinematic background music", "description": "Deep and dramatic"},
        "corporate": {"query": "corporate background music loop", "description": "Light and professional"},
        "playful": {"query": "playful cheerful background music", "description": "Bright and cheerful"},
    }

    FREESOUND_SEARCH_URL = "https://freesound.org/apiv2/search/text/"

    def __init__(self) -> None:
        """Initialize MusicEngine with cache directory and optional Freesound API key."""
        self._cache_dir = ASSETS_MUSIC_DIR
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._api_key = os.getenv("FREESOUND_API_KEY")

    def _search_freesound(self, query: str) -> dict | None:
        """Search Freesound for a track matching the query. Returns the best result or None."""
        if not self._api_key:
            return None

        import requests

        try:
            resp = requests.get(
                self.FREESOUND_SEARCH_URL,
                params={
                    "query": query,
                    "filter": "duration:[5 TO 120]",
                    "fields": "id,name,previews,duration,license,tags",
                    "sort": "rating_desc",
                    "page_size": 5,
                    "token": self._api_key,
                },
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            if results:
                return results[0]
        except Exception as e:
            logger.warning("Freesound search failed: %s", e)

        return None

    def _download_preview(self, preview_url: str, output_path: Path) -> bool:
        """Download a Freesound preview MP3 and convert to WAV."""
        import requests

        try:
            resp = requests.get(preview_url, timeout=30)
            resp.raise_for_status()

            # Save as mp3 first
            mp3_path = output_path.with_suffix(".mp3")
            mp3_path.write_bytes(resp.content)

            # Convert mp3 to wav using pydub
            from pydub import AudioSegment

            audio = AudioSegment.from_mp3(str(mp3_path))
            audio.export(str(output_path), format="wav")
            mp3_path.unlink()  # Clean up mp3
            return True
        except Exception as e:
            logger.warning("Freesound download failed: %s", e)
            return False

    def get_track(self, mood: str, duration_seconds: float, output_path: str) -> dict:
        """Get a background music track for the given mood and duration.

        Priority:
        1. Use cached track from assets/music/ if available
        2. Search Freesound API for a matching track (requires FREESOUND_API_KEY)
        3. Fall back to programmatic tone generation

        Args:
            mood: One of upbeat, calm, dramatic, corporate, playful.
            duration_seconds: Target duration in seconds.
            output_path: Where to save the resulting audio file.

        Returns:
            Dict with audio_path, duration_seconds, mood, and source.
        """
        mood_config = self.MOOD_QUERIES.get(mood, self.MOOD_QUERIES["corporate"])
        cached = self._cache_dir / f"{mood}.wav"
        source = "generated"

        # 1. Try cached track
        if cached.exists():
            audio = _load_wav_samples(str(cached))
            target_samples = int(duration_seconds * 44100)
            audio = _loop_and_trim(audio, target_samples)
            source = "cached"
        else:
            # 2. Try Freesound API
            result = self._search_freesound(mood_config["query"])
            if result:
                preview_url = result.get("previews", {}).get("preview-hq-mp3")
                if preview_url and self._download_preview(preview_url, cached):
                    audio = _load_wav_samples(str(cached))
                    target_samples = int(duration_seconds * 44100)
                    audio = _loop_and_trim(audio, target_samples)
                    source = "freesound"
                    logger.info("Downloaded track from Freesound: %s", result.get("name", "unknown"))
                else:
                    audio = self._fallback_generate(mood_config, duration_seconds)
            else:
                audio = self._fallback_generate(mood_config, duration_seconds)

        # Apply fade-in (0.5s) and fade-out (1.0s)
        audio = _apply_fades(audio, sample_rate=44100, fade_in=0.5, fade_out=1.0)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_wav(str(out), audio, sample_rate=44100)

        actual_duration = len(audio) / 44100.0

        return {
            "audio_path": str(out),
            "duration_seconds": round(actual_duration, 2),
            "mood": mood,
            "source": source,
        }

    def _fallback_generate(self, mood_config: dict, duration_seconds: float) -> list[float]:
        """Generate a simple tonal track as fallback when Freesound is unavailable."""
        # Map moods to simple tone parameters
        fallback_params = {
            "upbeat": (440, 130),
            "calm": (330, 70),
            "dramatic": (220, 90),
            "corporate": (392, 100),
            "playful": (523, 140),
        }
        freq, bpm = fallback_params.get(
            mood_config.get("query", "").split()[0],
            (392, 100),
        )
        return _generate_tone_track(
            frequency=freq,
            tempo_bpm=bpm,
            duration_seconds=duration_seconds,
            sample_rate=44100,
        )

    def list_tracks(self) -> list[dict]:
        """Return available mood tracks with metadata."""
        tracks = []
        for mood, config in self.MOOD_QUERIES.items():
            cached = self._cache_dir / f"{mood}.wav"
            tracks.append({
                "mood": mood,
                "description": config["description"],
                "cached": cached.exists(),
                "freesound_enabled": self._api_key is not None,
            })
        return tracks


# ── Factory Function ─────────────────────────────────────────────────────────
def create_voice_engine() -> OpenAIVoiceEngine | ElevenLabsVoiceEngine:
    """Create and return the best available voice engine.

    Priority: ElevenLabs (premium) > OpenAI TTS (default).
    Raises RuntimeError if no API key is available.
    """
    if os.getenv("ELEVENLABS_API_KEY"):
        engine = ElevenLabsVoiceEngine()
        logger.info("Voice engine initialized: ElevenLabs (premium)")
        return engine

    if os.getenv("OPENAI_API_KEY"):
        engine = OpenAIVoiceEngine()
        logger.info("Voice engine initialized: OpenAI TTS")
        return engine

    raise RuntimeError(
        "No voice API key found. Set ELEVENLABS_API_KEY (premium) or "
        "OPENAI_API_KEY in your .env file to enable voice generation."
    )


# ── Audio Utility Functions ──────────────────────────────────────────────────
def _get_wav_duration(path: str) -> float:
    """Get the duration of a WAV file in seconds.

    Some WAV producers (e.g. OpenAI TTS) write an invalid nframes value
    (0x7FFFFFFF). When detected, we fall back to computing duration from
    file size and audio parameters.
    """
    with wave.open(path, "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()

        # Detect bogus frame count (max int32 = 2147483647)
        if frames >= 2147483647 or frames <= 0:
            file_size = os.path.getsize(path)
            # WAV header is typically 44 bytes
            data_size = max(0, file_size - 44)
            bytes_per_frame = channels * sample_width
            if bytes_per_frame > 0 and rate > 0:
                return data_size / (bytes_per_frame * rate)
            return 0.0

        return frames / float(rate)


def _load_wav_samples(path: str) -> list[float]:
    """Load a WAV file and return samples as a list of floats (-1.0 to 1.0)."""
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width == 2:
        fmt = f"<{n_frames * n_channels}h"
        int_samples = struct.unpack(fmt, raw)
        samples = [s / 32768.0 for s in int_samples]
    else:
        samples = [0.0] * n_frames

    # Mix to mono if stereo
    if n_channels == 2:
        mono = []
        for i in range(0, len(samples), 2):
            mono.append((samples[i] + samples[i + 1]) / 2.0)
        samples = mono

    return samples


def _loop_and_trim(samples: list[float], target_length: int, crossfade_seconds: float = 0.25) -> list[float]:
    """Loop or trim audio samples to match target length with crossfade at loop boundaries.

    When the audio needs to loop, a short crossfade is applied at each loop
    point to eliminate audible clicks.
    """
    if len(samples) == 0:
        return [0.0] * target_length

    src_len = len(samples)

    # If source is long enough, just trim
    if src_len >= target_length:
        return samples[:target_length]

    crossfade_samples = min(int(crossfade_seconds * 44100), src_len // 4)

    result = list(samples)

    while len(result) < target_length:
        remaining = target_length - len(result)

        if crossfade_samples > 0 and len(result) >= crossfade_samples:
            # Crossfade: blend the tail of current result with the head of next loop
            for i in range(crossfade_samples):
                fade_out = 1.0 - (i / crossfade_samples)
                fade_in = i / crossfade_samples
                idx = len(result) - crossfade_samples + i
                result[idx] = result[idx] * fade_out + samples[i] * fade_in

            # Append the rest of the loop (after crossfade region)
            chunk = samples[crossfade_samples:remaining + crossfade_samples]
            result.extend(chunk)
        else:
            # No crossfade possible — just append
            result.extend(samples[:remaining])

    return result[:target_length]


def _generate_tone_track(
    frequency: float,
    tempo_bpm: int,
    duration_seconds: float,
    sample_rate: int = 44100,
) -> list[float]:
    """Generate a simple tonal background track with rhythmic pulsing.

    Creates a layered tone with a rhythmic amplitude modulation
    to give it a subtle musical feel.
    """
    n_samples = int(duration_seconds * sample_rate)
    beat_freq = tempo_bpm / 60.0  # beats per second

    samples = []
    for i in range(n_samples):
        t = i / sample_rate

        # Base tone (fundamental)
        base = math.sin(2 * math.pi * frequency * t) * 0.15

        # Fifth interval for richness
        fifth = math.sin(2 * math.pi * frequency * 1.5 * t) * 0.08

        # Sub-bass octave
        sub = math.sin(2 * math.pi * frequency * 0.5 * t) * 0.10

        # Rhythmic pulse envelope
        beat_phase = (t * beat_freq) % 1.0
        pulse = 0.6 + 0.4 * math.exp(-beat_phase * 4)

        sample = (base + fifth + sub) * pulse
        samples.append(max(-1.0, min(1.0, sample)))

    return samples


def _apply_fades(
    samples: list[float],
    sample_rate: int,
    fade_in: float = 0.5,
    fade_out: float = 1.0,
) -> list[float]:
    """Apply fade-in and fade-out to audio samples."""
    n = len(samples)
    fade_in_samples = int(fade_in * sample_rate)
    fade_out_samples = int(fade_out * sample_rate)

    result = list(samples)

    # Fade in
    for i in range(min(fade_in_samples, n)):
        result[i] *= i / fade_in_samples

    # Fade out
    for i in range(min(fade_out_samples, n)):
        idx = n - 1 - i
        result[idx] *= i / fade_out_samples

    return result


def _write_wav(path: str, samples: list[float], sample_rate: int = 44100) -> None:
    """Write samples to a WAV file (16-bit mono)."""
    int_samples = []
    for s in samples:
        clamped = max(-1.0, min(1.0, s))
        int_samples.append(int(clamped * 32767))

    raw = struct.pack(f"<{len(int_samples)}h", *int_samples)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
