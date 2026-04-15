"""Audio engines for voiceover (OpenAI TTS, Replicate) and background music generation."""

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

LANGUAGE_VOICE_MAP_REPLICATE: dict[str, str] = {
    "ar": "Deep_Voice_Man",
    "en": "Friendly_Person",
    "es": "Calm_Woman",
    "fr": "Elegant_Man",
    "de": "Imposing_Manner",
    "ja": "Lively_Girl",
    "ko": "Lively_Girl",
    "zh": "Wise_Woman",
    "hi": "Patient_Man",
    "pt": "Casual_Guy",
}

LANGUAGE_BOOST_MAP_REPLICATE: dict[str, str] = {
    "ar": "Arabic",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "hi": "Hindi",
    "pt": "Portuguese",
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


# ── Replicate Voice Engine ───────────────────────────────────────────────────
class ReplicateVoiceEngine:
    """Text-to-speech via Replicate (minimax/speech-02-hd) — multilingual, production-grade voices."""

    MODEL_ID = "minimax/speech-02-hd"

    RECOMMENDED_VOICES = [
        {
            "voice_id": "Friendly_Person",
            "name": "Friendly Person",
            "description": "Warm, approachable — default for English ads",
            "category": "premade",
            "gender": "neutral",
            "use_case": "friendly_narrator",
        },
        {
            "voice_id": "Wise_Woman",
            "name": "Wise Woman",
            "description": "Measured female narrator — informative and premium brands",
            "category": "premade",
            "gender": "female",
            "use_case": "authoritative_female",
        },
        {
            "voice_id": "Deep_Voice_Man",
            "name": "Deep Voice Man",
            "description": "Deep, authoritative male — professional ads, strong for Arabic",
            "category": "premade",
            "gender": "male",
            "use_case": "authoritative_narrator",
        },
        {
            "voice_id": "Calm_Woman",
            "name": "Calm Woman",
            "description": "Soft, calm female — luxury, wellness, beauty",
            "category": "premade",
            "gender": "female",
            "use_case": "calm_female",
        },
        {
            "voice_id": "Inspirational_girl",
            "name": "Inspirational Girl",
            "description": "Young, uplifting female — social and Gen Z energy",
            "category": "premade",
            "gender": "female",
            "use_case": "young_casual",
        },
        {
            "voice_id": "Elegant_Man",
            "name": "Elegant Man",
            "description": "Refined male — luxury, fashion, editorial",
            "category": "premade",
            "gender": "male",
            "use_case": "luxury_male",
        },
        {
            "voice_id": "Imposing_Manner",
            "name": "Imposing Manner",
            "description": "Commanding male — dramatic, cinematic trailers",
            "category": "premade",
            "gender": "male",
            "use_case": "dramatic_male",
        },
        {
            "voice_id": "Lively_Girl",
            "name": "Lively Girl",
            "description": "Energetic young female — upbeat and playful",
            "category": "premade",
            "gender": "female",
            "use_case": "upbeat_female",
        },
        {
            "voice_id": "Patient_Man",
            "name": "Patient Man",
            "description": "Calm, measured male — tutorials and explainers",
            "category": "premade",
            "gender": "male",
            "use_case": "explainer_male",
        },
        {
            "voice_id": "Casual_Guy",
            "name": "Casual Guy",
            "description": "Relaxed conversational male — lifestyle and social",
            "category": "premade",
            "gender": "male",
            "use_case": "casual_male",
        },
    ]

    VALID_EMOTIONS = ("auto", "neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised")

    def __init__(self) -> None:
        """Initialize the Replicate client."""
        self._api_key = os.getenv("REPLICATE_API_TOKEN")
        if not self._api_key:
            raise RuntimeError(
                "REPLICATE_API_TOKEN not found in environment. "
                "Set it in your .env file to enable Replicate voice generation."
            )
        import replicate

        self._client = replicate.Client(api_token=self._api_key)

    def synthesize(
        self,
        text: str,
        output_path: str,
        voice: str = "Friendly_Person",
        model: str = MODEL_ID,
        speed: float = 1.0,
        emotion: str = "auto",
        pitch: int = 0,
        volume: float = 1.0,
        language_boost: str = "Automatic",
    ) -> dict:
        """Generate speech from text and save to file.

        Args:
            text: The text to convert to speech.
            output_path: Where to save the WAV file.
            voice: Replicate minimax voice_id (see RECOMMENDED_VOICES).
            model: Replicate model slug. Defaults to minimax/speech-02-hd.
            speed: Speech speed (0.5-2.0).
            emotion: One of VALID_EMOTIONS; "auto" lets the model infer.
            pitch: Pitch shift in semitones (-12 to 12).
            volume: Output volume (0-10, 1.0 default).
            language_boost: Language hint (e.g. "English", "Arabic", "Automatic").

        Returns:
            Dict with audio_path, duration_seconds, voice, model, backend.
        """
        if emotion not in self.VALID_EMOTIONS:
            raise ValueError(
                f"Invalid emotion '{emotion}'. Use one of: {', '.join(self.VALID_EMOTIONS)}"
            )

        voice_id = self._resolve_voice_id(voice)

        output = self._client.run(
            model,
            input={
                "text": text,
                "voice_id": voice_id,
                "speed": speed,
                "emotion": emotion,
                "pitch": pitch,
                "volume": volume,
                "language_boost": language_boost,
                "english_normalization": True,
                "sample_rate": 32000,
                "bitrate": 128000,
                "channel": "mono",
            },
        )

        # replicate>=1.0 returns a FileOutput. Older callers may return a URL string or iterable of bytes.
        if hasattr(output, "read"):
            audio_bytes = output.read()
        elif isinstance(output, (bytes, bytearray)):
            audio_bytes = bytes(output)
        elif isinstance(output, str):
            import requests

            audio_bytes = requests.get(output, timeout=60).content
        else:
            audio_bytes = b"".join(output)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # minimax returns mp3; convert to WAV so downstream (moviepy + _get_wav_duration) stays happy.
        self._mp3_bytes_to_wav(audio_bytes, out)

        duration = _get_wav_duration(str(out))

        return {
            "audio_path": str(out),
            "duration_seconds": round(duration, 2),
            "voice": voice_id,
            "model": model,
            "backend": "replicate",
        }

    def synthesize_scenes(
        self,
        scenes: list[dict],
        output_dir: str,
        voice: str = "Friendly_Person",
        model: str = MODEL_ID,
        speed: float = 1.0,
        emotion: str = "auto",
        pitch: int = 0,
        volume: float = 1.0,
        language_boost: str = "Automatic",
    ) -> list[dict]:
        """Generate voiceover for each scene's voiceover_text."""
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
                speed=speed, emotion=emotion, pitch=pitch,
                volume=volume, language_boost=language_boost,
            )
            result["scene_index"] = idx
            results.append(result)

        return results

    WHISPER_MODEL_ID = "vaibhavs10/incredibly-fast-whisper"

    # incredibly-fast-whisper expects full lowercase language names, not ISO codes.
    _WHISPER_LANG_NAMES = {
        "en": "english", "ar": "arabic", "es": "spanish", "fr": "french",
        "de": "german", "ja": "japanese", "ko": "korean", "zh": "chinese",
        "hi": "hindi", "pt": "portuguese",
    }

    def get_word_timestamps(self, audio_path: str, text: str, duration_seconds: float, language: str = "en") -> list[dict]:
        """Get word-level timestamps.

        Prefers Replicate's vaibhavs10/incredibly-fast-whisper (keeps the pipeline Replicate-only).
        Falls back to OpenAI Whisper API → faster-whisper → proportional estimation.
        """
        try:
            timestamps = self._replicate_whisper_word_timestamps(audio_path, language=language)
            if timestamps:
                logger.info(
                    "Word timestamps via Replicate incredibly-fast-whisper (%d words)", len(timestamps)
                )
                return timestamps
        except Exception as e:
            logger.warning("Replicate incredibly-fast-whisper failed: %s", e)

        # Fallback chain: OpenAI Whisper API → local faster-whisper → proportional.
        try:
            engine = OpenAIVoiceEngine.__new__(OpenAIVoiceEngine)
            return engine.get_word_timestamps(audio_path, text, duration_seconds, language=language)
        except Exception as e:
            logger.warning("Whisper fallback chain failed: %s", e)
            return OpenAIVoiceEngine._estimate_word_timestamps(None, text, duration_seconds)

    def _replicate_whisper_word_timestamps(self, audio_path: str, language: str = "en") -> list[dict]:
        """Word-level timestamps via Replicate's vaibhavs10/incredibly-fast-whisper (whisper-large-v3)."""
        whisper_lang = self._WHISPER_LANG_NAMES.get(language, "english")

        with open(audio_path, "rb") as f:
            output = self._client.run(
                self.WHISPER_MODEL_ID,
                input={
                    "audio": f,
                    "task": "transcribe",
                    "timestamp": "word",
                    "batch_size": 24,
                    "language": whisper_lang,
                },
            )

        if not isinstance(output, dict):
            return []

        timestamps = []
        for chunk in output.get("chunks", []) or []:
            ts = chunk.get("timestamp") or [None, None]
            start, end = ts[0], ts[1] if len(ts) > 1 else None
            if start is None or end is None:
                continue
            word = (chunk.get("text") or "").strip()
            if not word:
                continue
            timestamps.append({
                "word": word,
                "start": round(float(start), 3),
                "end": round(float(end), 3),
            })
        return timestamps

    def _resolve_voice_id(self, voice: str) -> str:
        """Resolve a voice name or voice_id to a minimax voice_id."""
        for rec in self.RECOMMENDED_VOICES:
            if voice == rec["voice_id"] or voice.lower() == rec["name"].lower():
                return rec["voice_id"]
        # Assume caller passed a voice_id that isn't in RECOMMENDED_VOICES.
        return voice

    def list_voices(self, language: str | None = None) -> list[dict]:
        """Return the curated Replicate minimax voice list.

        minimax/speech-02-hd voices are multilingual — every entry is tagged with all supported language codes.
        If ``language`` is provided, the recommended voice for that language is sorted to the front.
        """
        supported = ["en", "ar", "es", "fr", "de", "ja", "ko", "zh", "hi", "pt"]
        voices = []
        for rec in self.RECOMMENDED_VOICES:
            v = dict(rec)
            v["languages"] = supported
            v["backend"] = "replicate"
            voices.append(v)

        if language and language in LANGUAGE_VOICE_MAP_REPLICATE:
            recommended = LANGUAGE_VOICE_MAP_REPLICATE[language]
            voices.sort(key=lambda v: 0 if v["voice_id"] == recommended else 1)
        return voices

    @staticmethod
    def _mp3_bytes_to_wav(mp3_bytes: bytes, output_path: Path) -> None:
        """Convert mp3 bytes to a 22050 Hz 16-bit mono WAV at output_path."""
        import tempfile

        from pydub import AudioSegment

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(mp3_bytes)
            tmp_path = tmp.name

        try:
            audio = AudioSegment.from_file(tmp_path, format="mp3")
            audio = audio.set_channels(1).set_frame_rate(22050).set_sample_width(2)
            audio.export(str(output_path), format="wav")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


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
def create_voice_engine() -> OpenAIVoiceEngine | ReplicateVoiceEngine:
    """Create and return the best available voice engine.

    Priority: Replicate (minimax/speech-02-hd, premium multilingual) > OpenAI TTS (default).
    Raises RuntimeError if no API key is available.
    """
    if os.getenv("REPLICATE_API_TOKEN"):
        engine = ReplicateVoiceEngine()
        logger.info("Voice engine initialized: Replicate (minimax/speech-02-hd)")
        return engine

    if os.getenv("OPENAI_API_KEY"):
        engine = OpenAIVoiceEngine()
        logger.info("Voice engine initialized: OpenAI TTS")
        return engine

    raise RuntimeError(
        "No voice API key found. Set REPLICATE_API_TOKEN (premium) or "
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
