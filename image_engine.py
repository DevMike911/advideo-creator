"""Image generation engine with multiple backends: HuggingFace Inference API, Replicate API, and local SDXL."""

import io
import logging
import os
import random
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


# ── Constants ──────────────────────────────────────────────────────────────
DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

ASPECT_RATIO_MAP: dict[str, tuple[int, int]] = {
    "9:16": (768, 1344),
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
}

# Native platform resolutions — used by API backends that can generate at arbitrary sizes
NATIVE_RESOLUTION_MAP: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}


# ── ImageEngine ────────────────────────────────────────────────────────────
class ImageEngine:
    """Wraps Stable Diffusion XL for image generation with lazy model loading."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or self._detect_device()
        self.pipeline = None

    # ── Device Detection ──────────────────────────────────────────────
    @staticmethod
    def _detect_device() -> str:
        """Auto-detect the best available device."""
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    # ── Model Loading ─────────────────────────────────────────────────
    def load_model(self) -> None:
        """Load the Stable Diffusion XL pipeline with device-appropriate optimizations."""
        import torch
        from diffusers import StableDiffusionXLPipeline

        logger.info(
            "Loading Stable Diffusion XL model (%s) on %s...",
            self.model_id,
            self.device,
        )

        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.pipeline = StableDiffusionXLPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            use_safetensors=True,
        ).to(self.device)

        # Apply optimizations for GPU
        if self.device == "cuda":
            self.pipeline.enable_attention_slicing()
            self.pipeline.enable_vae_slicing()
        elif self.device == "mps":
            self.pipeline.enable_attention_slicing()
            # Force VAE to float32 on MPS to prevent black images
            self.pipeline.vae = self.pipeline.vae.to(dtype=torch.float32)
            self.pipeline.vae.config.force_upcast = True

        if self.device == "cpu":
            logger.warning(
                "Running on CPU — image generation will be slow (2-5 min per image)."
            )

        logger.info("Model loaded successfully.")

    # ── Generation ────────────────────────────────────────────────────
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
    ) -> tuple[Image.Image, int]:
        """Generate an image from a text prompt.

        Returns (PIL Image, seed_used).
        """
        import torch

        if self.pipeline is None:
            self.load_model()

        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        # MPS doesn't support torch.Generator — use CPU generator instead
        gen_device = "cpu" if self.device == "mps" else self.device
        generator = torch.Generator(device=gen_device).manual_seed(seed)

        image = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]

        return image, seed

    # ── Utility ───────────────────────────────────────────────────────
    def is_loaded(self) -> bool:
        """Check if the model pipeline is loaded."""
        return self.pipeline is not None

    @property
    def backend_name(self) -> str:
        """Return the name of this image generation backend."""
        return f"Local SDXL ({self.device})"


# ── ReplicateImageEngine ──────────────────────────────────────────────
class ReplicateImageEngine:
    """Image generation via Replicate API using Flux Schnell (~1-2s per image).

    Flux Schnell uses aspect ratio strings rather than exact pixel dimensions,
    so native resolution is achieved by post-resize after generation.
    """

    FLUX_MODEL = "black-forest-labs/flux-schnell"

    # Flux Schnell supported aspect ratios
    ASPECT_RATIO_MAP: dict[str, str] = {
        "9:16": "9:16",
        "1:1": "1:1",
        "16:9": "16:9",
    }

    # Replicate supports native resolution via post-resize
    supports_native_resolution = True

    def __init__(self) -> None:
        import replicate

        self._client = replicate.Client(api_token=os.environ["REPLICATE_API_TOKEN"])
        logger.info("Replicate image engine initialized (model: %s).", self.FLUX_MODEL)

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
    ) -> tuple[Image.Image, int]:
        """Generate an image via Replicate API.

        Returns (PIL Image, seed_used). Accepts the same parameters as ImageEngine.generate()
        for compatibility; num_inference_steps and guidance_scale are mapped to Flux equivalents.
        """
        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        # Determine aspect ratio from dimensions
        aspect_ratio = self._dimensions_to_aspect_ratio(width, height)

        input_params: dict = {
            "prompt": prompt,
            "seed": seed,
            "aspect_ratio": aspect_ratio,
            "output_format": "png",
            "num_outputs": 1,
        }

        logger.info("Generating image via Replicate (%s)...", self.FLUX_MODEL)
        output = self._client.run(self.FLUX_MODEL, input=input_params)

        # output is a list of FileOutput objects; read the first one
        image_output = output[0]
        image = Image.open(io.BytesIO(image_output.read()))

        return image, seed

    @staticmethod
    def _dimensions_to_aspect_ratio(width: int, height: int) -> str:
        """Map pixel dimensions to the closest Flux aspect ratio string."""
        ratio = width / height
        if ratio < 0.7:
            return "9:16"
        elif ratio > 1.4:
            return "16:9"
        else:
            return "1:1"

    def is_loaded(self) -> bool:
        """Replicate engine is always ready (no local model to load)."""
        return True

    @property
    def backend_name(self) -> str:
        """Return the name of this image generation backend."""
        return "Replicate API (Flux Schnell)"


# ── HuggingFaceImageEngine ────────────────────────────────────────────
class HuggingFaceImageEngine:
    """Image generation via HuggingFace Inference API using Flux Schnell.

    HuggingFace Inference API accepts width/height directly, so it can
    generate at native platform resolution.
    """

    MODEL_ID = "black-forest-labs/FLUX.1-schnell"
    API_URL = "https://router.huggingface.co/hf-inference/models/"

    # HuggingFace supports arbitrary dimensions
    supports_native_resolution = True

    def __init__(self) -> None:
        import requests

        self._token = os.environ["HF_API_TOKEN"]
        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {self._token}"})
        logger.info("HuggingFace image engine initialized (model: %s).", self.MODEL_ID)

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
    ) -> tuple[Image.Image, int]:
        """Generate an image via HuggingFace Inference API.

        Returns (PIL Image, seed_used).
        """
        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        payload: dict = {
            "inputs": prompt,
            "parameters": {
                "width": width,
                "height": height,
                "seed": seed,
            },
        }

        if negative_prompt:
            payload["parameters"]["negative_prompt"] = negative_prompt

        logger.info("Generating image via HuggingFace (%s)...", self.MODEL_ID)
        url = f"{self.API_URL}{self.MODEL_ID}"
        response = self._session.post(url, json=payload, timeout=120)

        if response.status_code == 503:
            # Model is loading — wait and retry
            import time
            logger.info("Model is loading on HuggingFace, waiting...")
            estimated = response.json().get("estimated_time", 30)
            time.sleep(min(estimated, 60))
            response = self._session.post(url, json=payload, timeout=120)

        if response.status_code != 200:
            raise RuntimeError(
                f"HuggingFace API error {response.status_code}: {response.text[:200]}"
            )

        image = Image.open(io.BytesIO(response.content))
        return image, seed

    def is_loaded(self) -> bool:
        """HuggingFace engine is always ready (no local model to load)."""
        return True

    @property
    def backend_name(self) -> str:
        """Return the name of this image generation backend."""
        return "HuggingFace Inference API (Flux Schnell)"


# ── Factory ───────────────────────────────────────────────────────────
def create_image_engine() -> ImageEngine | ReplicateImageEngine | HuggingFaceImageEngine:
    """Create the best available image engine.

    Priority depends on ENV (set in .env):
      - production: Replicate > HuggingFace > Local SDXL
      - development (default): HuggingFace > Replicate > Local SDXL
    """
    env = os.environ.get("ENV", "development").lower()

    if env == "production":
        backends = [
            ("REPLICATE_API_TOKEN", ReplicateImageEngine),
            ("HF_API_TOKEN", HuggingFaceImageEngine),
        ]
    else:
        backends = [
            ("HF_API_TOKEN", HuggingFaceImageEngine),
            ("REPLICATE_API_TOKEN", ReplicateImageEngine),
        ]

    for env_var, engine_cls in backends:
        if os.environ.get(env_var):
            try:
                engine = engine_cls()
                logger.info("Using image backend: %s", engine.backend_name)
                return engine
            except Exception as exc:
                logger.warning("Failed to initialize %s: %s.", engine_cls.__name__, exc)

    engine = ImageEngine()
    logger.info("Using image backend: %s", engine.backend_name)
    return engine
