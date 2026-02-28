"""Brand profile management for consistent ad creation across projects."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

BRAND_PROFILES_DIR = Path.home() / ".advideo" / "brand_profiles"


class BrandProfileManager:
    """Manage brand profiles stored as JSON files in ~/.advideo/brand_profiles/."""

    PROFILE_SCHEMA_KEYS = {
        "brand_name": str,
        "tone": str,
        "forbidden_phrases": list,
        "color_palette": list,
        "logo_path": str,
        "preferred_voice": str,
        "preferred_style": str,
        "target_demographics": str,
        "preferred_templates": list,
        "forbidden_templates": list,
    }

    def __init__(self, profiles_dir: Path | None = None) -> None:
        """Initialize with optional custom profiles directory."""
        self._dir = profiles_dir or BRAND_PROFILES_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

    def _profile_path(self, brand_name: str) -> Path:
        """Return the file path for a brand profile."""
        safe_name = brand_name.lower().replace(" ", "-").replace("/", "-")
        return self._dir / f"{safe_name}.json"

    def save_profile(self, profile: dict) -> dict:
        """Save a brand profile to disk.

        Args:
            profile: Dict with brand profile fields. Must include 'brand_name'.

        Returns:
            Dict with saved path and status.
        """
        brand_name = profile.get("brand_name", "").strip()
        if not brand_name:
            return {"error": "brand_name is required."}

        # Build clean profile with only known keys
        clean = {"brand_name": brand_name}
        for key in self.PROFILE_SCHEMA_KEYS:
            if key in profile and key != "brand_name":
                clean[key] = profile[key]

        path = self._profile_path(brand_name)
        path.write_text(json.dumps(clean, indent=2))
        logger.info("Saved brand profile: %s", brand_name)

        return {
            "brand_name": brand_name,
            "path": str(path),
            "status": "saved",
        }

    def load_profile(self, brand_name: str) -> dict:
        """Load a brand profile by name.

        Args:
            brand_name: The brand name to look up.

        Returns:
            The profile dict, or an error dict if not found.
        """
        path = self._profile_path(brand_name)
        if not path.exists():
            return {"error": f"Brand profile '{brand_name}' not found."}

        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            return {"error": f"Failed to read brand profile: {e}"}

    def list_profiles(self) -> list[dict]:
        """List all saved brand profiles with summary info.

        Returns:
            List of dicts with brand_name, tone, and path for each profile.
        """
        profiles = []
        for path in sorted(self._dir.glob("*.json")):
            try:
                data = json.loads(path.read_text())
                profiles.append({
                    "brand_name": data.get("brand_name", path.stem),
                    "tone": data.get("tone", ""),
                    "preferred_voice": data.get("preferred_voice", ""),
                    "preferred_style": data.get("preferred_style", ""),
                    "path": str(path),
                })
            except (json.JSONDecodeError, OSError):
                continue
        return profiles

    def delete_profile(self, brand_name: str) -> dict:
        """Delete a brand profile by name.

        Args:
            brand_name: The brand name to delete.

        Returns:
            Dict with status or error.
        """
        path = self._profile_path(brand_name)
        if not path.exists():
            return {"error": f"Brand profile '{brand_name}' not found."}

        path.unlink()
        logger.info("Deleted brand profile: %s", brand_name)
        return {"brand_name": brand_name, "status": "deleted"}
