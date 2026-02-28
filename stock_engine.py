"""Stock video engine — Pexels Video API integration for motion footage."""

import logging
import os
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
PEXELS_API_BASE = "https://api.pexels.com/videos"
DEFAULT_QUALITY = "hd"
ORIENTATION_MAP = {
    "9:16": "portrait",
    "1:1": "square",
    "16:9": "landscape",
    "portrait": "portrait",
    "landscape": "landscape",
    "square": "square",
}


class StockVideoEngine:
    """Search and download stock video clips from Pexels.

    Requires PEXELS_API_KEY environment variable. Free tier allows
    200 requests/hour with attribution required.
    """

    def __init__(self) -> None:
        """Initialize with API key from environment."""
        self._api_key = os.getenv("PEXELS_API_KEY", "")
        self._last_request_time = 0.0
        self._min_request_interval = 0.5  # Rate limiting: max 2 req/sec

    @property
    def available(self) -> bool:
        """Check if Pexels API is configured."""
        return bool(self._api_key)

    def _rate_limit(self) -> None:
        """Enforce minimum interval between API requests."""
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self._min_request_interval:
            time.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.monotonic()

    def search_videos(
        self,
        query: str,
        orientation: str = "portrait",
        min_duration: float = 0,
        max_duration: float = 30,
        count: int = 3,
    ) -> list[dict]:
        """Search Pexels for stock video clips.

        Args:
            query: Search query (e.g., "coffee shop", "sunset cityscape").
            orientation: Video orientation — portrait, landscape, or square.
            min_duration: Minimum clip duration in seconds.
            max_duration: Maximum clip duration in seconds.
            count: Number of results to return (max 15).

        Returns:
            List of video result dicts with id, url, thumbnail, duration,
            width, height, and video_files.

        Raises:
            RuntimeError: If PEXELS_API_KEY is not set.
        """
        if not self._api_key:
            raise RuntimeError(
                "PEXELS_API_KEY not set. Add it to your .env file to enable stock video. "
                "Get a free key at https://www.pexels.com/api/"
            )

        # Normalize orientation
        orientation = ORIENTATION_MAP.get(orientation, orientation)

        self._rate_limit()

        params = {
            "query": query,
            "orientation": orientation,
            "per_page": min(count * 2, 30),  # Fetch extra to filter by duration
            "size": "medium",
        }

        try:
            resp = requests.get(
                f"{PEXELS_API_BASE}/search",
                headers={"Authorization": self._api_key},
                params=params,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            logger.error("Pexels API search failed: %s", e)
            return []

        results = []
        for video in data.get("videos", []):
            duration = video.get("duration", 0)
            if min_duration <= duration <= max_duration:
                # Pick best video file per quality tier
                video_files = []
                for vf in video.get("video_files", []):
                    video_files.append({
                        "id": vf.get("id"),
                        "quality": vf.get("quality", ""),
                        "width": vf.get("width", 0),
                        "height": vf.get("height", 0),
                        "link": vf.get("link", ""),
                        "file_type": vf.get("file_type", ""),
                    })

                results.append({
                    "id": video.get("id"),
                    "url": video.get("url", ""),
                    "thumbnail": (video.get("image", "") or
                                  video.get("video_pictures", [{}])[0].get("picture", "")),
                    "duration": duration,
                    "width": video.get("width", 0),
                    "height": video.get("height", 0),
                    "video_files": video_files,
                    "user": video.get("user", {}).get("name", "Unknown"),
                })

            if len(results) >= count:
                break

        return results

    def download_video(
        self,
        video_id: int | str,
        quality: str = "hd",
        output_dir: str = ".",
    ) -> str:
        """Download a stock video clip from Pexels.

        Args:
            video_id: Pexels video ID.
            quality: Preferred quality — "hd" or "sd".
            output_dir: Directory to save the downloaded file.

        Returns:
            Path to the downloaded video file.

        Raises:
            RuntimeError: If PEXELS_API_KEY is not set or download fails.
        """
        if not self._api_key:
            raise RuntimeError("PEXELS_API_KEY not set.")

        self._rate_limit()

        # Fetch video details
        try:
            resp = requests.get(
                f"{PEXELS_API_BASE}/videos/{video_id}",
                headers={"Authorization": self._api_key},
                timeout=15,
            )
            resp.raise_for_status()
            video = resp.json()
        except requests.RequestException as e:
            raise RuntimeError(f"Failed to fetch video {video_id}: {e}") from e

        # Select best video file for requested quality
        video_files = video.get("video_files", [])
        if not video_files:
            raise RuntimeError(f"No video files found for video {video_id}")

        selected = self._select_quality(video_files, quality)
        if not selected:
            raise RuntimeError(f"No suitable video file for quality '{quality}'")

        download_url = selected["link"]

        # Download the file
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = selected.get("file_type", "video/mp4").split("/")[-1]
        if ext not in ("mp4", "webm", "mov"):
            ext = "mp4"
        out_path = out_dir / f"stock_{video_id}.{ext}"

        try:
            logger.info("Downloading stock video %s (%s)...", video_id, quality)
            with requests.get(download_url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(out_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
        except requests.RequestException as e:
            raise RuntimeError(f"Download failed for video {video_id}: {e}") from e

        logger.info("Downloaded stock video: %s (%.1f MB)", out_path, out_path.stat().st_size / 1024 / 1024)
        return str(out_path)

    def _select_quality(self, video_files: list[dict], quality: str) -> dict | None:
        """Select the best video file matching the requested quality."""
        # Sort by quality preference
        hd_files = [vf for vf in video_files if vf.get("quality") == "hd"]
        sd_files = [vf for vf in video_files if vf.get("quality") == "sd"]

        if quality == "hd" and hd_files:
            # Prefer the largest HD file
            return max(hd_files, key=lambda vf: vf.get("width", 0) * vf.get("height", 0))
        elif sd_files:
            return max(sd_files, key=lambda vf: vf.get("width", 0) * vf.get("height", 0))
        elif hd_files:
            return max(hd_files, key=lambda vf: vf.get("width", 0) * vf.get("height", 0))

        # Fallback: return the first file with a link
        for vf in video_files:
            if vf.get("link"):
                return vf
        return None
