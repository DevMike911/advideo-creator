"""Competitor intelligence engine — Meta Ad Library + Claude Vision creative analysis.

The Meta Ad Library is the public, free archive of every active ad on Meta. It exposes
a filtered Graph endpoint (`/ads_archive`) when called with a Meta access token, plus a
public web UI for spot-checks. We use it to:

1. Pull competitor ads in a vertical / for a list of competitor pages
2. Download the creative thumbnail (and video URL when available)
3. Ask Claude (via the Anthropic SDK with Vision) to extract structured features:
   hook type, scene structure, CTA wording, color palette, voice tone hint, format.
4. Cluster the results into "what's working" themes that the script generator can
   use as INSPIRATION (not copies — explicit anti-plagiarism guard in the prompt).

Requires:
  META_ACCESS_TOKEN          — same token as meta_ads_engine
  ANTHROPIC_API_KEY          — already required by the project

Optional:
  COMPETITOR_VISION_MODEL    — defaults to claude-sonnet-4-6
  COMPETITOR_CACHE_TTL       — seconds, default 6h
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

META_GRAPH_BASE = "https://graph.facebook.com"
DEFAULT_API_VERSION = "v19.0"
DEFAULT_VISION_MODEL = "claude-sonnet-4-6"
DEFAULT_CACHE_TTL = 6 * 60 * 60  # 6 hours

CACHE_DIR = Path.home() / ".advideo" / "competitor_cache"


# ── Data classes ─────────────────────────────────────────────────────────────
@dataclass
class CompetitorAd:
    """One ad pulled from the Meta Ad Library."""

    library_id: str
    page_id: str
    page_name: str
    started: str  # ISO date
    creative_text: str
    cta_text: str
    media_type: str  # "video" | "image" | "carousel"
    thumbnail_url: str | None
    video_url: str | None
    impressions_lower: int  # Meta exposes ranges only
    impressions_upper: int
    countries: list[str]


@dataclass
class CreativeAnalysis:
    """Structured features extracted by Claude Vision from a competitor ad."""

    library_id: str
    hook_type: str        # "question" | "shock" | "stat" | "demo" | "ugc" | ...
    hook_text: str
    cta_wording: str
    scene_count_est: int
    format: str           # "talking_head" | "product_demo" | "lifestyle" | "split_screen"
    palette_keywords: list[str]
    voice_tone_hint: str
    summary: str          # 1-2 sentence what-it-does
    raw: dict[str, Any]   # Original Claude response for debugging


# ── Engine ───────────────────────────────────────────────────────────────────
class CompetitorEngine:
    """Search the Meta Ad Library and analyze creatives with Claude Vision."""

    def __init__(self) -> None:
        self._access_token = os.getenv("META_ACCESS_TOKEN", "")
        self._anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        self._api_version = os.getenv("META_API_VERSION", DEFAULT_API_VERSION)
        self._vision_model = os.getenv("COMPETITOR_VISION_MODEL", DEFAULT_VISION_MODEL)
        self._cache_ttl = int(os.getenv("COMPETITOR_CACHE_TTL", str(DEFAULT_CACHE_TTL)))
        self._session = requests.Session()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    @property
    def available(self) -> bool:
        return bool(self._access_token)

    @property
    def vision_available(self) -> bool:
        return bool(self._anthropic_key)

    # ── Ad Library search ───────────────────────────────────────────────────
    def search_ads(
        self,
        search_terms: str = "",
        page_ids: list[str] | None = None,
        ad_reached_countries: list[str] | None = None,
        ad_active_status: str = "ACTIVE",
        media_type: str = "ALL",  # ALL | IMAGE | VIDEO | MEME
        limit: int = 25,
    ) -> list[CompetitorAd]:
        """Query the Meta Ad Library.

        Provide `page_ids` for tracking specific competitors, or `search_terms` for
        keyword discovery in your vertical. `ad_reached_countries` is required by Meta
        — defaults to ["US"] if not given.
        """
        if not self._access_token:
            raise RuntimeError(
                "META_ACCESS_TOKEN required for Ad Library access. "
                "See https://www.facebook.com/ads/library/api/"
            )
        if not search_terms and not page_ids:
            raise ValueError("Must provide either search_terms or page_ids")

        cache_key = self._cache_key("search", search_terms, page_ids, ad_reached_countries, media_type, limit)
        cached = self._read_cache(cache_key)
        if cached is not None:
            logger.info("CompetitorEngine: cache hit for %s", cache_key[:12])
            return [CompetitorAd(**ad) for ad in cached]

        params: dict[str, Any] = {
            "access_token": self._access_token,
            "ad_reached_countries": json.dumps(ad_reached_countries or ["US"]),
            "ad_active_status": ad_active_status,
            "ad_type": "ALL",
            "media_type": media_type,
            "limit": min(limit, 100),
            "fields": ",".join([
                "id",
                "page_id",
                "page_name",
                "ad_creation_time",
                "ad_creative_bodies",
                "ad_creative_link_captions",
                "ad_creative_link_titles",
                "ad_snapshot_url",
                "impressions",
                "publisher_platforms",
                "languages",
            ]),
        }
        if search_terms:
            params["search_terms"] = search_terms
        if page_ids:
            params["search_page_ids"] = json.dumps(page_ids)

        url = f"{META_GRAPH_BASE}/{self._api_version}/ads_archive"
        try:
            resp = self._session.get(url, params=params, timeout=30)
        except requests.RequestException as e:
            raise RuntimeError(f"Ad Library network error: {e}") from e

        try:
            payload = resp.json()
        except ValueError as e:
            raise RuntimeError(f"Ad Library non-JSON response: {resp.text[:300]}") from e

        if resp.status_code >= 400:
            err = payload.get("error", {})
            raise RuntimeError(
                f"Ad Library error {err.get('code')}: {err.get('message', resp.text[:300])}"
            )

        ads = [self._parse_archive_row(row) for row in payload.get("data", [])]
        self._write_cache(cache_key, [ad.__dict__ for ad in ads])
        logger.info("Fetched %d competitor ads (search='%s', pages=%s)", len(ads), search_terms, page_ids)
        return ads

    @staticmethod
    def _parse_archive_row(row: dict[str, Any]) -> CompetitorAd:
        bodies = row.get("ad_creative_bodies") or []
        captions = row.get("ad_creative_link_captions") or []
        impressions = row.get("impressions") or {}
        snapshot_url = row.get("ad_snapshot_url", "")

        # The Ad Library API doesn't directly expose video file URLs — only the
        # snapshot page URL, which contains the playable thumbnail. We capture
        # the snapshot URL so the vision step can fetch the rendered preview.
        return CompetitorAd(
            library_id=row.get("id", ""),
            page_id=row.get("page_id", ""),
            page_name=row.get("page_name", ""),
            started=row.get("ad_creation_time", ""),
            creative_text=" \n".join(bodies)[:1000],
            cta_text=" \n".join(captions)[:200],
            media_type="video" if "VIDEO" in (row.get("publisher_platforms") or []) else "unknown",
            thumbnail_url=snapshot_url or None,
            video_url=None,  # Not exposed by API; would require headless browser to extract
            impressions_lower=int(impressions.get("lower_bound", 0) or 0),
            impressions_upper=int(impressions.get("upper_bound", 0) or 0),
            countries=row.get("languages", []),
        )

    # ── Vision analysis ─────────────────────────────────────────────────────
    def analyze_creative(self, ad: CompetitorAd) -> CreativeAnalysis | None:
        """Send the ad's creative text + thumbnail to Claude for structured extraction.

        Returns None if Claude is unavailable or analysis fails. We never raise here —
        a single bad creative shouldn't abort a 25-ad batch.
        """
        if not self._anthropic_key:
            logger.warning("ANTHROPIC_API_KEY missing — skipping vision analysis")
            return None

        cache_key = self._cache_key("analyze", ad.library_id)
        cached = self._read_cache(cache_key)
        if cached is not None:
            return CreativeAnalysis(**cached)

        try:
            from anthropic import Anthropic
        except ImportError:
            logger.error("anthropic SDK not installed")
            return None

        client = Anthropic(api_key=self._anthropic_key)

        # Text-only analysis — the snapshot URL points to a Meta-hosted page,
        # not a directly fetchable image, so we extract features from the body
        # text + CTA. The framework supports adding Vision later when video frames
        # are downloaded out-of-band.
        prompt = f"""You are analyzing a competitor's ad for marketing inspiration (NOT to copy).

AD METADATA:
  page: {ad.page_name}
  started: {ad.started}
  media: {ad.media_type}
  impressions range: {ad.impressions_lower:,}–{ad.impressions_upper:,}

CREATIVE BODY:
\"\"\"
{ad.creative_text or "(no body text)"}
\"\"\"

LINK CAPTION / CTA:
\"\"\"
{ad.cta_text or "(none)"}
\"\"\"

Extract structured features. Respond with ONLY a JSON object, no prose, with this schema:
{{
  "hook_type": "question|shock|stat|demo|ugc|story|problem|other",
  "hook_text": "the first 1-2 sentences that grab attention",
  "cta_wording": "exact CTA phrase used",
  "scene_count_est": <integer 1-8>,
  "format": "talking_head|product_demo|lifestyle|split_screen|text_overlay|other",
  "palette_keywords": ["list", "of", "color/mood", "words"],
  "voice_tone_hint": "one phrase, e.g. 'urgent and authoritative'",
  "summary": "one sentence describing what the ad is selling and how"
}}"""

        try:
            response = client.messages.create(
                model=self._vision_model,
                max_tokens=600,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text if response.content else "{}"
            # Strip code fences if present
            text = text.strip().lstrip("`json").lstrip("`").rstrip("`").strip()
            data = json.loads(text)
        except (json.JSONDecodeError, IndexError, AttributeError) as e:
            logger.warning("Vision analysis JSON parse failed for %s: %s", ad.library_id, e)
            return None
        except Exception as e:
            logger.warning("Vision analysis API call failed for %s: %s", ad.library_id, e)
            return None

        analysis = CreativeAnalysis(
            library_id=ad.library_id,
            hook_type=data.get("hook_type", "other"),
            hook_text=data.get("hook_text", "")[:500],
            cta_wording=data.get("cta_wording", "")[:100],
            scene_count_est=int(data.get("scene_count_est", 0) or 0),
            format=data.get("format", "other"),
            palette_keywords=data.get("palette_keywords", []) or [],
            voice_tone_hint=data.get("voice_tone_hint", "")[:200],
            summary=data.get("summary", "")[:300],
            raw=data,
        )
        self._write_cache(cache_key, analysis.__dict__)
        return analysis

    def cluster_themes(self, analyses: list[CreativeAnalysis]) -> dict[str, Any]:
        """Group analyses by hook_type and format → return frequency-weighted themes.

        This is intentionally simple (counts + top-N) rather than embedding-based
        clustering. The brief generator only needs "the dominant hook is X, format
        is Y, common palette words are Z" — a few hundred ads cluster cleanly that way.
        """
        if not analyses:
            return {"hooks": [], "formats": [], "palette_words": [], "ctas": [], "n": 0}

        from collections import Counter

        hook_counter = Counter(a.hook_type for a in analyses if a.hook_type)
        format_counter = Counter(a.format for a in analyses if a.format)
        palette_counter: Counter = Counter()
        for a in analyses:
            palette_counter.update(a.palette_keywords)
        cta_counter = Counter(a.cta_wording.lower() for a in analyses if a.cta_wording)

        return {
            "n": len(analyses),
            "hooks": hook_counter.most_common(5),
            "formats": format_counter.most_common(5),
            "palette_words": palette_counter.most_common(10),
            "ctas": cta_counter.most_common(5),
            "sample_hook_texts": [a.hook_text for a in analyses[:5] if a.hook_text],
        }

    # ── Caching ─────────────────────────────────────────────────────────────
    def _cache_key(self, *parts: Any) -> str:
        h = hashlib.sha256("|".join(json.dumps(p, sort_keys=True, default=str) for p in parts).encode())
        return h.hexdigest()[:24]

    def _cache_path(self, key: str) -> Path:
        return CACHE_DIR / f"{key}.json"

    def _read_cache(self, key: str) -> Any | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        if time.time() - path.stat().st_mtime > self._cache_ttl:
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    def _write_cache(self, key: str, value: Any) -> None:
        try:
            self._cache_path(key).write_text(json.dumps(value, default=str))
        except OSError as e:
            logger.warning("Cache write failed: %s", e)
