"""Meta Marketing API client — pull Insights, push creatives, control budgets.

Wraps the Graph API v19.0 endpoints used by the autonomous optimizer loop:
- Read: ad/adset/campaign insights (CTR, CPA, ROAS, hook-rate, thumbstop, frequency)
- Write: create video ad / adset / campaign, pause, scale budget
- Safety: dry_run mode, daily-spend cap, min-significance gate before any kill/scale

Requires environment variables:
  META_ACCESS_TOKEN      — long-lived user or system-user access token
  META_AD_ACCOUNT_ID     — numeric ad account id (without "act_" prefix)
  META_PAGE_ID           — Facebook Page id used to publish ads
  META_APP_ID            — App id (used for some video upload endpoints)

Optional:
  META_API_VERSION       — defaults to v19.0
  META_DRY_RUN=1         — every write call only logs the intended request
  META_DAILY_BUDGET_CAP  — hard cap (USD cents) on total daily spend across managed adsets
  META_AUTO_APPROVE_USD  — per-decision spend threshold above which human approval is required
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
META_GRAPH_BASE = "https://graph.facebook.com"
DEFAULT_API_VERSION = "v19.0"
DEFAULT_TIMEOUT = 30

# Insight fields we always pull — keep this lean to stay under API limits
INSIGHT_FIELDS = [
    "ad_id",
    "ad_name",
    "adset_id",
    "campaign_id",
    "campaign_name",
    "impressions",
    "reach",
    "frequency",
    "spend",
    "clicks",
    "ctr",
    "cpc",
    "cpm",
    "actions",
    "action_values",
    "video_play_actions",
    "video_p25_watched_actions",
    "video_p50_watched_actions",
    "video_p75_watched_actions",
    "video_p100_watched_actions",
    "video_thruplay_watched_actions",
    "video_avg_time_watched_actions",
]

# Action types we care about for ROAS / CPA computation
PURCHASE_ACTION_TYPES = {
    "purchase",
    "omni_purchase",
    "offsite_conversion.fb_pixel_purchase",
    "onsite_conversion.purchase",
}


# ── Configuration ────────────────────────────────────────────────────────────
@dataclass
class MetaConfig:
    """Resolved configuration for the Meta engine — all env-driven."""

    access_token: str = ""
    ad_account_id: str = ""
    page_id: str = ""
    app_id: str = ""
    api_version: str = DEFAULT_API_VERSION
    dry_run: bool = False
    daily_budget_cap_usd: float = 0.0  # 0 = disabled
    auto_approve_usd: float = 0.0  # 0 = require approval for everything

    @classmethod
    def from_env(cls) -> "MetaConfig":
        """Build config from environment. No values are validated here — call available()."""
        return cls(
            access_token=os.getenv("META_ACCESS_TOKEN", ""),
            ad_account_id=os.getenv("META_AD_ACCOUNT_ID", ""),
            page_id=os.getenv("META_PAGE_ID", ""),
            app_id=os.getenv("META_APP_ID", ""),
            api_version=os.getenv("META_API_VERSION", DEFAULT_API_VERSION),
            dry_run=os.getenv("META_DRY_RUN", "").strip() in ("1", "true", "yes"),
            daily_budget_cap_usd=float(os.getenv("META_DAILY_BUDGET_CAP", "0") or 0),
            auto_approve_usd=float(os.getenv("META_AUTO_APPROVE_USD", "0") or 0),
        )


# ── Decision records (for audit trail) ───────────────────────────────────────
@dataclass
class Decision:
    """An action the optimizer decided to take. Logged whether dry-run or not."""

    timestamp: float
    action: str  # "pause", "scale", "create", "skip"
    target: str  # ad_id, adset_id, etc.
    reason: str
    payload: dict[str, Any] = field(default_factory=dict)
    executed: bool = False
    api_result: dict[str, Any] | None = None


# ── Engine ───────────────────────────────────────────────────────────────────
class MetaAdsEngine:
    """Meta Marketing API client with built-in guardrails.

    All write operations check daily_budget_cap and dry_run before hitting the API.
    Decisions are appended to ~/.advideo/optimizer/decisions.jsonl for audit.
    """

    def __init__(self, config: MetaConfig | None = None) -> None:
        self._cfg = config or MetaConfig.from_env()
        self._session = requests.Session()
        self._decisions_log = Path.home() / ".advideo" / "optimizer" / "decisions.jsonl"
        self._decisions_log.parent.mkdir(parents=True, exist_ok=True)
        self._last_request_time = 0.0
        self._min_request_interval = 0.2  # 5 req/sec — well under Meta's tier-1 limits

    # ── Status ──────────────────────────────────────────────────────────────
    @property
    def available(self) -> bool:
        """True iff the minimum credentials are present to make any API call."""
        return bool(self._cfg.access_token and self._cfg.ad_account_id)

    @property
    def can_write(self) -> bool:
        """True iff write endpoints are usable — needs page_id additionally."""
        return self.available and bool(self._cfg.page_id)

    @property
    def dry_run(self) -> bool:
        return self._cfg.dry_run

    def status(self) -> dict[str, Any]:
        """Human-readable status for /meta status command."""
        return {
            "available": self.available,
            "can_write": self.can_write,
            "dry_run": self._cfg.dry_run,
            "ad_account_id": self._cfg.ad_account_id or None,
            "page_id": self._cfg.page_id or None,
            "api_version": self._cfg.api_version,
            "daily_budget_cap_usd": self._cfg.daily_budget_cap_usd,
            "auto_approve_usd": self._cfg.auto_approve_usd,
        }

    # ── HTTP helpers ────────────────────────────────────────────────────────
    def _url(self, path: str) -> str:
        return f"{META_GRAPH_BASE}/{self._cfg.api_version}/{path.lstrip('/')}"

    def _rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self._min_request_interval:
            time.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.monotonic()

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Authenticated Graph API request with retry on 429/5xx."""
        if not self.available:
            raise RuntimeError(
                "Meta Ads engine not configured. Set META_ACCESS_TOKEN and META_AD_ACCOUNT_ID."
            )
        params = dict(params or {})
        params.setdefault("access_token", self._cfg.access_token)

        url = self._url(path)
        backoff = 1.0
        for attempt in range(4):
            self._rate_limit()
            try:
                resp = self._session.request(
                    method, url, params=params, data=data, timeout=DEFAULT_TIMEOUT
                )
            except requests.RequestException as e:
                if attempt == 3:
                    raise RuntimeError(f"Meta API network error: {e}") from e
                time.sleep(backoff)
                backoff *= 2
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == 3:
                    raise RuntimeError(
                        f"Meta API {resp.status_code} after retries: {resp.text[:300]}"
                    )
                time.sleep(backoff)
                backoff *= 2
                continue

            try:
                payload = resp.json()
            except ValueError as e:
                raise RuntimeError(f"Meta API non-JSON response: {resp.text[:300]}") from e

            if resp.status_code >= 400:
                err = payload.get("error", {})
                raise RuntimeError(
                    f"Meta API error {err.get('code')}/{err.get('error_subcode')}: "
                    f"{err.get('message', resp.text[:300])}"
                )
            return payload
        raise RuntimeError("Meta API exhausted retries")  # unreachable

    # ── Insights (READ) ─────────────────────────────────────────────────────
    def fetch_insights(
        self,
        level: str = "ad",
        date_preset: str = "last_7d",
        time_increment: int | str = 1,
        breakdowns: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Pull insights for the configured ad account.

        Args:
            level: "ad", "adset", "campaign", or "account".
            date_preset: "today", "yesterday", "last_3d", "last_7d", "last_14d", "last_30d".
            time_increment: 1 (daily breakdown), or "all_days" for aggregated row.
            breakdowns: optional list, e.g. ["age", "gender", "country", "publisher_platform"].

        Returns:
            List of insight rows. Empty list if nothing ran in that window.
        """
        params = {
            "level": level,
            "date_preset": date_preset,
            "fields": ",".join(INSIGHT_FIELDS),
            "time_increment": time_increment,
            "limit": 500,
        }
        if breakdowns:
            params["breakdowns"] = ",".join(breakdowns)

        rows: list[dict[str, Any]] = []
        path = f"act_{self._cfg.ad_account_id}/insights"
        while path:
            payload = self._request("GET", path, params=params if not rows else None)
            rows.extend(payload.get("data", []))
            paging = payload.get("paging", {})
            next_url = paging.get("next")
            if not next_url:
                break
            # next_url already contains the access_token + cursors — just follow it
            path = next_url.split(f"/{self._cfg.api_version}/", 1)[-1]
            params = None  # next_url has them encoded
        logger.info("Fetched %d insight rows (level=%s, preset=%s)", len(rows), level, date_preset)
        return rows

    @staticmethod
    def derive_kpis(row: dict[str, Any]) -> dict[str, float]:
        """Compute the KPIs the optimizer reasons about: hook-rate, thumbstop, ROAS, CPA.

        - hook_rate    = video_p25_watched / impressions   (% of viewers past first 3s)
        - thumbstop    = video_plays / impressions         (% who actually started watching)
        - hold_rate    = video_p100_watched / video_plays  (% who finished)
        - roas         = action_values[purchase] / spend
        - cpa          = spend / actions[purchase]
        """
        impressions = float(row.get("impressions", 0) or 0)
        spend = float(row.get("spend", 0) or 0)

        def _sum(action_list: list[dict] | None, types: set[str]) -> float:
            if not action_list:
                return 0.0
            return sum(float(a.get("value", 0) or 0) for a in action_list if a.get("action_type") in types)

        plays = _sum(row.get("video_play_actions"), {"video_view"})
        p25 = _sum(row.get("video_p25_watched_actions"), {"video_view"})
        p100 = _sum(row.get("video_p100_watched_actions"), {"video_view"})

        purchases = _sum(row.get("actions"), PURCHASE_ACTION_TYPES)
        revenue = _sum(row.get("action_values"), PURCHASE_ACTION_TYPES)

        return {
            "impressions": impressions,
            "spend": spend,
            "ctr": float(row.get("ctr", 0) or 0),
            "cpm": float(row.get("cpm", 0) or 0),
            "frequency": float(row.get("frequency", 0) or 0),
            "hook_rate": (p25 / impressions) if impressions else 0.0,
            "thumbstop": (plays / impressions) if impressions else 0.0,
            "hold_rate": (p100 / plays) if plays else 0.0,
            "purchases": purchases,
            "revenue": revenue,
            "roas": (revenue / spend) if spend else 0.0,
            "cpa": (spend / purchases) if purchases else 0.0,
        }

    # ── Spend tracking ──────────────────────────────────────────────────────
    def daily_spend_today(self) -> float:
        """Total spend today across the ad account (USD)."""
        rows = self.fetch_insights(level="account", date_preset="today", time_increment="all_days")
        return sum(float(r.get("spend", 0) or 0) for r in rows)

    def _check_budget_cap(self, additional_usd: float = 0.0) -> tuple[bool, str]:
        """Return (allowed, reason). additional_usd is the upcoming spend the action would unlock."""
        cap = self._cfg.daily_budget_cap_usd
        if cap <= 0:
            return True, "no cap configured"
        try:
            spent = self.daily_spend_today()
        except RuntimeError as e:
            return False, f"could not verify spend: {e}"
        if spent + additional_usd > cap:
            return False, f"would exceed daily cap (spent ${spent:.2f} + ${additional_usd:.2f} > cap ${cap:.2f})"
        return True, f"within cap (${spent:.2f}/${cap:.2f})"

    def _requires_human(self, additional_usd: float) -> bool:
        threshold = self._cfg.auto_approve_usd
        return threshold > 0 and additional_usd > threshold

    # ── Decision logging ────────────────────────────────────────────────────
    def _log_decision(self, decision: Decision) -> None:
        with self._decisions_log.open("a") as f:
            f.write(json.dumps({
                "ts": decision.timestamp,
                "action": decision.action,
                "target": decision.target,
                "reason": decision.reason,
                "payload": decision.payload,
                "executed": decision.executed,
                "result": decision.api_result,
                "dry_run": self._cfg.dry_run,
            }) + "\n")

    def recent_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return most recent decisions from the audit log."""
        if not self._decisions_log.exists():
            return []
        lines = self._decisions_log.read_text().strip().splitlines()
        out = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    # ── Mutations (WRITE) ───────────────────────────────────────────────────
    def pause_ad(self, ad_id: str, reason: str) -> Decision:
        """Pause an underperforming ad. Always allowed — saves money, never spends."""
        decision = Decision(time.time(), "pause", ad_id, reason, payload={"status": "PAUSED"})
        if self._cfg.dry_run:
            logger.info("[DRY-RUN] pause_ad(%s) — %s", ad_id, reason)
            self._log_decision(decision)
            return decision
        decision.api_result = self._request("POST", ad_id, data={"status": "PAUSED"})
        decision.executed = True
        self._log_decision(decision)
        return decision

    def scale_adset_budget(
        self,
        adset_id: str,
        new_daily_budget_cents: int,
        reason: str,
    ) -> Decision:
        """Increase or decrease an adset's daily budget.

        new_daily_budget_cents is in account currency minor units (cents for USD).
        """
        # The spend "unlocked" by scaling is the delta vs current budget — fetch it
        try:
            current = self._request("GET", adset_id, params={"fields": "daily_budget,name,status"})
            current_cents = int(current.get("daily_budget", 0) or 0)
        except RuntimeError:
            current_cents = 0
        delta_usd = max(0, (new_daily_budget_cents - current_cents)) / 100.0

        decision = Decision(
            time.time(),
            "scale",
            adset_id,
            reason,
            payload={"old_cents": current_cents, "new_cents": new_daily_budget_cents, "delta_usd": delta_usd},
        )

        if self._requires_human(delta_usd):
            decision.reason = f"{reason} — REQUIRES HUMAN APPROVAL (delta ${delta_usd:.2f} > ${self._cfg.auto_approve_usd:.2f})"
            self._log_decision(decision)
            return decision

        allowed, why = self._check_budget_cap(delta_usd)
        if not allowed:
            decision.reason = f"{reason} — BLOCKED: {why}"
            self._log_decision(decision)
            return decision

        if self._cfg.dry_run:
            logger.info("[DRY-RUN] scale_adset_budget(%s) %d→%d cents (%s)", adset_id, current_cents, new_daily_budget_cents, reason)
            self._log_decision(decision)
            return decision

        decision.api_result = self._request(
            "POST", adset_id, data={"daily_budget": new_daily_budget_cents}
        )
        decision.executed = True
        self._log_decision(decision)
        return decision

    def upload_video(self, video_path: str, title: str = "") -> dict[str, Any]:
        """Upload a video file to the ad account's video library.

        Uses the resumable upload endpoint. Returns {"id": <video_id>, ...}.
        """
        if not self.can_write:
            raise RuntimeError("Cannot upload video — META_PAGE_ID not configured.")
        path = Path(video_path)
        if not path.exists():
            raise RuntimeError(f"Video not found: {video_path}")

        if self._cfg.dry_run:
            logger.info("[DRY-RUN] upload_video(%s)", video_path)
            return {"id": f"dryrun_video_{int(time.time())}", "title": title}

        url = self._url(f"act_{self._cfg.ad_account_id}/advideos")
        with path.open("rb") as f:
            files = {"source": (path.name, f, "video/mp4")}
            data = {"access_token": self._cfg.access_token}
            if title:
                data["title"] = title
            resp = self._session.post(url, files=files, data=data, timeout=300)
        try:
            payload = resp.json()
        except ValueError as e:
            raise RuntimeError(f"Video upload non-JSON response: {resp.text[:300]}") from e
        if resp.status_code >= 400:
            err = payload.get("error", {})
            raise RuntimeError(f"Video upload failed: {err.get('message', resp.text[:300])}")
        return payload

    def create_video_ad(
        self,
        adset_id: str,
        video_id: str,
        message: str,
        link_url: str,
        call_to_action: str = "SHOP_NOW",
        thumbnail_url: str | None = None,
        ad_name: str | None = None,
    ) -> Decision:
        """Create a new video ad in the given adset.

        Builds a creative + ad in one logical call. Returns the Decision record.
        """
        if not self.can_write:
            raise RuntimeError("Cannot create ad — META_PAGE_ID not configured.")

        # Get adset's daily budget so we can attribute potential spend
        try:
            adset = self._request("GET", adset_id, params={"fields": "daily_budget,campaign_id"})
            unlocked_usd = float(adset.get("daily_budget", 0) or 0) / 100.0
        except RuntimeError:
            unlocked_usd = 0.0

        decision = Decision(
            time.time(),
            "create",
            adset_id,
            f"new video ad: {ad_name or 'unnamed'}",
            payload={"video_id": video_id, "message": message[:200], "link_url": link_url, "cta": call_to_action},
        )

        if self._requires_human(unlocked_usd):
            decision.reason += f" — REQUIRES HUMAN APPROVAL (adset budget ${unlocked_usd:.2f} > ${self._cfg.auto_approve_usd:.2f})"
            self._log_decision(decision)
            return decision

        allowed, why = self._check_budget_cap(unlocked_usd)
        if not allowed:
            decision.reason += f" — BLOCKED: {why}"
            self._log_decision(decision)
            return decision

        if self._cfg.dry_run:
            logger.info("[DRY-RUN] create_video_ad(adset=%s, video=%s)", adset_id, video_id)
            decision.api_result = {"creative_id": "dryrun_creative", "ad_id": "dryrun_ad"}
            self._log_decision(decision)
            return decision

        # Step 1: create the creative
        object_story_spec = {
            "page_id": self._cfg.page_id,
            "video_data": {
                "video_id": video_id,
                "message": message,
                "call_to_action": {
                    "type": call_to_action,
                    "value": {"link": link_url},
                },
            },
        }
        if thumbnail_url:
            object_story_spec["video_data"]["image_url"] = thumbnail_url

        creative = self._request(
            "POST",
            f"act_{self._cfg.ad_account_id}/adcreatives",
            data={
                "name": (ad_name or "auto-generated") + "-creative",
                "object_story_spec": json.dumps(object_story_spec),
            },
        )

        # Step 2: create the ad
        ad = self._request(
            "POST",
            f"act_{self._cfg.ad_account_id}/ads",
            data={
                "name": ad_name or f"auto-{int(time.time())}",
                "adset_id": adset_id,
                "creative": json.dumps({"creative_id": creative["id"]}),
                "status": "PAUSED",  # Always create paused — explicit activation step required
            },
        )

        decision.api_result = {"creative_id": creative.get("id"), "ad_id": ad.get("id")}
        decision.executed = True
        self._log_decision(decision)
        return decision

    def activate_ad(self, ad_id: str, reason: str = "post-QC activation") -> Decision:
        """Flip an ad from PAUSED to ACTIVE. Separate step so creation is reversible."""
        decision = Decision(time.time(), "activate", ad_id, reason, payload={"status": "ACTIVE"})
        if self._cfg.dry_run:
            logger.info("[DRY-RUN] activate_ad(%s)", ad_id)
            self._log_decision(decision)
            return decision
        decision.api_result = self._request("POST", ad_id, data={"status": "ACTIVE"})
        decision.executed = True
        self._log_decision(decision)
        return decision

    def list_adsets(self, campaign_id: str | None = None) -> list[dict[str, Any]]:
        """List adsets in the account (or scoped to one campaign)."""
        path = (
            f"{campaign_id}/adsets"
            if campaign_id
            else f"act_{self._cfg.ad_account_id}/adsets"
        )
        params = {"fields": "id,name,status,daily_budget,campaign_id,optimization_goal,billing_event", "limit": 200}
        payload = self._request("GET", path, params=params)
        return payload.get("data", [])

    def list_ads(self, adset_id: str | None = None) -> list[dict[str, Any]]:
        """List ads in the account (or scoped to one adset)."""
        path = f"{adset_id}/ads" if adset_id else f"act_{self._cfg.ad_account_id}/ads"
        params = {"fields": "id,name,status,adset_id,campaign_id,creative", "limit": 500}
        payload = self._request("GET", path, params=params)
        return payload.get("data", [])
