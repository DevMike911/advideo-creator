"""Insights aggregation engine — turn raw Meta insight rows into actionable decisions.

Inputs:
- Insight rows from MetaAdsEngine.fetch_insights (per-ad, optionally with daily breakdown)
- Optional competitor cluster output from CompetitorEngine.cluster_themes
- Optional historical creative metadata stored alongside each ad in
  ~/.advideo/optimizer/creatives.jsonl (ad_id → script + scenes + voice + music)

Outputs:
- Diagnosis: per-ad classification {winner, loser, watching, fatigued, untested}
- Recommendations: list of {action, target, reason, confidence}
- Next-creative brief: structured brief for the script generator that incorporates
  what's working internally + what competitors are doing
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CREATIVES_LOG = Path.home() / ".advideo" / "optimizer" / "creatives.jsonl"

# ── Decision thresholds — tunable per account ────────────────────────────────
@dataclass
class Thresholds:
    """All numeric gates for the optimizer in one place."""

    min_spend_for_decision: float = 30.0     # USD — below this, anything is noise
    min_impressions_for_decision: int = 2000  # impressions — below this, treat as untested
    winner_roas_multiplier: float = 1.5       # Ad ROAS must be ≥ 1.5× account median to scale
    loser_roas_multiplier: float = 0.5        # Ad ROAS must be ≤ 0.5× account median to kill
    fatigue_frequency: float = 3.5            # Frequency above this triggers fatigue flag
    fatigue_ctr_drop_pct: float = 30.0        # CTR drop vs ad's first 3 days triggers fatigue
    scale_step_pct: float = 25.0              # Scale winners by +25% per round (gentle)
    max_scale_factor: float = 4.0             # Never let an adset go above 4× original budget
    min_winners_for_remix: int = 1            # Need at least this many winners to generate variants


# ── Outputs ──────────────────────────────────────────────────────────────────
@dataclass
class AdDiagnosis:
    ad_id: str
    ad_name: str
    adset_id: str
    classification: str  # winner | loser | watching | fatigued | untested
    kpis: dict[str, float]
    reasons: list[str] = field(default_factory=list)
    confidence: float = 0.0  # 0..1, based on spend / impression volume


@dataclass
class Recommendation:
    action: str          # "pause", "scale", "create_variant", "duplicate_to_new_audience", "hold"
    target: str          # ad_id or adset_id
    reason: str
    confidence: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class CreativeBrief:
    """The brief handed back to the script generator for the next ad."""

    objective: str
    target_metric: str
    inspired_by_winners: list[str]   # ad_ids of internal winners we're remixing
    inspired_by_competitors: list[str]  # competitor library_ids we're learning from
    hook_directive: str               # what kind of hook to use
    format_directive: str             # what format/structure to use
    tone_directive: str
    cta_directive: str
    must_avoid: list[str]             # forbidden phrases / formats from losers
    notes: str


# ── Engine ───────────────────────────────────────────────────────────────────
class InsightsEngine:
    """Stateless analyzer: feed it insight rows, get diagnoses + recommendations."""

    def __init__(self, thresholds: Thresholds | None = None) -> None:
        self.thresholds = thresholds or Thresholds()
        CREATIVES_LOG.parent.mkdir(parents=True, exist_ok=True)

    # ── Diagnosis ───────────────────────────────────────────────────────────
    def diagnose(
        self,
        insight_rows: list[dict[str, Any]],
        kpi_fn,  # callable: row -> dict of KPIs (typically MetaAdsEngine.derive_kpis)
    ) -> list[AdDiagnosis]:
        """Classify each ad in the input rows.

        kpi_fn is injected so this module stays decoupled from MetaAdsEngine —
        easier to test and to swap in a different metric source later.
        """
        if not insight_rows:
            return []

        # Aggregate per-ad (rows may have daily breakdown)
        per_ad: dict[str, dict[str, Any]] = {}
        for row in insight_rows:
            ad_id = row.get("ad_id")
            if not ad_id:
                continue
            entry = per_ad.setdefault(ad_id, {
                "ad_id": ad_id,
                "ad_name": row.get("ad_name", ""),
                "adset_id": row.get("adset_id", ""),
                "rows": [],
            })
            entry["rows"].append(row)

        # Account-wide median ROAS for relative comparisons
        all_kpis = []
        for entry in per_ad.values():
            agg = self._aggregate_rows(entry["rows"], kpi_fn)
            entry["kpis"] = agg
            all_kpis.append(agg)
        median_roas = self._safe_median([k["roas"] for k in all_kpis if k["spend"] > 0]) or 1.0
        median_cpa = self._safe_median([k["cpa"] for k in all_kpis if k["purchases"] > 0]) or 0.0

        diagnoses: list[AdDiagnosis] = []
        for ad_id, entry in per_ad.items():
            kpis = entry["kpis"]
            classification, reasons, confidence = self._classify(kpis, median_roas, median_cpa, entry["rows"], kpi_fn)
            diagnoses.append(AdDiagnosis(
                ad_id=ad_id,
                ad_name=entry["ad_name"],
                adset_id=entry["adset_id"],
                classification=classification,
                kpis=kpis,
                reasons=reasons,
                confidence=confidence,
            ))
        return diagnoses

    def _aggregate_rows(self, rows: list[dict[str, Any]], kpi_fn) -> dict[str, float]:
        """Sum-then-derive — re-derive KPIs from summed raw counters (correct), not avg of ratios."""
        if len(rows) == 1:
            return kpi_fn(rows[0])
        # Build a synthetic merged row by summing every numeric counter we can
        merged: dict[str, Any] = {}
        for r in rows:
            for k, v in r.items():
                if isinstance(v, (int, float, str)) and k not in ("ad_id", "ad_name", "adset_id", "campaign_id", "campaign_name", "date_start", "date_stop"):
                    try:
                        merged[k] = float(merged.get(k, 0)) + float(v or 0)
                    except (TypeError, ValueError):
                        continue
                elif isinstance(v, list) and v and isinstance(v[0], dict):
                    # action lists — sum by action_type
                    existing = {a.get("action_type"): a for a in merged.get(k, [])}
                    for action in v:
                        at = action.get("action_type")
                        if at in existing:
                            existing[at]["value"] = float(existing[at].get("value", 0) or 0) + float(action.get("value", 0) or 0)
                        else:
                            existing[at] = {"action_type": at, "value": float(action.get("value", 0) or 0)}
                    merged[k] = list(existing.values())
        return kpi_fn(merged)

    def _classify(
        self,
        kpis: dict[str, float],
        median_roas: float,
        median_cpa: float,
        rows: list[dict[str, Any]],
        kpi_fn,
    ) -> tuple[str, list[str], float]:
        t = self.thresholds
        spend = kpis["spend"]
        impressions = kpis["impressions"]
        reasons: list[str] = []

        # Untested — not enough data
        if spend < t.min_spend_for_decision or impressions < t.min_impressions_for_decision:
            return "untested", [
                f"insufficient data (spend ${spend:.2f} < ${t.min_spend_for_decision:.2f} "
                f"or impressions {int(impressions)} < {t.min_impressions_for_decision})"
            ], 0.0

        # Confidence scales with sample size, capped at 1.0
        confidence = min(1.0, math.log10(max(impressions, 10)) / 5.0)

        # Fatigue — high frequency OR significant CTR decay
        if kpis["frequency"] >= t.fatigue_frequency:
            reasons.append(f"frequency {kpis['frequency']:.2f} ≥ {t.fatigue_frequency:.2f}")
        ctr_decay = self._ctr_decay(rows, kpi_fn)
        if ctr_decay is not None and ctr_decay >= t.fatigue_ctr_drop_pct:
            reasons.append(f"CTR dropped {ctr_decay:.0f}% from launch baseline")
        if reasons:
            return "fatigued", reasons, confidence

        # Loser — ROAS far below median, or no purchases despite real spend
        if median_roas > 0 and kpis["roas"] < median_roas * t.loser_roas_multiplier:
            reasons.append(f"ROAS {kpis['roas']:.2f} < {t.loser_roas_multiplier:.2f}× median ({median_roas:.2f})")
            return "loser", reasons, confidence
        if kpis["purchases"] == 0 and spend >= t.min_spend_for_decision * 1.5:
            reasons.append(f"no purchases after ${spend:.2f} spent")
            return "loser", reasons, confidence

        # Winner — ROAS far above median
        if median_roas > 0 and kpis["roas"] >= median_roas * t.winner_roas_multiplier:
            reasons.append(f"ROAS {kpis['roas']:.2f} ≥ {t.winner_roas_multiplier:.2f}× median ({median_roas:.2f})")
            if median_cpa > 0 and kpis["cpa"] > 0 and kpis["cpa"] < median_cpa:
                reasons.append(f"CPA ${kpis['cpa']:.2f} below median ${median_cpa:.2f}")
            return "winner", reasons, confidence

        return "watching", [f"ROAS {kpis['roas']:.2f} near median ({median_roas:.2f})"], confidence

    @staticmethod
    def _ctr_decay(rows: list[dict[str, Any]], kpi_fn) -> float | None:
        """Estimate CTR drop from first 3 days vs last 3 days. Returns % drop, or None if not enough data."""
        if len(rows) < 6:
            return None
        sorted_rows = sorted(rows, key=lambda r: r.get("date_start", ""))
        baseline_ctrs = [kpi_fn(r)["ctr"] for r in sorted_rows[:3] if float(r.get("impressions", 0) or 0) > 0]
        recent_ctrs = [kpi_fn(r)["ctr"] for r in sorted_rows[-3:] if float(r.get("impressions", 0) or 0) > 0]
        if not baseline_ctrs or not recent_ctrs:
            return None
        baseline = statistics.mean(baseline_ctrs)
        recent = statistics.mean(recent_ctrs)
        if baseline <= 0:
            return None
        drop = (baseline - recent) / baseline * 100
        return max(0.0, drop)

    @staticmethod
    def _safe_median(values: list[float]) -> float:
        cleaned = [v for v in values if v is not None and not math.isnan(v) and v >= 0]
        if not cleaned:
            return 0.0
        return statistics.median(cleaned)

    # ── Recommendations ─────────────────────────────────────────────────────
    def recommend(self, diagnoses: list[AdDiagnosis]) -> list[Recommendation]:
        """Map diagnoses → concrete next actions for the optimizer to execute."""
        recs: list[Recommendation] = []
        t = self.thresholds

        winners = [d for d in diagnoses if d.classification == "winner"]
        losers = [d for d in diagnoses if d.classification == "loser"]
        fatigued = [d for d in diagnoses if d.classification == "fatigued"]

        # Pause losers
        for d in losers:
            recs.append(Recommendation(
                action="pause",
                target=d.ad_id,
                reason=" / ".join(d.reasons) or "underperforming",
                confidence=d.confidence,
            ))

        # Pause fatigued (and queue a remix from winners)
        for d in fatigued:
            recs.append(Recommendation(
                action="pause",
                target=d.ad_id,
                reason="fatigue: " + " / ".join(d.reasons),
                confidence=d.confidence,
            ))

        # Scale winners (gentle step, capped)
        for d in winners:
            scale_factor = 1.0 + (t.scale_step_pct / 100.0)
            recs.append(Recommendation(
                action="scale",
                target=d.adset_id,
                reason=" / ".join(d.reasons) or "outperformer",
                confidence=d.confidence,
                payload={"multiplier": scale_factor, "max_factor": t.max_scale_factor},
            ))

        # If we have at least N winners, queue creative remixing
        if len(winners) >= t.min_winners_for_remix:
            recs.append(Recommendation(
                action="create_variant",
                target="(new)",
                reason=f"remix {len(winners)} winning ad(s) for fresh creative",
                confidence=min(1.0, sum(d.confidence for d in winners) / len(winners)),
                payload={"winner_ad_ids": [d.ad_id for d in winners]},
            ))

        return recs

    # ── Brief generation ────────────────────────────────────────────────────
    def build_brief(
        self,
        winners: list[AdDiagnosis],
        losers: list[AdDiagnosis],
        competitor_themes: dict[str, Any] | None = None,
        objective: str = "maximize ROAS",
    ) -> CreativeBrief:
        """Synthesize a creative brief for the next round of ads.

        Pulls the script + creative metadata for each winner from the local
        creatives log (if present), extracts what they have in common, and
        cross-references competitor themes for fresh angles.
        """
        winner_meta = [self._lookup_creative(d.ad_id) for d in winners]
        winner_meta = [m for m in winner_meta if m]
        loser_meta = [self._lookup_creative(d.ad_id) for d in losers]
        loser_meta = [m for m in loser_meta if m]

        # Hook directive: most common winner hook type, blended with strongest competitor hook
        winner_hooks = [m.get("hook_type", "") for m in winner_meta if m.get("hook_type")]
        winner_formats = [m.get("format", "") for m in winner_meta if m.get("format")]
        winner_tones = [m.get("tone", "") for m in winner_meta if m.get("tone")]
        winner_ctas = [m.get("cta", "") for m in winner_meta if m.get("cta")]

        comp_top_hook = ""
        comp_top_format = ""
        if competitor_themes and competitor_themes.get("hooks"):
            comp_top_hook = competitor_themes["hooks"][0][0]
        if competitor_themes and competitor_themes.get("formats"):
            comp_top_format = competitor_themes["formats"][0][0]

        hook_directive = self._most_common(winner_hooks) or comp_top_hook or "question-driven hook"
        format_directive = self._most_common(winner_formats) or comp_top_format or "fast-paced product demo"
        tone_directive = self._most_common(winner_tones) or "confident and conversational"
        cta_directive = self._most_common(winner_ctas) or "clear CTA — Shop Now"

        must_avoid: list[str] = []
        # Phrases / formats that appear in losers but not winners
        loser_hooks = {m.get("hook_type") for m in loser_meta if m.get("hook_type")}
        winner_hook_set = set(winner_hooks)
        for h in loser_hooks - winner_hook_set:
            must_avoid.append(f"hook style: {h}")
        loser_formats = {m.get("format") for m in loser_meta if m.get("format")}
        for f in loser_formats - set(winner_formats):
            must_avoid.append(f"format: {f}")

        notes_parts = []
        if winners:
            notes_parts.append(f"{len(winners)} winning ad(s) detected")
        if competitor_themes and competitor_themes.get("n"):
            notes_parts.append(f"{competitor_themes['n']} competitor ad(s) analyzed")
        notes = ". ".join(notes_parts) or "limited data — exploratory creative"

        return CreativeBrief(
            objective=objective,
            target_metric="ROAS",
            inspired_by_winners=[d.ad_id for d in winners],
            inspired_by_competitors=([] if not competitor_themes else competitor_themes.get("sample_hook_texts", [])[:3]),
            hook_directive=hook_directive,
            format_directive=format_directive,
            tone_directive=tone_directive,
            cta_directive=cta_directive,
            must_avoid=must_avoid,
            notes=notes,
        )

    # ── Creative metadata logging ───────────────────────────────────────────
    def log_creative(self, ad_id: str, metadata: dict[str, Any]) -> None:
        """Persist creative metadata when a new ad is created.

        Keeps script + scene structure + voice + music + tone + cta + hook for later
        diagnosis. Append-only file → `ad_id` may appear multiple times if we update;
        latest wins.
        """
        record = {"ad_id": ad_id, **metadata}
        with CREATIVES_LOG.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def _lookup_creative(self, ad_id: str) -> dict[str, Any] | None:
        if not CREATIVES_LOG.exists():
            return None
        latest = None
        for line in CREATIVES_LOG.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ad_id") == ad_id:
                latest = rec
        return latest

    @staticmethod
    def _most_common(values: list[str]) -> str:
        if not values:
            return ""
        from collections import Counter
        return Counter(values).most_common(1)[0][0]
