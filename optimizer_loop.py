"""Autonomous optimizer loop — closes the loop between Meta insights and the ad pipeline.

One full cycle:
  1. Pull recent insights via MetaAdsEngine
  2. Diagnose each ad via InsightsEngine
  3. Pull competitor themes via CompetitorEngine (cached, so cheap)
  4. Build a creative brief from winners + competitor themes
  5. Execute recommendations:
       - pause losers / fatigued ads (reversible)
       - scale winners (capped & budget-checked)
       - persist the brief to disk so the script generator can pick it up

This module deliberately does NOT call Claude / the script generator directly. The
brief is written to ~/.advideo/optimizer/next_brief.json and surfaced via MCP tools.
A human (or an autonomous Claude session triggered by the brief file) does the
generation step. This separation keeps the loop safe to run on a cron / systemd timer.

Phases (configurable via OPTIMIZER_PHASE env var):
  read     — never writes to Meta. Just diagnoses + writes brief.
  publish  — also pauses losers and creates ads (PAUSED state, human activates).
  scale    — full autonomy: also scales winners and activates new ads.

Usage:
    from optimizer_loop import OptimizerLoop
    loop = OptimizerLoop()
    report = loop.run_once()
    print(report.summary())
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from competitor_engine import CompetitorEngine
from insights_engine import AdDiagnosis, CreativeBrief, InsightsEngine, Recommendation, Thresholds
from meta_ads_engine import MetaAdsEngine

logger = logging.getLogger(__name__)

OPTIMIZER_DIR = Path.home() / ".advideo" / "optimizer"
NEXT_BRIEF_PATH = OPTIMIZER_DIR / "next_brief.json"
RUN_LOG_PATH = OPTIMIZER_DIR / "runs.jsonl"

VALID_PHASES = ("read", "publish", "scale")


# ── Result records ───────────────────────────────────────────────────────────
@dataclass
class CycleReport:
    """Everything one cycle produced. Persisted to runs.jsonl for audit."""

    started_at: float
    finished_at: float = 0.0
    phase: str = "read"
    insights_pulled: int = 0
    diagnoses: list[dict[str, Any]] = field(default_factory=list)
    competitor_themes: dict[str, Any] = field(default_factory=dict)
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    decisions_executed: list[dict[str, Any]] = field(default_factory=list)
    decisions_blocked: list[dict[str, Any]] = field(default_factory=list)
    brief: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        winners = sum(1 for d in self.diagnoses if d["classification"] == "winner")
        losers = sum(1 for d in self.diagnoses if d["classification"] == "loser")
        fatigued = sum(1 for d in self.diagnoses if d["classification"] == "fatigued")
        return (
            f"Cycle [{self.phase}] in {self.finished_at - self.started_at:.1f}s — "
            f"{self.insights_pulled} ads, "
            f"{winners} winners / {losers} losers / {fatigued} fatigued, "
            f"{len(self.decisions_executed)} executed, "
            f"{len(self.decisions_blocked)} blocked, "
            f"{len(self.errors)} errors"
        )


# ── Loop ─────────────────────────────────────────────────────────────────────
class OptimizerLoop:
    """The closed-loop controller. Stateless across runs except for persisted briefs/logs."""

    def __init__(
        self,
        meta: MetaAdsEngine | None = None,
        insights: InsightsEngine | None = None,
        competitors: CompetitorEngine | None = None,
        thresholds: Thresholds | None = None,
        phase: str | None = None,
        competitor_search_terms: str = "",
        competitor_page_ids: list[str] | None = None,
    ) -> None:
        self.meta = meta or MetaAdsEngine()
        self.insights = insights or InsightsEngine(thresholds=thresholds)
        self.competitors = competitors or CompetitorEngine()
        self.phase = (phase or os.getenv("OPTIMIZER_PHASE", "read")).lower()
        if self.phase not in VALID_PHASES:
            raise ValueError(f"Invalid phase '{self.phase}', expected one of {VALID_PHASES}")
        self.competitor_search_terms = competitor_search_terms or os.getenv("OPTIMIZER_COMPETITOR_QUERY", "")
        self.competitor_page_ids = competitor_page_ids or [
            p for p in os.getenv("OPTIMIZER_COMPETITOR_PAGE_IDS", "").split(",") if p.strip()
        ]
        OPTIMIZER_DIR.mkdir(parents=True, exist_ok=True)

    # ── Main entry ──────────────────────────────────────────────────────────
    def run_once(self, date_preset: str = "last_7d") -> CycleReport:
        """Execute one full cycle. Never raises — errors are collected on the report."""
        report = CycleReport(started_at=time.time(), phase=self.phase)

        if not self.meta.available:
            report.errors.append("Meta engine not configured (missing META_ACCESS_TOKEN/META_AD_ACCOUNT_ID)")
            report.finished_at = time.time()
            self._log_run(report)
            return report

        # 1. Pull insights
        insight_rows: list[dict[str, Any]] = []
        try:
            insight_rows = self.meta.fetch_insights(
                level="ad", date_preset=date_preset, time_increment=1
            )
            report.insights_pulled = len(insight_rows)
        except Exception as e:
            report.errors.append(f"fetch_insights failed: {e}")
            report.finished_at = time.time()
            self._log_run(report)
            return report

        # 2. Diagnose
        diagnoses: list[AdDiagnosis] = self.insights.diagnose(insight_rows, kpi_fn=self.meta.derive_kpis)
        report.diagnoses = [self._diagnosis_to_dict(d) for d in diagnoses]

        # 3. Competitor themes (best-effort, never block the loop)
        analyses = []
        if self.competitors.available and (self.competitor_search_terms or self.competitor_page_ids):
            try:
                ads = self.competitors.search_ads(
                    search_terms=self.competitor_search_terms,
                    page_ids=self.competitor_page_ids or None,
                    limit=15,
                )
                for ad in ads:
                    a = self.competitors.analyze_creative(ad)
                    if a:
                        analyses.append(a)
                report.competitor_themes = self.competitors.cluster_themes(analyses)
            except Exception as e:
                report.errors.append(f"competitor scan failed: {e}")

        # 4. Recommendations
        recommendations = self.insights.recommend(diagnoses)
        report.recommendations = [self._rec_to_dict(r) for r in recommendations]

        # 5. Build creative brief from winners + competitor themes
        winners = [d for d in diagnoses if d.classification == "winner"]
        losers = [d for d in diagnoses if d.classification == "loser"]
        brief = self.insights.build_brief(
            winners=winners,
            losers=losers,
            competitor_themes=report.competitor_themes or None,
        )
        report.brief = self._brief_to_dict(brief)
        self._persist_brief(brief)

        # 6. Execute (gated by phase)
        for rec in recommendations:
            try:
                self._execute(rec, report)
            except Exception as e:
                report.errors.append(f"execute {rec.action} on {rec.target}: {e}")

        report.finished_at = time.time()
        self._log_run(report)
        logger.info(report.summary())
        return report

    # ── Execution ───────────────────────────────────────────────────────────
    def _execute(self, rec: Recommendation, report: CycleReport) -> None:
        """Apply one recommendation, respecting the current phase.

        Phase rules:
          - read    → never call any write API. Brief still gets persisted.
          - publish → pauses + create_variant allowed. No scaling.
          - scale   → everything allowed.
        """
        if rec.action == "create_variant":
            # We only persist the intent — the brief file already exists.
            report.decisions_executed.append({
                "action": "create_variant",
                "target": rec.target,
                "reason": rec.reason,
                "result": "queued (see next_brief.json)",
            })
            return

        if self.phase == "read":
            report.decisions_blocked.append({
                "action": rec.action,
                "target": rec.target,
                "reason": rec.reason,
                "blocked_by": "phase=read",
            })
            return

        if rec.action == "pause":
            decision = self.meta.pause_ad(rec.target, rec.reason)
            self._record_decision(report, decision)
            return

        if rec.action == "scale":
            if self.phase != "scale":
                report.decisions_blocked.append({
                    "action": rec.action,
                    "target": rec.target,
                    "reason": rec.reason,
                    "blocked_by": f"phase={self.phase}",
                })
                return
            multiplier = float(rec.payload.get("multiplier", 1.25))
            max_factor = float(rec.payload.get("max_factor", 4.0))
            try:
                adset = self.meta._request("GET", rec.target, params={"fields": "daily_budget"})  # noqa: SLF001
                current_cents = int(adset.get("daily_budget", 0) or 0)
            except Exception as e:
                report.errors.append(f"scale {rec.target}: could not read current budget — {e}")
                return
            if current_cents == 0:
                report.decisions_blocked.append({
                    "action": "scale",
                    "target": rec.target,
                    "reason": rec.reason,
                    "blocked_by": "no daily_budget on adset (CBO?)",
                })
                return
            new_cents = int(current_cents * multiplier)
            # Cap against max_factor of original — we approximate "original" as the
            # smallest budget we've ever scaled this adset to (stored locally).
            cap = self._scale_cap_cents(rec.target, current_cents, max_factor)
            new_cents = min(new_cents, cap)
            if new_cents <= current_cents:
                report.decisions_blocked.append({
                    "action": "scale",
                    "target": rec.target,
                    "reason": rec.reason,
                    "blocked_by": f"already at max scale (cap={cap} cents)",
                })
                return
            decision = self.meta.scale_adset_budget(rec.target, new_cents, rec.reason)
            self._record_decision(report, decision)
            self._record_scale_baseline(rec.target, current_cents)
            return

        report.errors.append(f"unknown action: {rec.action}")

    def _scale_cap_cents(self, adset_id: str, current_cents: int, max_factor: float) -> int:
        """Compute max allowed budget = max_factor × original_budget seen for this adset."""
        baseline_path = OPTIMIZER_DIR / "scale_baselines.json"
        baselines: dict[str, int] = {}
        if baseline_path.exists():
            try:
                baselines = json.loads(baseline_path.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        original = baselines.get(adset_id, current_cents)
        return int(original * max_factor)

    def _record_scale_baseline(self, adset_id: str, current_cents: int) -> None:
        """Remember the smallest budget we've ever seen for this adset."""
        baseline_path = OPTIMIZER_DIR / "scale_baselines.json"
        baselines: dict[str, int] = {}
        if baseline_path.exists():
            try:
                baselines = json.loads(baseline_path.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        if adset_id not in baselines or current_cents < baselines[adset_id]:
            baselines[adset_id] = current_cents
            baseline_path.write_text(json.dumps(baselines, indent=2))

    def _record_decision(self, report: CycleReport, decision) -> None:
        entry = {
            "action": decision.action,
            "target": decision.target,
            "reason": decision.reason,
            "executed": decision.executed,
            "result": decision.api_result,
        }
        if decision.executed:
            report.decisions_executed.append(entry)
        else:
            report.decisions_blocked.append(entry)

    # ── Persistence ─────────────────────────────────────────────────────────
    def _persist_brief(self, brief: CreativeBrief) -> None:
        NEXT_BRIEF_PATH.write_text(json.dumps(self._brief_to_dict(brief), indent=2))

    def _log_run(self, report: CycleReport) -> None:
        with RUN_LOG_PATH.open("a") as f:
            f.write(json.dumps({
                "started_at": report.started_at,
                "finished_at": report.finished_at,
                "phase": report.phase,
                "insights_pulled": report.insights_pulled,
                "n_diagnoses": len(report.diagnoses),
                "n_recommendations": len(report.recommendations),
                "n_executed": len(report.decisions_executed),
                "n_blocked": len(report.decisions_blocked),
                "n_errors": len(report.errors),
                "errors": report.errors,
            }) + "\n")

    def recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        if not RUN_LOG_PATH.exists():
            return []
        lines = RUN_LOG_PATH.read_text().strip().splitlines()
        out = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    @staticmethod
    def load_next_brief() -> dict[str, Any] | None:
        if not NEXT_BRIEF_PATH.exists():
            return None
        try:
            return json.loads(NEXT_BRIEF_PATH.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    # ── Serialization helpers ───────────────────────────────────────────────
    @staticmethod
    def _diagnosis_to_dict(d: AdDiagnosis) -> dict[str, Any]:
        return {
            "ad_id": d.ad_id,
            "ad_name": d.ad_name,
            "adset_id": d.adset_id,
            "classification": d.classification,
            "confidence": round(d.confidence, 3),
            "reasons": d.reasons,
            "kpis": {k: round(v, 4) if isinstance(v, float) else v for k, v in d.kpis.items()},
        }

    @staticmethod
    def _rec_to_dict(r: Recommendation) -> dict[str, Any]:
        return {
            "action": r.action,
            "target": r.target,
            "reason": r.reason,
            "confidence": round(r.confidence, 3),
            "payload": r.payload,
        }

    @staticmethod
    def _brief_to_dict(b: CreativeBrief) -> dict[str, Any]:
        return {
            "objective": b.objective,
            "target_metric": b.target_metric,
            "inspired_by_winners": b.inspired_by_winners,
            "inspired_by_competitors": b.inspired_by_competitors,
            "hook_directive": b.hook_directive,
            "format_directive": b.format_directive,
            "tone_directive": b.tone_directive,
            "cta_directive": b.cta_directive,
            "must_avoid": b.must_avoid,
            "notes": b.notes,
            "generated_at": time.time(),
        }


# ── CLI / cron entry point ───────────────────────────────────────────────────
def main() -> None:
    """`python -m optimizer_loop` — run one cycle and print the summary.

    Designed to be called from cron / systemd timer:
        */60 * * * * cd /path/to/advideo-creator && uv run python -m optimizer_loop
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    loop = OptimizerLoop()
    report = loop.run_once()
    print(report.summary())
    if report.errors:
        print("Errors:")
        for e in report.errors:
            print(f"  - {e}")


if __name__ == "__main__":
    main()
