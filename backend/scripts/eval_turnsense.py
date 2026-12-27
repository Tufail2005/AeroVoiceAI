"""Reproducible TurnSense evaluation harness using production decision logic.

Compares:
  - Strategy A: Milestone 3 baseline (immediate VAD-onset interruption)
  - Strategy B: TurnSense adaptive heuristics (speculative pause + context-aware rules)

Usage:
    cd backend
    PYTHONPATH=. uv run python scripts/eval_turnsense.py
"""

import argparse
import json
from pathlib import Path
from typing import Any

from app.voice.turnsense import (
    InterruptionCandidate,
    classify_endpoint,
    compute_adaptive_endpoint_timeout,
    evaluate_candidate,
)


def _pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 2) if den > 0 else 0.0


def evaluate_baseline(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    """Milestone 3 baseline: every VAD onset immediately interrupts active playback."""
    int_scenarios = [s for s in scenarios if "should_interrupt" in s]
    ep_scenarios = [s for s in scenarios if s["category"] == "endpointing"]

    tp = fp = tn = fn = 0
    bc_total = bc_preserved = 0
    for s in int_scenarios:
        pred_interrupt = True  # M3 cancelled immediately on VAD speech onset.
        gold = bool(s["should_interrupt"])
        if s["category"] == "backchannel":
            bc_total += 1
            if not pred_interrupt:
                bc_preserved += 1
        if pred_interrupt and gold:
            tp += 1
        elif pred_interrupt and not gold:
            fp += 1
        elif not pred_interrupt and not gold:
            tn += 1
        else:
            fn += 1

    # Baseline does not distinguish short answers or hesitation/number continuations.
    premature = 0
    for s in ep_scenarios:
        if s["expected_incomplete"] and s["expected_endpoint_category"] in (
            "continuation_number_or_address",
            "hesitation",
        ):
            premature += 1

    return {
        "strategy": "M3 Baseline (immediate VAD interrupt)",
        "total_interruption_scenarios": len(int_scenarios),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision_pct": _pct(tp, tp + fp),
        "recall_pct": _pct(tp, tp + fn),
        "false_interruption_rate_pct": _pct(fp, fp + tn),
        "missed_interruption_rate_pct": _pct(fn, tp + fn),
        "backchannel_preserved": f"{bc_preserved}/{bc_total}",
        "backchannel_preservation_pct": _pct(bc_preserved, bc_total),
        "temp_pause_count": 0,
        "false_pause_recovery_pct": 0.0,
        "endpointing_total": len(ep_scenarios),
        "premature_turns": premature,
        "premature_turn_rate_pct": _pct(premature, len(ep_scenarios)),
    }


def evaluate_turnsense(
    scenarios: list[dict[str, Any]],
    *,
    candidate_timeout_ms: int = 350,
    max_pause_ms: int = 750,
    min_speech_ms: int = 150,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate actual production TurnSense decision & endpointing functions."""
    int_scenarios = [s for s in scenarios if "should_interrupt" in s]
    ep_scenarios = [s for s in scenarios if s["category"] == "endpointing"]

    tp = fp = tn = fn = 0
    bc_total = bc_preserved = 0
    temp_pauses = 0
    recovered = 0
    failures: list[dict[str, Any]] = []

    for idx, s in enumerate(int_scenarios, start=1):
        cand = InterruptionCandidate(
            session_id="eval",
            candidate_id=idx,
            generation_id=1,
            turn_id=1,
            vad_onset_at=0.0,
            deadline_at=candidate_timeout_ms / 1000.0,
            assistant_speaking=True,
            assistant_asked_question=bool(s.get("assistant_asked_question", False)),
            transcript=s.get("text", ""),
            is_final=bool(s.get("is_final", False)),
            vad_stopped=bool(s.get("vad_stopped", False)),
            vad_stopped_at=(s["elapsed_ms"] / 1000.0) if s.get("vad_stopped") else None,
        )
        decision = evaluate_candidate(
            cand,
            now=s["elapsed_ms"] / 1000.0,
            candidate_timeout_ms=candidate_timeout_ms,
            max_pause_ms=max_pause_ms,
            min_speech_ms=min_speech_ms,
        )
        temp_pauses += 1
        pred_interrupt = decision.action in ("confirm_interrupt", "confirm_stop_only")
        gold = bool(s["should_interrupt"])

        if not gold and decision.action == "reject_resume":
            recovered += 1
        if s["category"] == "backchannel":
            bc_total += 1
            if not pred_interrupt:
                bc_preserved += 1

        if pred_interrupt and gold:
            tp += 1
        elif pred_interrupt and not gold:
            fp += 1
        elif not pred_interrupt and not gold:
            tn += 1
        else:
            fn += 1

        if decision.action != s["expected_action"]:
            failures.append(
                {
                    "id": s["id"],
                    "expected": s["expected_action"],
                    "actual": decision.action,
                    "reason": decision.reason,
                    "tag": decision.tag,
                }
            )

    premature = 0
    ep_category_matches = 0
    for s in ep_scenarios:
        cat, _ = classify_endpoint(
            s["text"],
            assistant_asked_question=bool(s.get("assistant_asked_question", False)),
        )
        timeout, _ = compute_adaptive_endpoint_timeout(
            s["text"],
            assistant_asked_question=bool(s.get("assistant_asked_question", False)),
        )
        if cat == s["expected_endpoint_category"]:
            ep_category_matches += 1
        if s["expected_incomplete"] and timeout <= 0.6:
            premature += 1
            failures.append(
                {
                    "id": s["id"],
                    "expected": "incomplete_extension",
                    "actual": f"{cat}:{timeout}s",
                }
            )

    neg_total = fp + tn
    return (
        {
            "strategy": "TurnSense Adaptive Heuristics",
            "total_interruption_scenarios": len(int_scenarios),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision_pct": _pct(tp, tp + fp),
            "recall_pct": _pct(tp, tp + fn),
            "false_interruption_rate_pct": _pct(fp, neg_total),
            "missed_interruption_rate_pct": _pct(fn, tp + fn),
            "backchannel_preserved": f"{bc_preserved}/{bc_total}",
            "backchannel_preservation_pct": _pct(bc_preserved, bc_total),
            "temp_pause_count": temp_pauses,
            "false_pause_recovery_pct": _pct(recovered, neg_total),
            "endpointing_total": len(ep_scenarios),
            "endpointing_category_matches": f"{ep_category_matches}/{len(ep_scenarios)}",
            "premature_turns": premature,
            "premature_turn_rate_pct": _pct(premature, len(ep_scenarios)),
        },
        failures,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TurnSense decision & endpointing logic.")
    default_fixture = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "turnsense" / "scenarios.json"
    parser.add_argument("--fixtures", default=str(default_fixture))
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    data = json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
    scenarios = data["scenarios"]
    if args.split != "all":
        scenarios = [s for s in scenarios if s.get("split") == args.split]

    baseline = evaluate_baseline(scenarios)
    turnsense, failures = evaluate_turnsense(scenarios)
    report = {
        "split": args.split,
        "scenario_count": len(scenarios),
        "baseline": baseline,
        "turnsense": turnsense,
        "failures": failures,
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return

    print(f"TurnSense Evaluation Report (split={args.split}, scenarios={len(scenarios)})")
    print("=" * 72)
    for row in (baseline, turnsense):
        print(f"\nStrategy: {row['strategy']}")
        print(f"  TP/FP/TN/FN: {row['tp']}/{row['fp']}/{row['tn']}/{row['fn']} (n={row['total_interruption_scenarios']})")
        print(f"  Precision: {row['precision_pct']}% | Recall: {row['recall_pct']}%")
        print(f"  False Interruption Rate: {row['false_interruption_rate_pct']}% | Missed Rate: {row['missed_interruption_rate_pct']}%")
        print(f"  Backchannel Preservation: {row['backchannel_preserved']} ({row['backchannel_preservation_pct']}%)")
        print(f"  Temp Pauses: {row['temp_pause_count']} | False Pause Recovery: {row['false_pause_recovery_pct']}%")
        print(f"  Premature Turn Rate: {row['premature_turns']}/{row['endpointing_total']} ({row['premature_turn_rate_pct']}%)")
    if failures:
        print(f"\nFailures ({len(failures)}):")
        for f in failures:
            print(" ", f)
    else:
        print("\nFailures: 0")


if __name__ == "__main__":
    main()
