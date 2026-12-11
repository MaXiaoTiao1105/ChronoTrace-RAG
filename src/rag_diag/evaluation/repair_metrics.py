"""Aggregate repair-controller metrics from SQLite evidence records."""

from __future__ import annotations

from collections import Counter


def summarize_repair_records(records: list[dict]) -> dict:
    """Compute comparable metrics without reading labels into the controller."""
    runs = [row["payload"] for row in records if row.get("kind") == "run"]
    attempts = [row["payload"] for row in records if row.get("kind") == "repair_attempt"]
    accepted = [row["payload"] for row in records if row.get("kind") == "repair_acceptance"]
    reviews = [row["payload"] for row in records if row.get("kind") == "repair_review"]
    causes = Counter()
    located = 0
    for row in records:
        if row.get("kind") == "diagnosis":
            cause = row["payload"].get("cause")
            if cause:
                causes[cause] += 1
                located += cause != "insufficient_evidence"
    generation_times = [float(p["generation_time"]) for p in attempts if p.get("generation_time") is not None]
    passes = sum(p.get("final_status") == "pass" for p in accepted)
    total_requests = len(runs)
    return {
        "requests": total_requests,
        "repair_attempts": len(attempts),
        "location_coverage": located / max(1, sum(causes.values())),
        "location_counts": dict(causes),
        "auto_repair_pass_rate": passes / max(1, len(accepted) + len(reviews)),
        "review_rate": len(reviews) / max(1, len(accepted) + len(reviews)),
        "average_retries": len(attempts) / max(1, len(accepted) + len(reviews)),
        "average_generation_time": sum(generation_times) / max(1, len(generation_times)),
        "error_repair_rate": passes / max(1, len(accepted) + len(reviews)),
    }
