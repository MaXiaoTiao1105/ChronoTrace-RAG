"""Operational metrics; correctness requires an independent adjudication source."""
from collections import Counter


def summarize_repair_records(records):
    finals = [r["payload"] for r in records if r["kind"] in {"repair_acceptance", "repair_review"}]
    attempts = [r["payload"] for r in records if r["kind"] == "repair_attempt"]
    repairs = [f for f in finals if f.get("attempts") or f.get("final_status") == "review"]
    statuses = Counter(f.get("final_status") for f in finals)
    times = [a["generation_time"] for a in attempts if a.get("generation_time", 0) > 0]
    return {"requests": len(finals), "final_statuses": dict(statuses),
            "auto_repair_pass_rate": sum(f.get("final_status") == "pass" for f in repairs) / len(repairs) if repairs else None,
            "review_rate": statuses["review"] / len(finals) if finals else None,
            "average_retries": len(attempts) / len(finals) if finals else None,
            "generation_calls": len(times),
            "average_generation_time": sum(times) / len(times) if times else None,
            "actions": dict(Counter(a["repair_action"] for a in attempts)),
            "location_accuracy": None, "error_repair_rate": None,
            "adjudication_note": "Accuracy and false acceptance require independent labels; fact-check pass is not a correctness label."}
