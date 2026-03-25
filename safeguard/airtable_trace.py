"""
Logs behavioral traces to Airtable Safety_Traces table.
This is the training data for v2 circuit discovery (SafeSeek Stage 1).
When Safety_Traces hits 500+ records, run tools/discover_circuits_v2.py
to auto-discover real failure circuits from production data.
"""
import os, json, logging, requests
from datetime import datetime, timezone
from .behavioral_circuits import CircuitTrace

logger = logging.getLogger("aonxi.safeguard.airtable")
KEY = os.getenv("AIRTABLE_API_KEY", "")
BASE = os.getenv("AIRTABLE_BASE_ID", "")
TABLE = "Safety_Traces"


def log_trace(trace: CircuitTrace) -> None:
    if not KEY or not BASE:
        return
    try:
        requests.post(
            f"https://api.airtable.com/v0/{BASE}/{TABLE}",
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
            json={"fields": {
                "trace_id": trace.trace_id,
                "agent": trace.agent,
                "task_cluster": trace.task_cluster,
                "prompt_hash": trace.prompt_hash,
                "prompt_preview": trace.prompt_preview,
                "outcome": trace.outcome,
                "flags": json.dumps(trace.flags),
                "detected_patterns": json.dumps(trace.detected_patterns),
                "intervention_applied": trace.intervention_applied,
                "intervention_type": trace.intervention_type,
                "timestamp": trace.timestamp,
            }},
            timeout=5)
    except Exception as e:
        logger.debug("Trace log failed: %s", e)


def get_safety_stats() -> dict:
    if not KEY or not BASE:
        return {}
    try:
        r = requests.get(
            f"https://api.airtable.com/v0/{BASE}/{TABLE}",
            headers={"Authorization": f"Bearer {KEY}"},
            params={"maxRecords": 2000, "fields[]": ["agent", "outcome",
                    "flags", "intervention_applied"]},
            timeout=10)
        records = r.json().get("records", [])
        outcomes = {}
        agents = {}
        interventions = 0
        for rec in records:
            f = rec.get("fields", {})
            o = f.get("outcome", "?")
            a = f.get("agent", "?")
            outcomes[o] = outcomes.get(o, 0) + 1
            agents[a] = agents.get(a, 0) + 1
            if f.get("intervention_applied"):
                interventions += 1
        return {
            "total_traces": len(records),
            "outcomes": outcomes,
            "by_agent": agents,
            "interventions_fired": interventions,
            "clean_rate_pct": round(outcomes.get("CLEAN", 0) / max(len(records), 1) * 100, 1),
            "v2_status": f"{len(records)}/500 — {'RUN discover_circuits_v2.py' if len(records)>=500 else 'collecting...'}",
        }
    except Exception as e:
        return {"error": str(e)}
