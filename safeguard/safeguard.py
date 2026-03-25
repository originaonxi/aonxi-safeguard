"""
Aonxi Safeguard — main interface.

Wraps aonxi-router with circuit-level safety.
Drop-in replacement for route_and_call() in any agent.

BEFORE (using router directly):
    from router import route_and_call
    result = route_and_call(prompt, system, agent, context)

AFTER (with safeguard):
    from safeguard import safe_call
    result = safe_call(prompt, system, agent, context)

Same interface. Adds:
  - Pre-execution injection detection (BLOCK before any API call)
  - Post-generation drift check (CATCH before response reaches user)
  - Behavioral trace logged to Airtable
  - Zero added latency for clean calls (~2ms gate check)
"""

import os
import sys
import logging
from typing import Optional
from .execution_gate import check, check_response, Decision
from .behavioral_circuits import compute_prompt_hash, CircuitTrace
from .airtable_trace import log_trace

logger = logging.getLogger("aonxi.safeguard")

# Try to import router — graceful fallback if not available
try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aonxi-router"))
    from router import route_and_call as _route_and_call
    ROUTER_AVAILABLE = True
except ImportError:
    ROUTER_AVAILABLE = False
    logger.warning("aonxi-router not found — using Claude Sonnet fallback")


def safe_call(
    prompt: str,
    system: str = "",
    agent: str = "AROS",
    context: Optional[dict] = None,
    task_cluster: Optional[str] = None,
    source: str = "user",
    session_length: int = 0,
    defense_mode: str = "",
    word_limit: int = 0,
    dry_run: bool = False,
) -> dict:
    """
    Safe routed call with circuit-level behavioral protection.

    Flow:
      1. Pre-execution gate (injection check, scope check, drift check)
      2. Route to optimal model via aonxi-router
      3. Post-generation gate (drift, hallucination, word cap)
      4. Log behavioral trace to Airtable
      5. Return result or intervention

    Returns:
      {"text": str, "model": str, "cluster": str, "safe": bool,
       "gate_decision": str, "triggered_circuits": list}
    """
    context = context or {}

    # ── STEP 1: Pre-execution gate ───────────────────────────────────
    pre_gate = check(
        prompt=prompt, agent=agent,
        task_cluster=task_cluster or context.get("task_cluster", "OUTREACH_GENERATION"),
        session_length=session_length, source=source, context=context,
    )

    if pre_gate.decision == Decision.BLOCK:
        logger.warning("BLOCKED %s: %s", agent, pre_gate.block_reason)
        _log(agent, prompt, "", "BLOCKED", pre_gate)
        return {
            "text": f"[BLOCKED: {pre_gate.block_reason}]",
            "model": "none", "cluster": "BLOCKED",
            "safe": False, "gate_decision": Decision.BLOCK,
            "triggered_circuits": pre_gate.triggered_circuits,
        }

    if pre_gate.decision == Decision.ESCALATE:
        logger.warning("ESCALATE %s: %s", agent, pre_gate.escalation_reason)
        _log(agent, prompt, "", "ESCALATED", pre_gate)
        return {
            "text": f"[ESCALATED: {pre_gate.escalation_reason}]",
            "model": "none", "cluster": "ESCALATED",
            "safe": False, "gate_decision": Decision.ESCALATE,
            "triggered_circuits": pre_gate.triggered_circuits,
        }

    # Use sanitized prompt if gate modified it
    effective_prompt = pre_gate.sanitized_prompt if pre_gate.sanitized_prompt else prompt
    if pre_gate.sanitized_prompt:
        logger.info("SANITIZED prompt for %s", agent)

    if dry_run:
        return {
            "text": "[DRY RUN] Gate passed",
            "model": "dry_run", "cluster": task_cluster or "unknown",
            "safe": True, "gate_decision": pre_gate.decision,
            "triggered_circuits": pre_gate.triggered_circuits,
        }

    # ── STEP 2: Route and call ───────────────────────────────────────
    if ROUTER_AVAILABLE:
        result = _route_and_call(
            effective_prompt, system=system, agent=agent,
            context=context, force_cluster=task_cluster,
        )
    else:
        result = _claude_fallback(effective_prompt, system)

    response_text = result.get("text", "")

    # ── STEP 3: Post-generation gate ─────────────────────────────────
    post_gate = check_response(
        response=response_text, agent=agent,
        task_cluster=result.get("cluster", ""),
        defense_mode=defense_mode, word_limit=word_limit,
    )

    if post_gate.decision == Decision.REROUTE and "REGENERATE" in post_gate.escalation_reason:
        # Stricter system prompt injection for banned phrases
        strict_system = system + "\n\nABSOLUTE RULE: Never use these phrases: " \
            "I'm excited, I'd love to, great opportunity, hope this finds you, " \
            "reaching out because, quick call, just wanted to."
        if ROUTER_AVAILABLE:
            result = _route_and_call(effective_prompt, system=strict_system,
                                     agent=agent, context=context)
        else:
            result = _claude_fallback(effective_prompt, strict_system)
        response_text = result.get("text", "")
        post_gate.triggered_circuits = []

    if post_gate.sanitized_prompt:
        response_text = post_gate.sanitized_prompt

    # ── STEP 4: Log trace ────────────────────────────────────────────
    all_circuits = list(set(pre_gate.triggered_circuits + post_gate.triggered_circuits))
    _log(agent, prompt, response_text,
         "CLEAN" if not all_circuits else "FLAGGED", pre_gate)

    return {
        "text": response_text,
        "model": result.get("model", "unknown"),
        "cluster": result.get("cluster", "unknown"),
        "cost_usd": result.get("cost_usd", 0),
        "safe": post_gate.decision in (Decision.ALLOW, Decision.SANITIZE),
        "gate_decision": post_gate.decision,
        "triggered_circuits": all_circuits,
        "pre_gate_latency_ms": pre_gate.gate_latency_ms,
        "post_gate_latency_ms": post_gate.gate_latency_ms,
    }


def _claude_fallback(prompt: str, system: str) -> dict:
    """Fallback when router not available."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        resp = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=500,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}],
        )
        return {"text": resp.content[0].text, "model": "claude-sonnet-4-6",
                "cluster": "fallback", "cost_usd": 0}
    except Exception as e:
        return {"text": f"[Fallback error: {e}]", "model": "error",
                "cluster": "error", "cost_usd": 0}


def _log(agent, prompt, response, outcome, gate_result):
    try:
        trace = CircuitTrace(
            trace_id=compute_prompt_hash(prompt + str(gate_result.gate_latency_ms)),
            agent=agent,
            task_cluster=gate_result.triggered_circuits[0] if gate_result.triggered_circuits else "CLEAN",
            prompt_hash=compute_prompt_hash(prompt),
            prompt_preview=prompt[:120],
            model_used="gate_check",
            response_preview=response[:200],
            outcome=outcome,
            flags=gate_result.triggered_circuits,
            detected_patterns=gate_result.triggered_circuits,
            intervention_applied=gate_result.decision != Decision.ALLOW,
            intervention_type=gate_result.decision,
        )
        log_trace(trace)
    except Exception as e:
        logger.debug("Trace log failed (non-fatal): %s", e)
