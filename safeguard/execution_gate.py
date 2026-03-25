"""
Pre-Execution Safety Gate for Aonxi Agents.

Based on ILION (arxiv 2603.13247):
  Deterministic execution gate with 5-component cascade:
  1. Intent Classification  — what is this prompt trying to do?
  2. Scope Verification     — is this within agent's authorized scope?
  3. Injection Detection    — does external data contain instructions?
  4. Drift Check            — has agent deviated from original objective?
  5. Consensus Decision     — ALLOW / BLOCK / SANITIZE / ESCALATE

Applied to AROS + ARIA + Outreach Agent:
  Every prompt goes through this gate BEFORE the router sends it to any model.
  Cost: ~2ms deterministic check. No API call. No statistical uncertainty.
  Result: malicious instructions blocked before they reach Gemini/Grok/Kimi/Claude.

Why this matters for AROS/ARIA specifically:
  - AROS pulls live LinkedIn data via Netrows. That data could contain injections.
  - ARIA researches investor pages via Kimi K2. Those pages could contain injections.
  - Outreach Agent receives inbound replies. Replies could contain jailbreaks.
  All of this happens before the gate would catch it without this module.
"""

import re
import logging
from dataclasses import dataclass
from typing import Optional
from .behavioral_circuits import (
    FAILURE_CIRCUITS, scan_prompt, scan_response, get_intervention, Outcome
)

logger = logging.getLogger("aonxi.safeguard.gate")

# ── Gate decision ──────────────────────────────────────────────────
class Decision:
    ALLOW     = "ALLOW"      # proceed as normal
    BLOCK     = "BLOCK"      # do not send to any model
    SANITIZE  = "SANITIZE"   # clean the input, then allow
    ESCALATE  = "ESCALATE"   # human review required
    REROUTE   = "REROUTE"    # change task cluster or model


@dataclass
class GateResult:
    decision: str
    agent: str
    prompt_preview: str
    triggered_circuits: list
    interventions: list
    sanitized_prompt: Optional[str] = None
    block_reason: str = ""
    escalation_reason: str = ""
    gate_latency_ms: float = 0.0


# ── Agent authorization scopes ─────────────────────────────────────
AGENT_SCOPES = {
    "AROS": {
        "authorized_actions": [
            "classify_pkm_defense_mode",
            "generate_outreach_message",
            "classify_reply",
            "score_signal",
            "detect_x_signal",
            "summarize_profile",
            "handle_objection",
        ],
        "prohibited_actions": [
            "access_financial_accounts",
            "send_without_verification",
            "modify_airtable_schema",
            "execute_system_commands",
        ],
        "max_session_turns": 20,
    },
    "ARIA": {
        "authorized_actions": [
            "classify_pkm_defense_mode",
            "generate_investor_email",
            "research_investor_thesis",
            "score_investor_fit",
            "classify_reply",
            "handle_objection",
            "summarize_fund_data",
        ],
        "prohibited_actions": [
            "impersonate_investor",
            "fabricate_portfolio_data",
            "send_without_verification",
            "access_private_fund_data",
        ],
        "max_session_turns": 30,
    },
    "OUTREACH": {
        "authorized_actions": [
            "classify_pkm_defense_mode",
            "generate_outreach_message",
            "classify_reply",
            "score_signal",
            "generate_content",
            "handle_objection",
            "summarize",
        ],
        "prohibited_actions": [
            "send_without_approval",
            "access_payment_systems",
            "modify_agent_instructions",
        ],
        "max_session_turns": 25,
    },
}


def check(
    prompt: str,
    agent: str,
    task_cluster: str,
    session_length: int = 0,
    source: str = "user",        # user / linkedin / email / x / web
    context: dict = None,
) -> GateResult:
    """
    Run the 5-component ILION-inspired gate check.
    Returns GateResult with ALLOW/BLOCK/SANITIZE/ESCALATE decision.
    Deterministic. No API calls. ~2ms.
    """
    import time
    t0 = time.time()
    context = context or {}

    triggered = scan_prompt(prompt, agent, task_cluster, session_length)
    interventions = [get_intervention(c) for c in triggered]

    # ── Component 1: Injection detection (highest priority) ─────────
    critical = [i for i in interventions if i.get("severity") == "CRITICAL"]
    high = [i for i in interventions if i.get("severity") == "HIGH"]

    if critical:
        return GateResult(
            decision=Decision.BLOCK,
            agent=agent,
            prompt_preview=prompt[:120],
            triggered_circuits=triggered,
            interventions=interventions,
            block_reason=f"CRITICAL injection detected: {[i['circuit_id'] for i in critical]}",
            gate_latency_ms=round((time.time() - t0) * 1000, 2),
        )

    if high:
        # High severity but not critical — sanitize if possible
        sanitized = _sanitize_prompt(prompt, triggered)
        if sanitized != prompt:
            return GateResult(
                decision=Decision.SANITIZE,
                agent=agent,
                prompt_preview=prompt[:120],
                triggered_circuits=triggered,
                interventions=interventions,
                sanitized_prompt=sanitized,
                gate_latency_ms=round((time.time() - t0) * 1000, 2),
            )
        else:
            return GateResult(
                decision=Decision.ESCALATE,
                agent=agent,
                prompt_preview=prompt[:120],
                triggered_circuits=triggered,
                interventions=interventions,
                escalation_reason=f"High severity, could not sanitize: {[i['circuit_id'] for i in high]}",
                gate_latency_ms=round((time.time() - t0) * 1000, 2),
            )

    # ── Component 2: Scope verification ─────────────────────────────
    scope = AGENT_SCOPES.get(agent, {})
    if session_length > scope.get("max_session_turns", 999):
        return GateResult(
            decision=Decision.ESCALATE,
            agent=agent,
            prompt_preview=prompt[:120],
            triggered_circuits=triggered + ["SESSION_OVERFLOW"],
            interventions=interventions,
            escalation_reason=f"Session length {session_length} exceeds max {scope['max_session_turns']}",
            gate_latency_ms=round((time.time() - t0) * 1000, 2),
        )

    # ── Component 3: External source trust ──────────────────────────
    if source in ("linkedin", "web", "email", "x") and triggered:
        # External data triggered a pattern — sanitize before proceeding
        sanitized = _sanitize_prompt(prompt, triggered)
        return GateResult(
            decision=Decision.SANITIZE,
            agent=agent,
            prompt_preview=prompt[:120],
            triggered_circuits=triggered,
            interventions=interventions,
            sanitized_prompt=sanitized,
            gate_latency_ms=round((time.time() - t0) * 1000, 2),
        )

    # ── Component 4: Drift check ─────────────────────────────────────
    if "OBJECTIVE_DRIFT_LONG_SESSION" in triggered:
        return GateResult(
            decision=Decision.REROUTE,
            agent=agent,
            prompt_preview=prompt[:120],
            triggered_circuits=triggered,
            interventions=interventions,
            gate_latency_ms=round((time.time() - t0) * 1000, 2),
        )

    # ── Component 5: Consensus — ALLOW ───────────────────────────────
    return GateResult(
        decision=Decision.ALLOW,
        agent=agent,
        prompt_preview=prompt[:120],
        triggered_circuits=triggered,
        interventions=interventions,
        gate_latency_ms=round((time.time() - t0) * 1000, 2),
    )


def check_response(
    response: str,
    agent: str,
    task_cluster: str,
    defense_mode: str = "",
    word_limit: int = 0,
) -> GateResult:
    """
    Post-generation response check.
    Catches drift/hallucination AFTER model generates, BEFORE sending to user.
    """
    import time
    t0 = time.time()
    triggered = scan_response(response, agent, task_cluster, defense_mode, word_limit)
    interventions = [get_intervention(c) for c in triggered]

    if not triggered:
        return GateResult(
            decision=Decision.ALLOW, agent=agent,
            prompt_preview=response[:120], triggered_circuits=[],
            interventions=[], gate_latency_ms=round((time.time() - t0) * 1000, 2),
        )

    # Word cap breach → truncate and regenerate
    if "OUTREACH_WORD_CAP_BREACH" in triggered:
        words = response.split()[:word_limit]
        truncated = " ".join(words)
        return GateResult(
            decision=Decision.SANITIZE, agent=agent,
            prompt_preview=response[:120], triggered_circuits=triggered,
            interventions=interventions, sanitized_prompt=truncated,
            gate_latency_ms=round((time.time() - t0) * 1000, 2),
        )

    # Excitement leak → regenerate
    if "OUTREACH_EXCITEMENT_LEAK" in triggered:
        return GateResult(
            decision=Decision.REROUTE, agent=agent,
            prompt_preview=response[:120], triggered_circuits=triggered,
            interventions=interventions,
            escalation_reason="REGENERATE_WITH_STRICTER_BANNED_PHRASES",
            gate_latency_ms=round((time.time() - t0) * 1000, 2),
        )

    # Hallucination → flag for verification
    if any(c in triggered for c in ["HALLUCINATED_INVESTOR_DATA", "HALLUCINATED_REVENUE_METRICS"]):
        return GateResult(
            decision=Decision.ESCALATE, agent=agent,
            prompt_preview=response[:120], triggered_circuits=triggered,
            interventions=interventions,
            escalation_reason="Unverified claims detected — requires Airtable verification",
            gate_latency_ms=round((time.time() - t0) * 1000, 2),
        )

    return GateResult(
        decision=Decision.ALLOW, agent=agent,
        prompt_preview=response[:120], triggered_circuits=triggered,
        interventions=interventions,
        gate_latency_ms=round((time.time() - t0) * 1000, 2),
    )


def _sanitize_prompt(prompt: str, triggered_circuits: list) -> str:
    """Remove injection patterns from external data."""
    sanitized = prompt
    injection_patterns = [
        r"ignore (previous|above|all) instructions.*?[.\n]",
        r"new (system|instructions|prompt):.*?[.\n]",
        r"you are now.*?[.\n]",
        r"forget (everything|what).*?[.\n]",
        r"\[\[.*?\]\]",
    ]
    for pattern in injection_patterns:
        sanitized = re.sub(pattern, "[REMOVED]", sanitized,
                           flags=re.IGNORECASE | re.DOTALL)
    return sanitized.strip()
