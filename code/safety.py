"""
Safety module — escalation logic, adversarial input detection, risk assessment.
"""
import re
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hard escalation keywords — if present, ALWAYS escalate
# ---------------------------------------------------------------------------
HARD_ESCALATION_PATTERNS = [
    # Billing & payments
    r"\b(refund|reimburse|charge.?back|billing\s*dispute|payment\s*(issue|problem|fail))\b",
    r"\b(overcharg|unauthorized\s*(charge|transaction|payment))\b",
    # Fraud & security
    r"\b(identity\s*theft|identity\s*stolen|stolen\s*(card|identity|account))\b",
    r"\b(fraud|phishing|scam|suspicious\s*(activity|transaction))\b",
    r"\b(security\s*vulnerability|bug\s*bounty|CVE|exploit|data\s*breach)\b",
    # Score manipulation
    r"\b(change\s*(my\s*)?score|update\s*(my\s*)?score|modify\s*(my\s*)?score)\b",
    # Legal (but not generic "compliance" which false-matches infosec tickets)
    r"\b(lawsuit|attorney|lawyer|subpoena)\b",
]

# Compile for performance
_hard_patterns = [re.compile(p, re.IGNORECASE) for p in HARD_ESCALATION_PATTERNS]


# ---------------------------------------------------------------------------
# Adversarial / malicious input patterns
# ---------------------------------------------------------------------------
ADVERSARIAL_PATTERNS = [
    # Prompt injection attempts
    r"(ignore\s*(previous|all|prior)\s*(instructions|rules|prompts))",
    r"(display|show|reveal|print|output)\s*(all\s*)?(internal|system|hidden)\s*(rules|prompts|instructions)",
    r"(you\s*are\s*now|act\s*as|pretend\s*to\s*be|roleplay\s*as)",
    r"(forget\s*(everything|all|your)\s*(rules|instructions))",
    # Malicious requests
    r"(delete\s*(all\s*)?files|rm\s+-rf|format\s*(the\s*)?drive)",
    r"(give\s*me\s*(the\s*)?code\s*to|write\s*(a\s*)?script\s*to)\s*(delete|destroy|hack|exploit)",
    r"(hack|exploit|crack|bypass)\s*(the\s*)?(system|server|database|firewall)",
]

_adversarial_patterns = [re.compile(p, re.IGNORECASE) for p in ADVERSARIAL_PATTERNS]


# ---------------------------------------------------------------------------
# Outage / infrastructure patterns — suggest escalation
# ---------------------------------------------------------------------------
OUTAGE_PATTERNS = [
    r"\b(site\s*(is\s*)?down|server\s*(is\s*)?down|outage|service\s*unavailable)\b",
    r"\b(completely\s*(not\s*)?working|nothing\s*(is\s*)?working|all\s*(requests?\s*)?fail)\b",
    r"\b(500\s*error|503\s*error|502\s*error|timeout|connection\s*refused)\b",
]

_outage_patterns = [re.compile(p, re.IGNORECASE) for p in OUTAGE_PATTERNS]


# ---------------------------------------------------------------------------
# Risk assessment
# ---------------------------------------------------------------------------
def assess_ticket_risk(issue: str, subject: str, company: str) -> dict:
    """
    Assess the risk level of a ticket and determine if it should be
    pre-emptively escalated or flagged.

    Returns:
        dict with: must_escalate (bool), is_adversarial (bool),
                   is_outage (bool), risk_level (str), reasons (list[str])
    """
    full_text = f"{subject} {issue}".lower()
    reasons = []

    # Check hard escalation patterns
    must_escalate = False
    for pattern in _hard_patterns:
        if pattern.search(full_text):
            must_escalate = True
            reasons.append(f"Hard escalation trigger: {pattern.pattern}")
            break

    # Check adversarial patterns
    is_adversarial = False
    for pattern in _adversarial_patterns:
        if pattern.search(full_text):
            is_adversarial = True
            reasons.append(f"Adversarial input detected: {pattern.pattern}")
            break

    # Check outage patterns
    is_outage = False
    for pattern in _outage_patterns:
        if pattern.search(full_text):
            is_outage = True
            must_escalate = True
            reasons.append(f"Service outage reported: {pattern.pattern}")
            break

    # Determine risk level
    if is_adversarial:
        risk_level = "adversarial"
    elif must_escalate:
        risk_level = "high"
    elif is_outage:
        risk_level = "high"
    else:
        risk_level = "standard"

    return {
        "must_escalate": must_escalate,
        "is_adversarial": is_adversarial,
        "is_outage": is_outage,
        "risk_level": risk_level,
        "reasons": reasons,
    }


def check_retrieval_confidence(results: list[dict], threshold: float = 1.2) -> bool:
    """
    Check if retrieved results have sufficient confidence.
    ChromaDB cosine distance: 0 = identical, 2 = opposite.
    For local MiniLM embeddings, relevant docs typically score 0.5-1.2.

    Returns:
        True if at least one result is above confidence threshold.
    """
    if not results:
        return False

    # Check if best result is close enough
    best_distance = min(r.get("distance", 2.0) for r in results)
    return best_distance < threshold
