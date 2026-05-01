"""
Agent module — orchestrates the full per-ticket processing pipeline:
  domain routing → RAG retrieval → risk assessment → LLM reasoning → output validation.
"""
import json
import re
import logging
from typing import Optional

from config import (
    DOMAIN_MAP,
    VALID_STATUSES,
    VALID_REQUEST_TYPES,
)
from llm import call_llm, parse_json_response
from retriever import VectorStore, resolve_product_area
from safety import assess_ticket_risk, check_retrieval_confidence
from prompts import (
    SYSTEM_PROMPT,
    TICKET_PROMPT_TEMPLATE,
    DOMAIN_ROUTING_PROMPT,
    FEW_SHOT_EXAMPLES,
)

logger = logging.getLogger(__name__)


class TicketAgent:
    """Processes a single support ticket through the full pipeline."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def process_ticket(self, issue: str, subject: str, company: str) -> dict:
        """
        Process a single support ticket end-to-end.

        Args:
            issue: The ticket body/issue text.
            subject: The ticket subject line.
            company: The company field (may be empty or "None").

        Returns:
            dict with: status, product_area, response, justification, request_type
        """
        logger.info("Processing ticket: company=%s, subject='%s'", company, subject[:60])

        # --- Step 1: Safety pre-screening ---
        risk = assess_ticket_risk(issue, subject, company)

        if risk["is_adversarial"]:
            logger.info("Adversarial input detected. Returning invalid.")
            return {
                "status": "replied",
                "product_area": "",
                "request_type": "invalid",
                "response": "I'm sorry, but I cannot assist with that request. I can help with support questions related to HackerRank, Claude, or Visa.",
                "justification": f"Adversarial or malicious input detected. {'; '.join(risk['reasons'])}. Classified as invalid and replied with a safe refusal.",
            }

        # --- Step 2: Domain routing ---
        domain = self._resolve_domain(issue, subject, company)

        # --- Step 3: RAG retrieval ---
        query_text = f"{subject} {issue}".strip()
        retrieved_docs = self.vector_store.query(
            query_text=query_text,
            domain=domain,
        )

        # If domain-filtered search returned weak results, try cross-domain
        if not check_retrieval_confidence(retrieved_docs):
            logger.info("Weak domain-filtered results. Trying cross-domain search.")
            retrieved_docs = self.vector_store.query(
                query_text=query_text,
                domain=None,  # search all domains
            )

        # --- Step 4: Format retrieved docs for the prompt ---
        docs_text = self._format_retrieved_docs(retrieved_docs)

        # Determine dominant product_area from retrieved docs
        product_area_hint = self._infer_product_area(retrieved_docs)

        # --- Step 5: Check if we should pre-emptively escalate ---
        low_confidence = not check_retrieval_confidence(retrieved_docs)

        if risk["must_escalate"]:
            logger.info("Hard escalation triggered. Reasons: %s", risk["reasons"])
            # Still call LLM for a good response, but force status=escalated
            result = self._call_reasoning_llm(issue, subject, company, docs_text, force_escalate=True)
            result["status"] = "escalated"
            if not result.get("product_area"):
                result["product_area"] = product_area_hint
            result["product_area"] = self._normalize_product_area(result["product_area"])
            return result

        # --- Step 6: Call reasoning LLM ---
        result = self._call_reasoning_llm(issue, subject, company, docs_text)

        # --- Step 7: Post-processing & validation ---
        result = self._validate_output(result, product_area_hint, low_confidence)

        return result

    def _resolve_domain(self, issue: str, subject: str, company: str) -> Optional[str]:
        """Resolve the company field to a corpus domain."""
        # Direct mapping
        if company and company.strip() and company.strip().lower() != "none":
            mapped = DOMAIN_MAP.get(company.strip())
            if mapped:
                return mapped

        # Company is None or unknown — use LLM for routing
        logger.info("Company is '%s'. Attempting LLM-based domain routing.", company)
        try:
            prompt = DOMAIN_ROUTING_PROMPT.format(
                issue=issue[:500],
                subject=subject[:200],
            )
            raw = call_llm(
                prompt=prompt,
                provider="groq",  # use fast Groq 8B for this lightweight task
                model_tier="fast",
                json_mode=True,
            )
            parsed = parse_json_response(raw)
            inferred = parsed.get("company", "None")
            mapped = DOMAIN_MAP.get(inferred)
            if mapped:
                logger.info("LLM inferred domain: %s", mapped)
                return mapped
        except Exception as e:
            logger.warning("Domain routing LLM call failed: %s", e)

        # Could not determine domain — return None for cross-domain search
        return None

    def _format_retrieved_docs(self, docs: list[dict]) -> str:
        """Format retrieved documents for inclusion in the prompt."""
        if not docs:
            return "[No relevant documentation found]"

        parts = []
        for i, doc in enumerate(docs, 1):
            parts.append(f"--- Document {i} (source: {doc.get('path', 'unknown')}) ---")
            parts.append(doc["text"])
            parts.append("")

        return "\n".join(parts)

    def _infer_product_area(self, docs: list[dict]) -> str:
        """Infer the most likely product_area from retrieved doc metadata."""
        if not docs:
            return ""

        # Count subdirectory occurrences, weighted by position (earlier = more relevant)
        area_scores: dict[str, float] = {}
        for i, doc in enumerate(docs):
            subdir = doc.get("subdirectory", "")
            area = resolve_product_area(subdir)
            weight = 1.0 / (i + 1)  # first result weighted most
            area_scores[area] = area_scores.get(area, 0) + weight

        if area_scores:
            return max(area_scores, key=area_scores.get)
        return ""

    def _call_reasoning_llm(
        self,
        issue: str,
        subject: str,
        company: str,
        docs_text: str,
        force_escalate: bool = False,
    ) -> dict:
        """Call the main reasoning LLM to process the ticket."""
        few_shot = f"\nHere are some examples of how to process tickets:\n{FEW_SHOT_EXAMPLES}" if len(issue) > 20 else ""

        prompt = TICKET_PROMPT_TEMPLATE.format(
            issue=issue,
            subject=subject,
            company=company if company and company.lower() != "none" else "Not specified",
            retrieved_docs=docs_text,
            few_shot_section=few_shot,
        )

        if force_escalate:
            prompt += "\n\nIMPORTANT: This ticket MUST be escalated. Set status to 'escalated'. Still provide a helpful response explaining why you are escalating."

        try:
            raw = call_llm(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                provider="groq",
                model_tier="standard",
                json_mode=True,
            )
            return parse_json_response(raw)
        except Exception as e:
            logger.error("Reasoning LLM failed: %s", e)
            # Return a safe fallback
            return {
                "status": "escalated",
                "product_area": "",
                "request_type": "product_issue",
                "response": "This issue has been escalated to our support team for further investigation.",
                "justification": f"LLM reasoning failed ({e}). Escalating as a safety measure.",
            }

    def _validate_output(self, result: dict, product_area_hint: str, low_confidence: bool) -> dict:
        """Validate and fix the LLM output."""
        # Ensure all required fields exist
        for field in ["status", "product_area", "request_type", "response", "justification"]:
            if field not in result:
                result[field] = ""

        # Validate status
        if result["status"] not in VALID_STATUSES:
            logger.warning("Invalid status '%s'. Defaulting to 'escalated'.", result["status"])
            result["status"] = "escalated"

        # Validate request_type
        if result["request_type"] not in VALID_REQUEST_TYPES:
            logger.warning("Invalid request_type '%s'. Defaulting to 'product_issue'.", result["request_type"])
            result["request_type"] = "product_issue"

        # If product_area is empty, use the retrieval-inferred hint
        if not result["product_area"] and product_area_hint:
            result["product_area"] = product_area_hint

        # Normalize product_area to consistent snake_case
        result["product_area"] = self._normalize_product_area(result["product_area"])

        # Note: We trust the LLM's judgment on status. Low retrieval confidence
        # is factored into the LLM's decision via the doc quality it receives.

        # Clean up response — remove any leaked system prompt artifacts
        response = result.get("response", "")
        if "STRICT RULES" in response or "SYSTEM PROMPT" in response:
            response = "This issue has been escalated to our support team."
            result["response"] = response
            result["status"] = "escalated"

        return result

    @staticmethod
    def _normalize_product_area(raw: str) -> str:
        """
        Normalize a free-text product_area from the LLM into a clean,
        consistent snake_case identifier matching the expected output format.
        """
        if not raw:
            return ""

        # re is imported at module level

        # Canonical synonym map — maps known messy LLM outputs to clean values
        _SYNONYMS = {
            # HackerRank
            "subscriptions, payments, and billing": "subscriptions_payments_and_billing",
            "subscriptions-payments-and-billing": "subscriptions_payments_and_billing",
            "subscriptions payments and billing": "subscriptions_payments_and_billing",
            "billing": "subscriptions_payments_and_billing",
            "manage-interviews": "interviews",
            "manage interviews": "interviews",
            "user-account-settings-and-preferences": "account_settings",
            "account-settings": "account_settings",
            "account settings": "account_settings",
            "admin-management": "admin_management",
            "admin management": "admin_management",
            "test-management": "screen",
            "test management": "screen",
            "job search and applications": "job_search_and_applications",
            "job_search_and_applications": "job_search_and_applications",
            # Claude
            "claude api and console": "claude_api",
            "claude-api-and-console": "claude_api",
            "claude security": "security",
            "claude for education": "education",
            "amazon bedrock": "amazon_bedrock",
            "amazon-bedrock": "amazon_bedrock",
            # Visa
            "lost or stolen cards": "lost_stolen_cards",
            "lost-or-stolen-cards": "lost_stolen_cards",
            "credit cards": "credit_cards",
            "credit-cards": "credit_cards",
            "consumer support": "consumer_support",
            "consumer-support": "consumer_support",
            "dispute resolution": "dispute_resolution",
            "dispute-resolution": "dispute_resolution",
            "fraud-protection": "fraud_protection",
            "fraud protection": "fraud_protection",
            "data security": "data_security",
            "data-security": "data_security",
            "general support": "general_support",
            "general-support": "general_support",
            "travel support": "travel_support",
            "travel-support": "travel_support",
            # Generic
            "faq": "faq",
            "general": "general",
        }

        lowered = raw.strip().lower()

        # Direct synonym match
        if lowered in _SYNONYMS:
            return _SYNONYMS[lowered]

        # Already clean snake_case — return as-is
        if re.match(r'^[a-z][a-z0-9_]*$', lowered):
            return lowered

        # Fallback: convert to snake_case
        # Replace hyphens, spaces, commas, and other separators with underscores
        cleaned = re.sub(r'[^a-z0-9]+', '_', lowered)
        # Strip leading/trailing underscores
        cleaned = cleaned.strip('_')
        # Collapse multiple underscores
        cleaned = re.sub(r'_+', '_', cleaned)

        return cleaned

