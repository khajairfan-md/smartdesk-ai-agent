"""
SupportAgent - Core agent orchestrating CascadeFlow + Hindsight
"""

from typing import Any, Dict, List
from cascade_flow import CascadeFlow
from hindsight import HindsightEngine


CATEGORY_ACTIONS = {
    "billing": [
        "Review your invoice at billing.example.com",
        "Contact billing@example.com for disputes",
        "Request a payment plan via chat"
    ],
    "technical": [
        "Check our status page at status.example.com",
        "Run diagnostics from your account dashboard",
        "Schedule a call with a technical specialist"
    ],
    "account": [
        "Visit account.example.com to manage settings",
        "Reset credentials via email verification",
        "Enable two-factor authentication"
    ],
    "returns": [
        "Initiate return at returns.example.com",
        "Print prepaid shipping label from your orders page",
        "Track your refund status (3-5 business days)"
    ],
    "shipping": [
        "Track your order at tracking.example.com",
        "Contact your local carrier with tracking number",
        "Request redelivery or pickup point change"
    ],
    "general": [
        "Visit our help center at help.example.com",
        "Join our community forum for peer support",
        "Schedule a callback from our support team"
    ]
}


class SupportAgent:
    def __init__(self, cascade: CascadeFlow, hindsight: HindsightEngine):
        self.cascade = cascade
        self.hindsight = hindsight

    async def process(
        self,
        session_id: str,
        message_id: str,
        user_message: str,
        user_context: Dict[str, Any]
    ) -> Dict:
        # Step 1: Quick pre-classify for hindsight retrieval
        rough_category = self._quick_classify(user_message)

        # Step 2: Get Hindsight guidance from past interactions
        guidance = self.hindsight.retrieve_guidance(user_message, rough_category)
        hindsight_applied = "No hindsight" not in guidance

        # Step 3: Run full CascadeFlow pipeline
        result = await self.cascade.run(
            query=user_message,
            session_id=session_id,
            user_context=user_context,
            hindsight_guidance=guidance
        )

        classification = result.get("classification", {})
        if not isinstance(classification, dict):
            classification = {}

        category = classification.get("category", rough_category)
        confidence = float(classification.get("confidence", 0.75))
        urgency = classification.get("urgency", "medium")

        # Step 4: Get suggested actions for this category
        suggested_actions = CATEGORY_ACTIONS.get(category, CATEGORY_ACTIONS["general"])

        # If urgent, prepend escalation option
        if urgency in ["high", "critical"]:
            suggested_actions = ["⚡ Request immediate escalation to senior agent"] + suggested_actions[:2]

        return {
            "response": result["final_response"],
            "confidence": confidence,
            "cascade_steps": result["cascade_steps"],
            "category": category,
            "urgency": urgency,
            "sentiment": classification.get("sentiment", "neutral"),
            "suggested_actions": suggested_actions,
            "hindsight_applied": hindsight_applied,
            "total_duration_ms": result.get("total_duration_ms", 0)
        }

    def _quick_classify(self, message: str) -> str:
        """Fast keyword-based pre-classification for hindsight lookup"""
        message_lower = message.lower()
        keywords = {
            "billing": ["bill", "invoice", "charge", "payment", "refund", "price", "cost", "subscription", "cancel"],
            "technical": ["error", "bug", "crash", "not working", "broken", "issue", "problem", "fix", "down", "slow"],
            "account": ["password", "login", "access", "account", "email", "username", "locked", "2fa", "sign in"],
            "returns": ["return", "refund", "exchange", "broken", "damaged", "wrong item", "send back"],
            "shipping": ["shipping", "delivery", "tracking", "order", "package", "arrived", "lost", "delayed"],
        }
        scores = {cat: 0 for cat in keywords}
        for cat, words in keywords.items():
            for word in words:
                if word in message_lower:
                    scores[cat] += 1

        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "general"
