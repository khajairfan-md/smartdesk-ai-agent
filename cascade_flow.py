"""
CascadeFlow - Multi-step AI reasoning pipeline
Each step cascades its output as context to the next step.
Steps: Classify → Retrieve → Draft → Validate → Refine
"""

import asyncio
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import anthropic
import os


@dataclass
class CascadeStep:
    name: str
    description: str
    prompt_template: str
    output_key: str
    transform: Optional[Callable] = None
    condition: Optional[Callable] = None  # Only run if condition(context) is True


@dataclass
class CascadeContext:
    query: str
    session_id: str
    user_context: Dict[str, Any]
    steps_output: Dict[str, Any] = field(default_factory=dict)
    execution_log: List[Dict] = field(default_factory=list)
    start_time: float = field(default_factory=lambda: datetime.utcnow().timestamp())


class CascadeFlow:
    """
    Orchestrates a pipeline of AI reasoning steps where each step
    feeds its output into the next, building richer context progressively.
    """

    def __init__(self):
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
        self.model = "claude-sonnet-4-20250514"
        self.steps: List[CascadeStep] = self._define_steps()

    def _define_steps(self) -> List[CascadeStep]:
        return [
            CascadeStep(
                name="classify",
                description="Classify the user intent and extract key entities",
                output_key="classification",
                prompt_template="""You are an intent classifier for a customer support system.

Analyze this user message and return JSON with exactly these fields:
- category: one of [billing, technical, account, returns, shipping, general]
- subcategory: more specific topic
- sentiment: one of [positive, neutral, frustrated, angry, urgent]
- urgency: one of [low, medium, high, critical]
- entities: list of key entities (product names, order IDs, dates, etc.)
- confidence: float 0-1

User message: "{query}"

Return ONLY valid JSON, no markdown."""
            ),

            CascadeStep(
                name="retrieve_context",
                description="Retrieve relevant knowledge base articles and past similar cases",
                output_key="retrieved_context",
                prompt_template="""You are a knowledge base retrieval system.

Based on this support query and its classification, generate the most relevant 
knowledge base content to help resolve this issue.

Query: "{query}"
Classification: {classification}
User context: {user_context}

Generate a structured knowledge response with:
- relevant_policies: 2-3 relevant company policies
- solution_steps: concrete troubleshooting steps  
- escalation_path: when to escalate and to whom
- similar_resolutions: 2 examples of how similar issues were resolved

Return as JSON."""
            ),

            CascadeStep(
                name="draft_response",
                description="Draft an initial response using classification and retrieved context",
                output_key="draft",
                prompt_template="""You are a senior customer support specialist.

Draft a helpful, empathetic response to this customer.

Original query: "{query}"
Customer sentiment: {classification[sentiment]}
Urgency: {classification[urgency]}
Category: {classification[category]}
Retrieved knowledge: {retrieved_context}
Hindsight guidance: {hindsight_guidance}

Write a response that:
1. Acknowledges the customer's situation with appropriate empathy
2. Provides clear, actionable steps
3. Sets realistic expectations
4. Offers follow-up if needed

Keep it concise (150-250 words). Do not use markdown in the response."""
            ),

            CascadeStep(
                name="validate",
                description="Validate the draft for accuracy, tone, and completeness",
                output_key="validation",
                condition=lambda ctx: ctx.steps_output.get("classification", {}).get("urgency") in ["high", "critical"],
                prompt_template="""You are a quality assurance specialist for customer support.

Review this draft response for a {classification[urgency]} urgency case.

Draft: "{draft}"
Original query: "{query}"
Customer sentiment: {classification[sentiment]}

Evaluate and return JSON:
- is_accurate: bool
- tone_appropriate: bool  
- missing_elements: list of any missing important elements
- suggested_improvements: specific suggestions
- confidence_score: float 0-1
- approve: bool"""
            ),

            CascadeStep(
                name="refine",
                description="Refine the response based on validation feedback",
                output_key="final_response",
                condition=lambda ctx: "validation" in ctx.steps_output and not ctx.steps_output["validation"].get("approve", True),
                prompt_template="""You are refining a customer support response based on QA feedback.

Original draft: "{draft}"
QA feedback: {validation}
Original query: "{query}"

Produce an improved version addressing all QA concerns.
Keep it natural, empathetic, and actionable. No markdown."""
            ),
        ]

    def get_step_definitions(self) -> List[Dict]:
        return [
            {
                "name": s.name,
                "description": s.description,
                "output_key": s.output_key,
                "has_condition": s.condition is not None
            }
            for s in self.steps
        ]

    def _format_prompt(self, template: str, context: CascadeContext) -> str:
        """Format a prompt template with current cascade context"""
        variables = {
            "query": context.query,
            "user_context": context.user_context,
            **context.steps_output
        }

        # Handle nested key access like {classification[sentiment]}
        import re
        def replace_nested(match):
            key = match.group(1)
            subkey = match.group(2)
            val = variables.get(key, {})
            if isinstance(val, dict):
                return str(val.get(subkey, ""))
            return ""

        result = re.sub(r'\{(\w+)\[(\w+)\]\}', replace_nested, template)

        # Handle simple keys
        for key, val in variables.items():
            placeholder = "{" + key + "}"
            if placeholder in result:
                result = result.replace(placeholder, json_safe_str(val))

        return result

    async def _call_llm(self, prompt: str, expect_json: bool = False) -> Any:
        """Call Claude with the given prompt"""
        import json

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )

        text = response.content[0].text.strip()

        if expect_json:
            try:
                # Strip markdown code blocks if present
                if text.startswith("```"):
                    text = text.split("```")[1]
                    if text.startswith("json"):
                        text = text[4:]
                return json.loads(text.strip())
            except Exception:
                return {"raw": text, "parse_error": True}

        return text

    async def run(self, query: str, session_id: str, user_context: Dict, hindsight_guidance: str = "") -> Dict:
        """Execute the full CascadeFlow pipeline"""
        import time

        context = CascadeContext(
            query=query,
            session_id=session_id,
            user_context=user_context
        )
        context.steps_output["hindsight_guidance"] = hindsight_guidance

        for step in self.steps:
            step_start = time.time()

            # Check condition
            if step.condition and not step.condition(context):
                context.execution_log.append({
                    "step": step.name,
                    "status": "skipped",
                    "reason": "condition not met",
                    "duration_ms": 0
                })
                continue

            try:
                prompt = self._format_prompt(step.prompt_template, context)
                expect_json = step.output_key in ["classification", "retrieved_context", "validation"]

                result = await self._call_llm(prompt, expect_json=expect_json)

                if step.transform:
                    result = step.transform(result)

                context.steps_output[step.output_key] = result

                duration = round((time.time() - step_start) * 1000)
                context.execution_log.append({
                    "step": step.name,
                    "status": "success",
                    "duration_ms": duration,
                    "output_preview": str(result)[:200]
                })

            except Exception as e:
                context.execution_log.append({
                    "step": step.name,
                    "status": "error",
                    "error": str(e),
                    "duration_ms": round((time.time() - step_start) * 1000)
                })

        # Determine final response
        final = (
            context.steps_output.get("final_response") or
            context.steps_output.get("draft") or
            "I'm sorry, I wasn't able to process your request. Please contact support directly."
        )

        classification = context.steps_output.get("classification", {})
        if isinstance(classification, dict) and classification.get("parse_error"):
            classification = {"category": "general", "sentiment": "neutral", "urgency": "low", "confidence": 0.5}

        return {
            "final_response": final,
            "classification": classification,
            "cascade_steps": context.execution_log,
            "total_duration_ms": round((time.time() - context.start_time) * 1000)
        }


def json_safe_str(val: Any) -> str:
    import json
    if isinstance(val, (dict, list)):
        return json.dumps(val)
    return str(val)
