"""
HindsightEngine - Feedback-driven self-improvement loop
Stores interactions, collects feedback, and uses past successes
to guide future responses (retrieval-augmented hindsight).
"""

import json
import os
import time
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional


MEMORY_FILE = "hindsight_memory.json"


class HindsightEngine:
    """
    Implements the Hindsight pattern:
    1. After each interaction, store {query, response, category, confidence}
    2. Collect human feedback (ratings)
    3. On future queries, retrieve top-rated similar past interactions
    4. Inject those as guidance into the CascadeFlow context
    
    This creates a continuous improvement flywheel without retraining.
    """

    def __init__(self):
        self.memory: Dict[str, Any] = self._load_memory()

    def _load_memory(self) -> Dict:
        if os.path.exists(MEMORY_FILE):
            try:
                with open(MEMORY_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "interactions": {},
            "feedback": {},
            "sessions": defaultdict(list),
            "stats": {
                "total_interactions": 0,
                "total_feedback": 0,
                "avg_rating": 0.0,
                "category_counts": {},
                "top_categories": []
            }
        }

    def _save_memory(self):
        with open(MEMORY_FILE, "w") as f:
            json.dump(self.memory, f, indent=2)

    # ── Storage ───────────────────────────────────────────────────────────────

    async def store_interaction(
        self,
        session_id: str,
        message_id: str,
        query: str,
        response: str,
        category: str,
        confidence: float
    ):
        """Store a completed interaction for future hindsight retrieval"""
        self.memory["interactions"][message_id] = {
            "message_id": message_id,
            "session_id": session_id,
            "query": query,
            "response": response,
            "category": category,
            "confidence": confidence,
            "rating": None,
            "timestamp": datetime.utcnow().isoformat()
        }

        # Track session history
        if "sessions" not in self.memory:
            self.memory["sessions"] = defaultdict(list)
        if session_id not in self.memory["sessions"]:
            self.memory["sessions"][session_id] = []
        self.memory["sessions"][session_id].append(message_id)

        # Update stats
        self.memory["stats"]["total_interactions"] = len(self.memory["interactions"])
        cats = self.memory["stats"].setdefault("category_counts", {})
        cats[category] = cats.get(category, 0) + 1

        self._save_memory()

    async def record_feedback(
        self,
        session_id: str,
        message_id: str,
        rating: int,
        comment: str = ""
    ):
        """Record user feedback for an interaction"""
        if message_id in self.memory["interactions"]:
            self.memory["interactions"][message_id]["rating"] = rating
            self.memory["interactions"][message_id]["feedback_comment"] = comment

        self.memory["feedback"][message_id] = {
            "session_id": session_id,
            "rating": rating,
            "comment": comment,
            "timestamp": datetime.utcnow().isoformat()
        }

        self.memory["stats"]["total_feedback"] = len(self.memory["feedback"])

        # Recalculate avg rating
        ratings = [
            v["rating"]
            for v in self.memory["interactions"].values()
            if v.get("rating") is not None
        ]
        if ratings:
            self.memory["stats"]["avg_rating"] = round(sum(ratings) / len(ratings), 2)

        self._save_memory()

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve_guidance(self, query: str, category: str, top_k: int = 3) -> str:
        """
        Retrieve top-rated similar past interactions as hindsight guidance.
        Uses keyword overlap + category match + rating as relevance score.
        """
        query_words = set(query.lower().split())
        candidates = []

        for interaction in self.memory["interactions"].values():
            rating = interaction.get("rating")
            if rating is None or rating < 4:
                continue  # Only use high-quality examples

            # Score: keyword overlap + category bonus
            past_words = set(interaction["query"].lower().split())
            overlap = len(query_words & past_words) / max(len(query_words), 1)
            cat_bonus = 0.3 if interaction["category"] == category else 0.0
            score = overlap + cat_bonus + (rating / 10.0)

            candidates.append((score, interaction))

        candidates.sort(key=lambda x: x[0], reverse=True)
        top = candidates[:top_k]

        if not top:
            return "No hindsight examples available yet. Respond based on best practices."

        guidance_parts = ["Based on past successful interactions:\n"]
        for i, (score, ex) in enumerate(top, 1):
            guidance_parts.append(
                f"Example {i} (rating {ex['rating']}/5):\n"
                f"  Query: {ex['query'][:120]}\n"
                f"  What worked: {ex['response'][:200]}...\n"
            )

        return "\n".join(guidance_parts)

    # ── Analytics ─────────────────────────────────────────────────────────────

    def get_memory_size(self) -> int:
        return len(self.memory.get("interactions", {}))

    def get_stats(self) -> Dict:
        stats = self.memory.get("stats", {})

        # Top categories
        cat_counts = stats.get("category_counts", {})
        top_cats = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)[:5]

        # Recent interactions
        interactions = list(self.memory.get("interactions", {}).values())
        interactions.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        recent = interactions[:5]

        # Rating distribution
        rating_dist = defaultdict(int)
        for v in interactions:
            r = v.get("rating")
            if r is not None:
                rating_dist[str(r)] += 1

        return {
            "total_interactions": stats.get("total_interactions", 0),
            "total_feedback": stats.get("total_feedback", 0),
            "avg_rating": stats.get("avg_rating", 0.0),
            "top_categories": [{"category": c, "count": n} for c, n in top_cats],
            "rating_distribution": dict(rating_dist),
            "recent_interactions": [
                {
                    "query": r["query"][:80],
                    "category": r["category"],
                    "rating": r.get("rating"),
                    "timestamp": r["timestamp"]
                }
                for r in recent
            ]
        }

    def get_session_history(self, session_id: str) -> List[Dict]:
        sessions = self.memory.get("sessions", {})
        message_ids = sessions.get(session_id, [])
        history = []
        for mid in message_ids:
            interaction = self.memory["interactions"].get(mid)
            if interaction:
                history.append({
                    "message_id": mid,
                    "query": interaction["query"],
                    "response": interaction["response"],
                    "category": interaction["category"],
                    "rating": interaction.get("rating"),
                    "timestamp": interaction["timestamp"]
                })
        return history
