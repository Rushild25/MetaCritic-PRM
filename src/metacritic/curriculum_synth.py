"""Adversarial curriculum filtering targeting the frontier pass@k band."""

from typing import List, Dict, Any


def filter_frontier_tasks(
    tasks: List[Dict[str, Any]],
    low: float = 0.15,
    high: float = 0.75,
) -> List[Dict[str, Any]]:
    """Retain tasks with highest GRPO learning signal (neither trivial nor impossible)."""
    return [t for t in tasks if low <= t.get("pass_at_k", 0.0) <= high]
