"""MCTS-based step-level credit assignment for reasoning trajectories."""

import argparse
from dataclasses import dataclass, field
from typing import List, Optional
import math


@dataclass
class ReasoningNode:
    step_text: str
    visits: int = 0
    value_sum: float = 0.0
    children: List["ReasoningNode"] = field(default_factory=list)

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def uct_score(self, parent_visits: int, c_puct: float = 1.414) -> float:
        if self.visits == 0:
            return float("inf")
        return self.q_value + c_puct * math.sqrt(math.log(parent_visits) / self.visits)


def main() -> None:
    parser = argparse.ArgumentParser(description="MetaCritic MCTS PRM Step Labeler")
    parser.add_argument("--config", type=str, default="configs/mcts_prm.yaml")
    args = parser.parse_args()
    root = ReasoningNode(step_text="<root>")
    print(f"Initialized MCTS PRM tree from {args.config} (root q={root.q_value:.3f})")


if __name__ == "__main__":
    main()
