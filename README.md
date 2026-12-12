# MetaCritic-PRM

**Automated Process Reward Modeling & Adversarial Curriculum Synthesizer**

`MetaCritic-PRM` provides step-level credit assignment via **Monte Carlo Tree Search (MCTS)** rollouts, temperature-scaled **Expected Calibration Error (ECE)** tuning, and an adversarial curriculum synthesizer that generates frontier-difficulty tasks from policy failure clusters.

## Core Components
- **`mcts_rollout.py`**: Estimates intermediate reasoning step values $Q(s_t, a_t)$ without human step-level annotations.
- **`prm_calibration.py`**: Applies temperature scaling and ensemble disagreement filtering to suppress false-positive reward hacking signals.
- **`curriculum_synth.py`**: Targets tasks in the policy's active learnable band ($15\% \le \text{pass@}k \le 75\%$).

## Quickstart

```bash
pip install -e .
python -m metacritic.mcts_rollout --config configs/mcts_prm.yaml
```
