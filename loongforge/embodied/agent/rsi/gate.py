# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Accept or roll back a candidate program by comparing it with the current best on the dev layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from loongforge.embodied.agent.rsi.attribute import VersionReport


@dataclass
class Decision:
    """Outcome of the gate."""

    accept: bool
    reason: str


SCORE_TOLERANCE = 0.02  # mean-score difference (scores are 0..1) treated as "the same result"


def decide(best: Optional[VersionReport], candidate: VersionReport) -> Decision:
    """Keep the candidate only when it is measurably better than the best, in this order of importance:

    1. more layouts succeed;
    2. as many succeed, with a higher mean score;
    3. the same result (score within ``SCORE_TOLERANCE``) with clearly less help from the model at run time
       (at least 10% and half a call per episode fewer): the program does more by itself;
    4. the same result and help, with clearly fewer refused motions (at least 20% and two fewer).

    A plain tie is rolled back. Otherwise, while every version scores the same
    (typically all zero), "best" would follow the latest rewrite with no
    evidence behind it and nothing would accumulate. A candidate that saves
    model calls but loses a layout or score is rolled back as well.

    Evaluations must be complete and cover the same unique layouts.
    Infrastructure failures require a retry, not promotion on a smaller subset.
    """
    if not candidate.valid:
        return Decision(False, "no layout of the candidate was judged (infrastructure failure)")
    if candidate.invalid_layouts:
        return Decision(False, "candidate evaluation is incomplete; retry before promotion")
    if best is None:
        return Decision(True, "first version, kept as the baseline")
    if best.invalid_layouts:
        return Decision(False, "baseline evaluation is incomplete; retry before comparison")
    best_layouts = [e.layout for e in best.episodes]
    candidate_layouts = [e.layout for e in candidate.episodes]
    if (
        len(set(best_layouts)) != len(best_layouts)
        or len(set(candidate_layouts)) != len(candidate_layouts)
        or set(best_layouts) != set(candidate_layouts)
    ):
        return Decision(False, "baseline and candidate must cover the same unique layouts")
    common = {e.layout for e in best.valid} & {e.layout for e in candidate.valid}
    if not common:
        return Decision(False, "candidate and best share no judged layout")
    best_eps = [e for e in best.valid if e.layout in common]
    cand_eps = [e for e in candidate.valid if e.layout in common]
    best_wins, cand_wins = sum(e.success for e in best_eps), sum(e.success for e in cand_eps)
    best_score = sum(e.score for e in best_eps) / len(common)
    cand_score = sum(e.score for e in cand_eps) / len(common)
    best_help = sum(e.help_calls for e in best_eps) / len(common)
    cand_help = sum(e.help_calls for e in cand_eps) / len(common)
    best_refused, cand_refused = sum(e.refused for e in best_eps), sum(e.refused for e in cand_eps)

    def side(wins: int, score: float, calls: float, refused: int) -> str:
        text = f"{wins}/{len(common)} success (score {score:.2f}"
        if best_help or cand_help:
            text += f", {calls:.1f} model calls per episode"
        if best_refused or cand_refused:
            text += f", {refused} refused moves"
        return text + ")"

    summary = (
        f"candidate {side(cand_wins, cand_score, cand_help, cand_refused)} "
        f"vs best {side(best_wins, best_score, best_help, best_refused)}"
    )
    if cand_wins > best_wins:
        return Decision(True, f"accepted, more layouts succeed: {summary}")
    if cand_wins < best_wins:
        return Decision(False, f"rolled back, fewer layouts succeed: {summary}")
    same_score = abs(cand_score - best_score) <= SCORE_TOLERANCE
    less_help = cand_help <= best_help - max(0.5, 0.1 * best_help)
    if less_help and (same_score or cand_score > best_score):
        return Decision(True, f"accepted, same result with less help from the model: {summary}")
    if cand_score > best_score + 1e-6 and (not same_score or cand_help <= best_help + 1e-6):
        return Decision(True, f"accepted, higher score: {summary}")
    if same_score and cand_help <= best_help + 1e-6 and cand_refused <= best_refused - max(2.0, 0.2 * best_refused):
        return Decision(True, f"accepted, same result with fewer refused moves: {summary}")
    return Decision(False, f"rolled back, not better: {summary}")
