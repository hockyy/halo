from itertools import combinations

import pytest
import torch

from kairos.pairs import eligible_pairs
from kairos.pairwise import pair_prompt
from kairos.rank_eval import Scorer
from kairos.rank_metrics import opponent_means, pick4


def moment(i):
    return {"start": i, "language": "en", "nuance_text": f"line {i}", "laughs": i}


def test_pair_membership_and_exact_prompt():
    rows = [moment(i) for i in (20, 15, 12, 8, 7, 6, 5)]
    pairs = {(a["start"], b["start"]): kind for a, b, kind in eligible_pairs(rows)}
    assert pairs[20, 15] == "rival" and pairs[12, 6] == "clear"
    assert (12, 8) not in pairs and (8, 7) not in pairs
    assert pair_prompt(rows[0], rows[1]) == (
        "Here are 2 moments from the same live stream. For each moment you get what was said and heard "
        "(sounds in brackets, (loud) for a line said much louder, S1/S2 for different speakers). "
        "The stream's live chat laughed much harder at one of these two moments. Which one?\n"
        "\nMoment A:\nLanguage: en\nline 20\n\nMoment B:\nLanguage: en\nline 15\n\nAnswer with the letter only."
    )


def test_round_robin_cancels_slot_bias_and_uses_both_orders():
    moments = [moment(i) for i in range(16)]
    scorer = object.__new__(Scorer)
    scorer.kind = "pairwise"
    expected = [pair_prompt(moments[a], moments[b]) for i, j in combinations(range(16), 2)
                for a, b in ((i, j), (j, i))]

    def logits(prompts, symbols):
        assert prompts == expected and symbols == "AB"
        return torch.tensor([[3.0, 1.0]] * 240), {"prompts": len(prompts)}

    scorer.answer_logits = logits
    scores, diagnostics = scorer.stream(moments, "test", 0)
    assert diagnostics["prompts"] == 240 and scores == [0.5] * 16
    # For every (i, j), i has P(A)=0.8 in forward order and P(B)=0.5 in reverse order.
    scorer.answer_logits = lambda *_: (torch.log(torch.tensor([[.8, .2], [.5, .5]] * 120)), {})
    scores, diagnostics = scorer.stream(moments, "test", 0)
    assert scores[0] == pytest.approx(.65) and scores[-1] == pytest.approx(.35)
    assert diagnostics["pairwise_win_probabilities"][5][10] == pytest.approx(.65)


def test_quartets_use_only_their_six_pairs_and_split_ties():
    matrix = [[.5] * 16 for _ in range(16)]
    for j in range(1, 4):
        matrix[0][j], matrix[j][0] = .9, .1
    for j in range(4, 16):
        matrix[0][j], matrix[j][0] = 0.0, 1.0
    scores = opponent_means(matrix, range(16))
    assert scores[0] < scores[1]
    run = {"summary": {"scorer": "pairwise"}, "streams": {"v": {
        "starts": list(range(16)), "scores": scores, "pairwise_win_probabilities": matrix}}}
    items = [{"video": "v", "id": str(i), "answer": "A", "candidates": [{"start": j} for j in inds]}
             for i, inds in enumerate(((0, 1, 2, 3), (4, 5, 6, 7)))]
    assert pick4(run, items) == {"0": 1.0, "1": .25}
