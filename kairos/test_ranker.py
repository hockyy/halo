"""CPU regressions for the 16-moment design, tied rankings, fold coverage and channel estimands."""

import itertools
import json
import math
import statistics
import sys
from collections import Counter

import pytest

from kairos.rank_input import balanced_groups, reward_turns
from kairos.rank_metrics import clear_pairs, clustered, ndcg, per_stream, pick4
from kairos.rank_metrics import main as metrics_main
from kairos.rank_selection import registered_gate
from kairos.rotation_metrics import rotation_scores, rotation_summary


def test_all_affine_quads_and_slots():
    for video, seed in (("one", 0), ("two", 2)):
        groups = balanced_groups(video, seed)
        assert len(groups) == 80
        appearances = Counter(tuple(sorted(pair)) for line in groups[::4] for pair in itertools.combinations(line, 2))
        assert appearances == dict.fromkeys(itertools.combinations(range(16), 2), 1)
        for slot in range(4):
            assert Counter(group[slot] for group in groups) == dict.fromkeys(range(16), 5)


def test_model_input_ignores_labels_and_channel():
    moment = {"nuance_text": "Hello.", "language": "en", "channel": "example", "laughs": 17}
    assert reward_turns(moment | {"laughs": 0, "channel": "new"}) == [
        {"role": "user", "content": "How much did the audience laugh during this 90-second moment?\nLanguage: en\nHello."},
        {"role": "assistant", "content": "Scored."},
    ]


def test_ties_crossing_cutoff_and_tied_quartet():
    scores, gains = [1.0] * 16, list(range(16))
    for k in (3, 5):
        discounts = [1 / math.log2(i + 2) for i in range(k)]
        expected = 7.5 * sum(discounts) / sum(d * (15 - i) for i, d in enumerate(discounts))
        assert ndcg(scores, gains, k) == pytest.approx(expected)
        assert ndcg(scores, gains[::-1], k) == pytest.approx(expected)
    right, total = clear_pairs(scores, gains)
    assert right == 0.5 * total
    run = {"streams": {"x": {"starts": list(range(16)), "scores": scores, "laughs": gains}}}
    picks = pick4(run, [{"video": "x", "id": "1", "answer": "D", "candidates": [{"start": i} for i in range(4)]}])
    assert picks == {"1": 0.25}
    with pytest.raises(ValueError, match="coverage"):
        per_stream(run, {"different": {}})
    run["streams"]["x"]["starts"][-1] = 0
    with pytest.raises(ValueError, match="16 distinct"):
        per_stream(run)


def test_unequal_channel_sizes_and_paired_bootstrap():
    values = {"a1": 1.0, "a2": 1.0, "a3": 1.0, "a4": 1.0, "b": 0.0}
    channels = {k: k[0] for k in values}
    stats = clustered(values, channels)
    assert stats["channel_bootstrap"][0] == 0.8
    assert stats["channel_macro"][0] == 0.5
    assert stats["sqrt_channel"][0] == round(2 / 3, 4)
    assert all(ci == [0, 0, 0, 2] for ci in clustered(values, channels, values).values())


def test_quartet_metrics_distinguish_items_streams_and_channels(tmp_path, monkeypatch):
    videos = {"a1": ("a", 4, "D"), "a2": ("a", 1, "A"), "b1": ("b", 1, "A")}
    streams = {v: {"channel": ch, "starts": list(range(16)), "laughs": list(range(16))}
               for v, (ch, _, _) in videos.items()}
    items = [{"id": f"{video}-{i}", "video": video, "answer": answer,
              "candidates": [{"start": j} for j in range(4)]}
             for video, (_, count, answer) in videos.items() for i in range(count)]
    item_file = tmp_path / "items.jsonl"
    item_file.write_text("\n".join(json.dumps(row) for row in items))
    paths = []
    for name, order in (("base", range(16)), ("adapter", reversed(range(16)))):
        scores = list(order)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"streams": {v: dict(s, scores=scores) for v, s in streams.items()}}))
        paths.append(str(path))
    out = tmp_path / "metrics.json"
    monkeypatch.setattr(sys, "argv", ["rank_metrics", "--scout", *paths, "--items", str(item_file), "--out", str(out)])
    metrics_main()
    runs = json.loads(out.read_text())["runs"]
    assert runs["base"]["pick4"][0] == 0.6667
    assert runs["base"]["pick4_by_stream"][0] == 0.3333
    assert runs["base"]["channel_macro"]["pick4_by_stream"][0] == 0.25
    delta = runs["adapter"]["diff_vs_ref"]
    assert delta["pick4"][0] == -0.3333
    assert delta["pick4_by_stream"][0] == 0.3333
    assert delta["channel_macro"]["pick4_by_stream"][0] == 0.5


def test_gate_counts_wins_independently_and_uses_unrounded_thresholds():
    diff = {}
    for name, wins in (("base", {0, 1, 2, 3}), ("r1", {3, 4, 5, 6})):
        diff[name] = {"pairs": {"sqrt": 0.030, "stream": 0.00001, "macro": 0.00001},
                      "ndcg3": {"sqrt": -0.025 if name == "base" else -1}, "wins": len(wins),
                      "by_channel": {i: {"right_delta": 1 if i in wins else -1} for i in range(7)}}
    _, _, passed, common = registered_gate(diff, "base")
    assert passed and common == 1
    diff["r1"]["pairs"]["sqrt"] = 0.0299999
    assert not registered_gate(diff, "base")[2]


def test_rotation_capture_preserves_order_and_cancels_slot_bias():
    groups = balanced_groups("test", 0)
    logits = [[moment + (0, 2, 15, 31)[slot] + i for slot, moment in enumerate(g)]
              for i, g in enumerate(groups)]
    single, balanced = rotation_scores(groups, logits)
    reference = rotation_scores(groups, groups)[1]
    assert balanced == reference
    assert any(row != balanced for row in single)
    assert [statistics.mean(vals) for vals in zip(*single, strict=True)] == pytest.approx(balanced)


def test_rotation_spread_and_intervals_keep_the_channels_paired():
    channels = {"a": "x", "b": "x", "c": "y"}
    rows = [{key: {"a": r / 10, "b": r / 10, "c": 0.0} for key in ("pairs", "ndcg3", "pick4", "items")}
            for r in range(4)]
    stats = rotation_summary(rows, channels, channels)
    assert stats["mean"]["macro_pairs"] == [0.075, 0.0, 0.15, 2]
    assert stats["mean"]["stream_pairs"][0] == 0.1
    assert stats["spread"]["macro_pairs"]["max"] == pytest.approx(0.15)
    assert stats["spread"]["macro_pairs"]["sample_sd"] == pytest.approx(statistics.stdev([0, .05, .1, .15]))
