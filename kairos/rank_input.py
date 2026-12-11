"""The exact conversation shared by Halo reward training and pointwise scoring."""

import random

REWARD_INSTRUCTION = "How much did the audience laugh during this 90-second moment?"
ARMS = {"a": 3e-5, "b": 1e-4, "c": 3e-4, "d": 3e-5}
MODELS = {
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}


def moment_text(moment: dict) -> str:
    return f"Language: {moment['language']}\n{moment['nuance_text']}"


def reward_turns(moment: dict) -> list[dict]:
    return [
        {"role": "user", "content": f"{REWARD_INSTRUCTION}\n{moment_text(moment)}"},
        {"role": "assistant", "content": "Scored."},
    ]


def balanced_groups(video: str, seed: int) -> list[tuple[int, ...]]:
    """The 20 lines of AG(2,4), each presented in all four cyclic positions."""
    # GF(4) is GF(2)[x]/(x²+x+1). Addition is XOR; rows below multiply by each slope.
    product = ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2))
    points = list(range(16))
    random.Random(f"kairos-rank:{seed}:{video}").shuffle(points)
    lines = [tuple(points[4 * x + y] for y in range(4)) for x in range(4)]
    lines += [tuple(points[4 * x + (product[slope][x] ^ intercept)] for x in range(4))
              for slope in range(4) for intercept in range(4)]
    return [line[i:] + line[:i] for line in lines for i in range(4)]
