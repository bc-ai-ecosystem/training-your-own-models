"""The three-position attention sum from the chapter, one line at a time, then PyTorch's version.

    python examples/tiny-transformer/attention_by_hand.py
"""
import numpy as np

QUERIES = np.array([[1, 0], [0, 1], [1, 1]], float)   # what each position looks for
KEYS = np.array([[1, 0], [0, 1], [1, 1]], float)      # what each position offers for matching
VALUES = np.array([[2, 0], [0, 4], [6, 6]], float)    # what is handed over


def softmax(scores):
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    return weights / weights.sum(-1, keepdims=True)


def attention(q, k, v, causal=True):
    scores = q @ k.T / np.sqrt(k.shape[-1])
    if causal:   # a reader (row) may not look at a later source (column)
        scores = np.where(np.tril(np.ones_like(scores)) > 0, scores, -np.inf)
    weights = softmax(scores)
    return scores, weights, weights @ v


def main():
    np.set_printoptions(precision=4, suppress=True)
    scores, weights, output = attention(QUERIES, KEYS, VALUES)
    print("scores after scaling and masking\n", scores)
    print("weights: each row sums to 1\n", weights)
    print("output: weights times values\n", output)
    try:
        import torch
    except ImportError:
        return
    q, k, v = [torch.tensor(x)[None] for x in (QUERIES, KEYS, VALUES)]
    theirs = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)[0].numpy()
    print("largest difference from PyTorch:", np.abs(output - theirs).max())
    spread = np.random.default_rng(0).standard_normal((2, 10_000, 256))
    dots = (spread[0] * spread[1]).sum(-1)
    print(f"dot products of random width-256 vectors: standard deviation {dots.std():.1f}; "
          f"after dividing by sqrt(256): {dots.std() / 16:.2f}")


if __name__ == "__main__":
    main()
