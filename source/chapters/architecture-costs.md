<a id="connect-architecture-to-data-memory-and-deployment"></a>
# Connect architecture to data, memory and deployment

A model accepts a whole manual. Can its last position read the serial number on the first page? The input length alone cannot tell you.

> **Principle.** Trace the path from the evidence to the answer. Count what the implementation keeps along that path.
>
> **Use it when** comparing two designs for the same job. **It misleads when** you count only the operations a clever implementation could skip.

<a id="three-bounded-experiments-that-return-you-to-the-small-projects"></a>
## Count the steps back

Number 32 positions from 0 through 31. A window of eight includes the reader. Position 31 can read 24 through 31. A second layer can read what position 24 picked up from position 17. Each layer buys at most seven more steps back.

<a id="experiment-one-checks-routing-and-memory-arithmetic"></a>
### Check the arithmetic

From the companion directory run `python examples/architecture_lab/inspect_designs.py`. This is a calculator. It checks the weighted sum from {{ch:architectures}} and the storage examples below. It loads no weights.

<a id="experiment-two-compares-local-and-distant-dependencies"></a>
<a id="distance-experiment"></a>
## Move the clue

Put a single digit, 0 or 1, among random capital letters. End with a question mark. Ask the byte transformer to predict the digit after that mark. Score only that prediction.

```bash
cd examples/local-attention
python recall.py --out recall
```

The transformer has one block. Train it twice per seed with identical starting weights and batches. Change only the mask. Both see 120 batches of 32 strings with a mixture of distances. At validation the clue is either four or 24 places back. Each distance gets 256 strings, half for each digit. Near and far report the fraction right. Loss also tells you how much probability went to the answer.

{{receipt:local-attention}}

The near case matters. It shows the short-window model learned the job when the clue was available. At distance 24 neither digit is visible, and the other letters tell you nothing about it. A second block would still fall short. This script builds a square mask either way. We made no saving claim about memory or time.

<a id="choose-data-that-tests-the-architectural-claim"></a>
## Choose data that tests the architectural claim

| Design question | Appropriate training or test evidence | What a misleading test misses |
|---|---|---|
| Does local mixing suffice? | Examples with controlled dependency distances, plus representative real sequences | Short examples never exercise distant information |
| Does recurrent state retain useful details? | Recall among distractors, multiple associations and changing sequence lengths | One repeated pattern can fit in a simple summary |
| Does sparse attention select the right history? | Evidence placed at varying positions, including competing plausible evidence | A single obvious retrieval key is too easy |
| Does MoE capacity help? | Balanced domain mixtures, held-out sources, routing and per-domain metrics | Global loss can hide unused experts and domain regressions |
| Does a vision bridge learn grounding? | Aligned images and questions, with image swaps and text-only controls | Answers may come from textual shortcuts |
| Does audio input carry the answer? | Aligned recordings and transcripts or descriptions, split by speaker/source as appropriate | Recording duplicates and caption leakage inflate results |
| Does distillation transfer useful behavior? | Teacher-generated examples with checks, then independent test tasks | Student similarity to the teacher is not correctness |
| Does interactive reinforcement learning improve actions? | Safe environments, observable outcomes, robust verifiers and failure penalties | An exploitable reward can improve while task success worsens |


<a id="pretraining-and-later-objectives"></a>
<a id="a-configuration-field-is-not-the-entire-implementation"></a>
## A configuration field is only a lead

**Multi-token prediction** (MTP) teaches a model to predict beyond the next token. **Speculative decoding** lets a smaller drafter propose several tokens for the main model to check. One is a training objective. The other is a way to generate. To estimate the payoff you need to know how often proposals survive and how much work checking them takes [A04](#source-a04), [A15](#source-a15).

Take the [local and global design](#mimo-v2-6-as-a-local-and-global-attention-design) inspected in October 2026. Three things turn up when you follow the code.

- Can I train it? The released gate rejects training mode on its `noaux_tc` path. Another trainer may exist. This path will not do [A02](#source-a02).
- How many tokens can it draft? The main file has an MTP count. A separate `dflash/config.json` describes five layers and an eight-position block. You still need to check which drafter your server loads [A15](#source-a15).
- How many bytes? The same configuration says `quant_method=fp8` and `store_dtype=mxfp4` and lists exceptions. Check storage and arithmetic separately [A14](#source-a14).

<a id="separate-three-kinds-of-sparsity-and-compression"></a>
<a id="compute-weight-memory-before-discussing-a-gpu"></a>
## Count stored weights

An expert router skips some networks. A local mask skips some connections. Pruning removes weights or sets them to zero. A zero in a dense array still occupies its place. Check the pattern your multiplication routine can exploit [A23](#source-a23).

At an ideal four bits each, 310 billion resident parameters take 155 decimal GB. Selecting only a few experts for one token does not shrink that file. For training state see {{ch:memory-and-compute}}. For a measured conversion see {{ch:shipping}}.

<a id="the-cache-can-become-a-second-large-model-sized-allocation"></a>
## Add the history layer by layer

Start with the [KV cache](#kv-caching-reuse-computation-without-changing-the-answer). For one sequence of T tokens, assume two bytes per number, 192 numbers per key and 128 per value. Nine global layers keep four key/value heads. Another 39 keep eight heads and roll off everything beyond 128 positions [A14](#source-a14).

```text
global bytes = T × 9 × 4 × (192 + 128) × 2
local bytes  = min(T, 128) × 39 × 8 × (192 + 128) × 2
```

At 131,072 tokens the sum is about 2.84 GiB. At 1,048,576 it is 22.52 GiB. Only the global term grew. A runtime that keeps the whole history and masks it later breaks our assumption. Measure before you promise a second user a seat.

<a id="cpu-and-gpu-inference-have-different-bottlenecks"></a>
<a id="apply-the-systems-questions-to-each-family"></a>
## Price one request

If a device must read 6 GB per step and sustains 600 GB per second, the reads alone take at least 0.01 second. A batch may reuse those weights. Time the first answer separately from later tokens. Record input length, output length, simultaneous users and precision on each CPU or GPU you try.

<a id="distributed-memory-introduces-communication"></a>
### What if the weights live elsewhere?

Copies on different devices can read different examples in parallel. Each copy still has to fit. Splitting weights across devices lets you store more, at the price of moving intermediate results or gathering weights. When experts live on different cards, even the route a token takes affects traffic [A24](#source-a24), [A25](#source-a25).

<a id="experiment-three-compares-direct-attention-with-compressed-state"></a>
## Try it

1. Predict how many eight-position layers would first let the question reach the distant digit. Draw the left edge after each layer.
2. A speech recognizer summarizes each second in one fixed vector. Predict what happens to the vector count if you double recording time. Compare with keeping just one running state.

<a id="a-final-checklist-for-unfamiliar-architectures"></a>
## Checkpoint

You can separate input length, reachable evidence and allocated memory. For a new model you can name a test that would expose the difference.
