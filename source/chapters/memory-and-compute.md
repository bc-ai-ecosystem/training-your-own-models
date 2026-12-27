<a id="the-real-memory-and-compute-budget"></a>
# The real memory and compute budget

You have a model you can run, and you want to know whether you can train it. The size of the download will not tell you. A model that answers questions in 2 GB can need 16 GB before it trains on its first word, and then run out of memory because you made the sentences longer.

Estimate two parts of the update with a pencil. Then measure a complete step to find the peak.

> **Principle.** Count all stored weights, including frozen ones. Add gradients and optimizer state for trainable parameters. Activations follow the *shape of the batch*: how many examples, how long, how wide, how deep. Fix the pile that is too big; shrinking the other one does nothing.
>
> **Use it when** you choose a model, a batch or a context length, or when a run dies with "out of memory". **It misleads when** you forget the third pile: temporary buffers, which belong to the code you happen to be running. Count first, then measure.

<a id="begin-with-quantities-rather-than-model-names"></a>
## Begin with bytes

A parameter is one stored number. What it costs depends on the format:

| Format | Bytes per number | One billion parameters |
|---|---:|---:|
| FP32 | 4 | 4 GB |
| FP16 or BF16 | 2 | 2 GB |
| 8-bit | about 1 | about 1 GB |
| 4-bit | about 0.5 | about 0.5 GB |

The last two rows are "about" because quantized formats also store scales, and usually leave some layers in a larger format.

Two units look alike. 1 GB is 1,000,000,000 bytes. 1 GiB is 2³⁰ = 1,073,741,824 bytes. So 4 GB is 3.73 GiB. Tools mix the names. In this book GB, MB and GiB, MiB mean exactly what they say.

<a id="full-training-needs-more-than-weights"></a>
<a id="count-memory-before-you-spend-time"></a>
## What training stores for every parameter

Running a model needs its weights. Training it with AdamW needs, for each trainable parameter:

- the **weight** itself
- its **gradient**
- two running averages that AdamW keeps, the **optimizer state**

In FP32 that is 4 + 4 + 8 = **16 bytes per trainable parameter**. One billion parameters: 16 GB, four times the size of the weights.

| Trainable parameters | Weights, FP32 | Weights, gradients and Adam state |
|---|---:|---:|
| 10 million | 0.04 GB | 0.16 GB |
| 100 million | 0.4 GB | 1.6 GB |
| 500 million | 2 GB | 8 GB |
| 1 billion | 4 GB | 16 GB |
| 3 billion | 12 GB | 48 GB |

![Bars of weights, gradients and Adam state for models from 100 million to 3 billion parameters, with a dashed line at 24 GB. The 3 billion bar is far above the line.](assets/memory-states.png)

This table explains most of the choices in this book. Half a billion need 8 GB of state in this recipe and one billion need 16 GB. On a 24 GB card the batch and work buffers still have to fit. Three billion do not fit this way, and a shorter context cannot help: the 48 GB are there before the first token arrives.

"Mixed precision" is not one number. Three common arrangements:

| What is stored | Bytes per trainable parameter |
|---|---:|
| BF16 weights and gradients, FP32 Adam state | 2 + 2 + 8 = 12 |
| FP32 weights and gradients, FP32 Adam state; only the calculations use BF16 | 4 + 4 + 8 = 16 |
| BF16 weights, FP32 gradients, an FP32 master copy, FP32 Adam state | 2 + 4 + 4 + 8 = 18 |

The 18 is often quoted as if it held for all mixed-precision training. It describes one recipe. [F04](#source-f04) In PyTorch, autocast changes the format of calculations and leaves the stored weights alone, which is the 16-byte row. [L17](#source-l17) To know your own number, print the `dtype` of one weight, its gradient, and its optimizer state.

`memory_budget.py` does the sums:

```bash
python examples/shared/memory_budget.py --parameters 1000000000
```

<a id="what-changes-when-most-parameters-are-frozen"></a>
### Frozen weights cost less

A **frozen** weight is used and never changed. It needs no gradient and no optimizer state, only its own 4 bytes, or 2, or half a byte if it is quantized.

Take one billion frozen BF16 weights and ten million trainable FP32 ones: 2 GB + 0.16 GB. The state fell from 16 GB to about 2.2.

The other pile hardly noticed. The batch still runs through the whole model, and to reach a trainable weight in an early layer, gradients still pass through the frozen layers above it. So a run that trains very little can still run out of memory, because of a long batch. {{Ch:adapters}} builds a method on this.

If only the last layer trains, there is a bigger saving: run the frozen part once over your data, store its outputs, and train on those. That works for as long as the frozen part, and everything done to its input, stays exactly the same.

<a id="the-largest-memory-knobs-are-often-ordinary-ones"></a>
<a id="sequence-length-can-dominate-the-surprise"></a>
## What the batch stores

To calculate gradients, the backward pass needs many of the numbers the forward pass produced. PyTorch keeps them until they have been used. You can count them by reading the model's code.

Take the transformer block from {{ch:sequence-models}}. Count in units of "one number per position per unit of width":

| Kept for the backward pass | Units |
|---|---:|
| Inputs of the two normalizations | 2 |
| Inputs of the two layers that follow them | 2 |
| Queries, keys, values | 3 |
| Output of attention | 1 |
| Inside the MLP, four times wider: before and after its curve | 8 |
| **Total per block** | **16** |

With batch B, context T, width D and L blocks, the activations in FP32 take about

```text
4 bytes × B × T × (16 × D × L + a little for the input and the scores)
```

Try it on a model of width 512 with 8 blocks. One position costs 4 × 16 × 512 × 8 = 262,144 bytes. One example of 1,024 positions costs 0.27 GB. This model has 25.9 million parameters, so all its training state takes 0.41 GB. **Two examples outweigh the model.** That is the surprise people meet when they make the context longer.

The count follows the shape for every kind of data. Doubling the side of an image makes four times as many positions. Doubling the length of a sound clip doubles its samples.

Two parts can break the simple rule:

- **Attention scores.** A plain implementation stores B × heads × T² numbers per block. PyTorch's attention function avoids it on most hardware, and can fall back to the plain way when a mask or a format is not supported. [F11](#source-f11)
- **Scores over a large vocabulary.** The head produces B × T × V numbers. One sequence of 2,048 tokens with a vocabulary of 151,936 gives 311 million scores, 1.24 GB in FP32, for one tensor. A small model with a large vocabulary can spend more here than in its blocks. For training, try chunked linear cross-entropy to avoid holding all logits. Check for fallback and profile which attention kernel actually ran. [U10](#source-u10) [U13](#source-u13)

<a id="the-peak-is-a-maximum-of-two-moments"></a>
### Estimate two moments in the update

Start with a steady update after Adam has created its state and you have cleared gradients to `None`.

- **As the backward pass begins**, all activations are there and no gradients yet: 12 bytes per parameter plus activations.
- **At the optimizer step**, the activations are gone and the gradients are complete: 16 bytes per parameter.

The worksheet takes the larger endpoint. During backward a large output head can allocate its gradient while most saved tensors are still live. AdamW can also allocate temporary buffers for list operations. Either can put the peak above the estimate. [U14](#source-u14)

Call `optimizer.zero_grad(set_to_none=True)` between updates. A step alone leaves gradients in place. During accumulation, budget for existing gradients alongside the next microbatch. This restores effective batch size without guaranteeing throughput.

<a id="predict-then-measure"></a>
## Predict, then measure

```bash
python examples/shared/memory_budget.py --parameters 25859072 \
  --batch 8 --context 1024 --width 512 --layers 8 --vocab 256

python examples/tiny-transformer/measure_memory.py --output runs/memory
```

The first command predicts a peak of 2.336 GiB, which is {{m:memory-prediction:b8_t1024_predicted}}. The second trains that model for a few updates at seven batch shapes and records the peak of each. It needs a CUDA card, and does everything twice: normally, and with **activation checkpointing**, which keeps only the input of each block and calculates the rest again during the backward pass.

{{receipt:memory-prediction}}

![Peak memory against positions in the batch, on log scales. Measured points lie just above the predicted lines. Without recomputing the line climbs steeply after 4,000 positions; with recomputing it stays low much longer.](assets/figures/memory-prediction.svg)

| Batch × context | Predicted | Measured | Measured, recomputing |
|---|---:|---:|---:|
| 1 × 256 | {{m:memory-prediction:b1_t256_predicted}} | {{m:memory-prediction:b1_t256}} | {{m:memory-prediction:b1_t256_recompute}} |
| 4 × 1,024 | {{m:memory-prediction:b4_t1024_predicted}} | {{m:memory-prediction:b4_t1024}} | {{m:memory-prediction:b4_t1024_recompute}} |
| 8 × 1,024 | {{m:memory-prediction:b8_t1024_predicted}} | {{m:memory-prediction:b8_t1024}} | {{m:memory-prediction:b8_t1024_recompute}} |
| 16 × 1,024 | {{m:memory-prediction:b16_t1024_predicted}} | {{m:memory-prediction:b16_t1024}} | {{m:memory-prediction:b16_t1024_recompute}} |

Predictions fell short by {{m:memory-prediction:smallest_error}} to {{m:memory-prediction:largest_error}} of measured allocated tensor memory. A fifth extra on the estimate barely covers the worst miss here. This was one FP32 architecture with 256 symbols and no dropout. Capture a CUDA memory snapshot and compare allocator totals with device memory if your estimate misses. Try checkpointing selected operations before recomputing whole blocks. [U15](#source-u15) [U16](#source-u16)

**Shape is what counts, not batch size.** Four examples of 256 positions and one example of 1,024 needed almost the same memory: {{m:memory-prediction:b4_t256}} and {{m:memory-prediction:b1_t1024}}.

**The optimizer's code matters too.** At the smallest batch, PyTorch's default AdamW loop peaked at {{m:memory-prediction:foreach_peak}}, against {{m:memory-prediction:b1_t256}} for its `fused` version. The default works on all parameters at once and needs temporary copies to do it, which PyTorch documents. [L16](#source-l16) At a large batch the difference disappears under the activations.

<a id="which-knob-moves-which-pile"></a>
## Which knob moves which pile

| Change | Stored state | Activations | What you pay |
|---|---|---|---|
| Smaller microbatch | same | less | slower, unless you accumulate |
| Shorter context, smaller image | same | less | the model sees less |
| Gradient accumulation | same | less per microbatch | gradients stay in memory between microbatches |
| Activation checkpointing | same | much less | more calculation |
| Freeze parameters | much less | almost the same | less can change |
| Smaller model | less | less | less capacity |
| 8-bit optimizer | less | same | a different update rule; test it |
| BF16 calculations | same | roughly half | less precise arithmetic |
| Lower learning rate | same | same | nothing here: it is not a memory setting |

**Gradient accumulation** adds up the gradients of several microbatches before one update. Two examples at a time, eight times, gives an update based on 16. It cannot help when a single example is already too large, and the adding has a trap of its own: {{ch:sequence-training}}.

**Activation checkpointing** has nothing to do with saving a checkpoint file. In the run above it cut the largest shape from {{m:memory-prediction:b16_t1024}} to {{m:memory-prediction:b16_t1024_recompute}}. The price is roughly one extra forward pass. [F05](#source-f05) At the smallest shape it saved nothing, because there the state was the larger pile.

<a id="measure-the-full-update-and-the-worst-example"></a>
## Measure the full update and the worst example

A forward pass that fits proves little. The optimizer state does not exist until the first update. So test these, in this order: two full updates at the largest shape you allow, an evaluation, saving, loading, and the export you plan to use. A data set with short examples and one very long one runs for an hour and then dies on the long one.

PyTorch reports two numbers. **Allocated** is memory in use by tensors. **Reserved** is what PyTorch has taken from the card, including blocks it holds for later. [F06](#source-f06)

```python
torch.cuda.reset_peak_memory_stats()
# several complete updates here
torch.cuda.synchronize()
print(torch.cuda.max_memory_allocated() / 2**20, "MiB allocated at the peak")
print(torch.cuda.max_memory_reserved() / 2**20, "MiB reserved at the peak")
```

Your card has to hold the reserved memory, plus the CUDA runtime, plus your desktop and whatever else is open. `nvidia-smi` shows the total.

`empty_cache()` returns reserved blocks that are not in use. It cannot free a tensor your program still points at. [F07](#source-f07) A common culprit is a list of losses for a plot: each one keeps its whole calculation alive unless you store `loss.item()`.

<a id="compute-can-become-the-more-important-limit"></a>
## Then ask how long it takes

Fitting in memory is the first gate. Time is the second. Measure the speed of a short run, then multiply. At 2,000 tokens per second, 100 million tokens take 50,000 seconds, almost 14 hours, before any evaluation, saving, or restart.

Count **presentations**. Ten million tokens read three times are 30 million presentations. The clock charges for all of them. The model has still seen only ten million different tokens.

For a transformer, a common estimate of the training work is 6 × parameters × tokens, in floating-point operations. Use it to compare plans, not to predict minutes. How to divide a budget between a bigger model and more tokens is a research question with its own literature. [F08](#source-f08) {{Ch:scaling}} returns to it.

<a id="speed-up-the-whole-not-the-part"></a>
### Speed up the whole, not the part

Suppose one update takes 100 ms: 60 ms preparing the batch, 40 ms in the model. You make the model twice as fast. The update now takes 60 + 20 = 80 ms, which is 1.25 times faster, not 2. With an infinitely fast model it would still take 60 ms.

In general, if a part takes a share *f* of the time and becomes *s* times faster, the whole becomes

```text
1 / ((1 − f) + f / s)     times faster
```

This is **Amdahl's law**. Its message: measure the share before you optimize the part.

A real case, from a laboratory that trains small models for fluid simulation. The step that moves a dissolved tracer had a learned version and a standard version, each written as a single GPU program. On its own, the learned one took 3.64 µs and the standard one 7.94 µs: more than twice as fast. The full simulation step took about 3.7 ms. In three repeats, the slow end of the step times (the 95th percentile) for the learned version was 99.2%, 97.1% and 102.0% of the standard one. [L61](#source-l61) [L62](#source-l62)

The formula says it had to be so. 7.94 µs is 0.2% of 3.7 ms. The best possible gain was 0.2%, and the repeats wobble by several percent. The other 99.8% was the place to look.

<a id="what-does-the-preparation-cost"></a>
### Does the preparation pay for itself?

Many speed-ups charge an entry fee: compiling the model, storing features in advance, calculating a clever starting point. You earn it back a little at every step. The **break-even** point is

```text
extra set-up time / time saved per step
```

The same laboratory trained a tiny network, 109 parameters, to help an equation solver. On one flow problem the learned solver needed 581.7 ms of set-up against 461.1 ms, and then 9.21 ms per step against 9.99 ms. Break-even: 120.6 / 0.78, about 155 steps.

They had measured 120 steps. The learned version lost, by 1.3%. In a separate run of 360 steps it won, by 4.8%. [L64](#source-l64) In an earlier test on other shapes, with only 12 steps, it lost in all four cases. [L63](#source-l63)

Same network, opposite verdicts. "Is it faster?" has no answer until you say how many steps you will run. Include the set-up in the time you report, and state the length of the run.

<a id="a-staged-budget-for-one-gpu"></a>
## Spend in stages

1. **Correctness.** A few dozen examples, tiny shapes, minutes. Do labels, gradients and saving work?
2. **Feasibility.** The real shapes, a few updates. What is the peak, and how fast is it?
3. **Quality.** A baseline and one trained candidate, scored in the same way.

Pay for a long run only after the third. Before it starts, write down a limit for time and disk space, and the result that would make you stop early. Another ten hours of a setting that is not improving is not a plan.

Electricity is average power in kilowatts × hours × your price. Measure the power at the socket if you can: the number on the card's box is a maximum for the card, and the rest of the computer draws power too.

For a measured comparison, follow the same work orders through full updates, LoRA and QLoRA in {{ch:efficiency-benchmarks}}. Use a different process to measure the cost of answering.

<a id="exercises-9"></a>
## Try it

1. A model has 250 million trainable parameters in FP32. Predict its stored state. Then predict which moment is the peak for a batch whose activations take 0.5 GB, and for one that takes 6 GB.
2. In the measured model, predict the peak for batch 2, context 512, and for batch 2, context 512 with checkpointing. Use `memory_budget.py`, then add the shape to `SHAPES` and measure. Which one of the two is not worth the extra work?
3. An image model works on patches: each square of 16 × 16 pixels is one position. You go from 224 × 224 images to 448 × 448. What happens to the stored state, to the activations, and to the number of attention scores?
4. Compiling a model takes 90 seconds and saves 15 ms per update. You plan 2,000 updates. Is it worth it? And if you restart the program five times while debugging?

<a id="memory-and-compute-checkpoint"></a>
## Checkpoint

Given a parameter count and a batch shape, you can write down both piles, say which moment is the peak, and name the setting that shrinks the larger pile. You ask what share of the whole a faster part has before you build it.
