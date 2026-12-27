<a id="read-mimo-glm-and-other-architecture-families"></a>
# Models and versions, checked on a date

Two downloads both say “0.6B.” One writes an answer and the other gives you a vector. Which one belongs in a search index?

> **Principle.** Start with the output you need, then record the exact repository, revision and processor.
>
> **Use it when** choosing a starting point. **It misleads when** you take a dated card as evidence that a particular trainer works today.

<a id="match-the-requested-names-to-exact-releases"></a>
## Choose by task

For a query and ten documents, an embedder can give you eleven vectors. Store ten and compare the query with each. A generator might write a perfectly good answer and leave you without a single comparison.


For two newer examples, compare the bounded and global history in LFM3 and count Qwen4-35B-A3B’s separate n-gram table before estimating memory. See {{ch:reading-a-model}} for the December 26 reading exercise. [U20](#source-u20) [U21](#source-u21)

| Job | Starting point and reason | Evidence date |
|---|---|---|
| Write text | `Qwen/Qwen3-0.6B` for a causal language model [L03](#source-l03), [S75](#source-s75) | Card checked December 26, 2026 |
| Route messages | ModernBERT-base, Qwen3-0.6B and LFM2-350M as frozen feature extractors, compared with TF-IDF | CPU comparison in {{ch:model-selection}}, December 26, 2026 |
| Rank passages | `Qwen/Qwen3-Embedding-0.6B` for a vector per text [M30](#source-m30) | Card checked December 26, 2026 |
| Fill work orders | Qwen3-0.6B, SmolLM2-360M-Instruct and LFM2-350M with their own templates | December 2026 [adapter trial](#the-same-job-in-three-languages) |
| Classify washers | MobileNetV3-Small, DINOv2 small and ViT base at two label budgets | December 2026 [paired views](#two-views-one-washer) |
| Write a defect report | Qwen3.5-0.8B with fixed visual features [U34](#source-u34) | December 2026 [picture controls](#rotate-the-pictures) |
| Find an article | Word search, MiniLM, BGE small English v1.5 and Qwen3-Embedding-0.6B | December 2026 [query types](#take-the-device-name-away) |
| Draw paper cutouts | SD-Turbo with TAESD and Z-Image-Turbo with component offload | December 2026 [shuffled panel](#before-you-train-a-second-drawing-model) |
| Transcribe | Qwen3-ASR-0.6B for a sound input and written output [S01](#source-s01) | December 2026 project, {{ch:speech}} |
| Draw | SD-Turbo for a short sampling loop [S29](#source-s29) | December 2026 [base check](#image-project-step-2-download-a-fixed-base-and-make-a-baseline) |
| Generate sound | Stable Audio Open Small for short clips [D20](#source-d20) | As of October 2026, [audio options](#after-the-tiny-project-pretrained-audio-adaptation) |
| Inspect a small hybrid | LiquidAI/LFM2-350M for short convolution alongside attention [L55](#source-l55) | As of October 2026, [block lists](#liquid-models-offer-a-small-hybrid-comparison) |

For more choices as of October 2026 see the [language models](#models-as-of-october-2026), [decision models](#decision-models-as-of-october-2026) and [speech models](#current-cohere-models-know-which-category-you-are-studying). The runs in this edition use the revisions recorded with their projects. A fresh card check confirms the task, not a fresh run.

<a id="tested-book-environment"></a>
## The companion environment, December 2026

Linux, Python 3.14.7, PyTorch 2.15.0+cu134 and torchvision 0.29.2+cu134. The GPU runs used the CUDA 13.4 build. The digit export and both small transformer comparisons in the last part used CPU.

| Work | Packages |
|---|---|
| Arrays and fitting | NumPy 2.5.4, scikit-learn 1.10.0, SciPy 1.18.1 |
| Language | Transformers 5.22.2, datasets 5.2.0, PEFT 0.21.2, TRL 1.20.0 |
| Retrieval and generation | sentence-transformers 6.3.0, diffusers 0.43.0 |
| Digit export | ONNX 1.24.0, ONNX Runtime 1.32.0 |

Use `companion/requirements.txt` for the full list of direct dependencies. From the companion directory run `python examples/shared/check_environment.py`. A version match alone does not check a model's output.

<a id="mimo-v2-6-as-a-local-and-global-attention-design"></a>
## Reading long inputs, as of October 2026

The following are reading examples. We did not run these large checkpoints.

`XiaomiMiMo/MiMo-V2.6-Flash-RL` mixes 39 local layers with nine global layers. The local window is 128 positions. Global layers have four key/value heads and local ones eight. Use this to check the [cache calculation](#the-cache-can-become-a-second-large-model-sized-allocation) [A14](#source-a14). The card gives 309 billion parameters and the report rounds to 310 billion [A10](#source-a10), [A11](#source-a11). The Pro variant has ten global layers and eight global key/value heads [A12](#source-a12).

<a id="follow-the-input-and-output-interfaces"></a>
### Follow the input

The vision patch merger and audio encoder explain how pictures and recordings get in. To claim waveform output you would need to find the decoder too [A02](#source-a02). Follow the [configuration check](#a-configuration-field-is-not-the-entire-implementation) before choosing a runtime.

<a id="training-data-and-post-training-implications"></a>
### Check which training stage changed

The report describes text training followed by multimodal training. The MOPD variant adds teacher guidance. A change in behavior between releases may come from the targets alone [A11](#source-a11), [A16](#source-a16).

<a id="glm-5-3-flash-as-a-recurrent-and-sparse-attention-design"></a>
## Keeping a summary, as of October 2026

`zai-org/GLM-5.3-Flash` combines 34 linear attention layers with 11 sparse attention layers. Use it to separate the state that stays the same size from the history that grows [A18](#source-a18), [A19](#source-a19).

<a id="two-shape-changes-to-trace"></a>
### Trace two shapes

Four residual streams take [1, 16, 4096] to [1, 16, 4, 4096]. The sublayer can read a mixture of them. For one sequence the recurrent matrices alone take 34 × 64 heads × 128 × 128 × 4 bytes = 136 MiB. That leaves out convolution buffers, the other layers and all the weights [A18](#source-a18), [A19](#source-a19).

<a id="sparse-attention-still-needs-a-system"></a>
### Read the index budget

A selection budget of 2,048 limits what the indexer picks. It does not limit the input to 2,048 positions. Check what the runtime retains for tomorrow's query. The documented implementation also omits the multi-token prediction layer despite a related configuration field [A18](#source-a18), [A20](#source-a20).

<a id="qwen-and-deepseek-make-the-design-axes-clearer"></a>
## Three reference designs, as of October 2026

- `Qwen/Qwen3.5-397B-A17B` repeats three Gated DeltaNet layers and one gated attention layer 15 times. Compare the roughly 17 billion active parameters with 397 billion total [A21](#source-a21), [A22](#source-a22).
- `deepseek-ai/DeepSeek-V3` lets you inspect expert routing and compressed attention separately [A01](#source-a01), [A04](#source-a04).
- Mamba-2 in `state-spaces/mamba` shows how a state update handles a sequence and a single step [A06](#source-a06), [A07](#source-a07).

<a id="models-try"></a>
## Try it

1. Predict the ideal four-bit storage if you mistakenly use 17 billion instead of 397 billion. Check both.
2. Replace transcription with sound generation. Predict which end of the model now needs an audio representation.

<a id="models-checkpoint"></a>
## Checkpoint

You can give a model's job, the date of the evidence and the part you still need to test.
