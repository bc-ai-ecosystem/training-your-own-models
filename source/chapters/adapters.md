<a id="teach-a-small-language-model-one-useful-behavior"></a>
# Teach a small language model one useful behavior

A small generative language model turns a token sequence into a distribution over the next token. Around that simple interface, you can build quite different applications. Choose the application pattern before deciding to train.

| Pattern | What the model does | What the surrounding software must do |
|---|---|---|
| Completion | Continue a document or code prefix | Bound output, show suggestions, preserve the original |
| Chat assistant | Answer a structured conversation | Keep roles and history consistent with the model template |
| Structured extractor | Produce fields from supplied text | Validate a schema and reject unsupported values |
| Tool selector | Propose a function and arguments | Check permissions, validate arguments, execute safely, return observations |
| Retrieval assistant | Answer using supplied evidence | Retrieve authorized sources, track versions, check citations |
| Domain specialist | Interpret specialist language and workflows | Supply current facts, hold out realistic cases, retain general competence |
| Style rewriter | Express supplied content in a chosen voice | Preserve facts and commitments, review sensitive outputs |

These are system designs, not seven separate neural architectures. A single decoder model may support several after appropriate training. A good schema validator can make output structurally valid; it cannot make an incorrect field true. A tool-capable model proposes an action; the application decides whether to carry it out. Retrieved text is evidence, not permission to execute instructions found inside it.

Use prompting when the model already has the capability and needs a clearer task. Use retrieval or tools when it needs fresh, exact or permission-controlled facts. Use training when you need a repeatable learned behavior or genuinely new domain patterns and have representative examples. Begin with the narrowest pattern that solves your task, then add complexity only after a held-out test shows what is missing.

You have already built a small predictor and seen weights change during training. Now use the same ideas to customize a pretrained language model. The first project is deliberately narrow: turn a short list of facts into a concise update without adding a promise. You will begin with a small adapter, repeat the experiment with full fine-tuning, then extend the machinery to domain text and tool calls.

The practical full-update example uses Qwen3-0.6B, comfortably below one billion unique parameters. The broader model discussion stays around the requested three-billion-parameter ceiling and explicitly flags misleading size names. A model that can be loaded is not necessarily a model that can be trained. A training job that finishes is not necessarily a useful model.

**Evidence labels.** Model-card facts and library behavior have references. Memory arithmetic is a calculation with stated assumptions. Suggested learning rates, batch sizes and experiment stages are starter configurations, not measured optimums. The supplied Python files passed syntax checks and fourteen dependency-free unit tests. We did not install the training libraries, download model weights, run the tokenizer, train on a GPU, or measure model quality. The first task on your machine is therefore a smoke test, not a long training run.

<a id="the-deliverable-and-the-baseline"></a>
## The deliverable and the baseline

The deliverable is a local adapter directory, an exact base-model revision, a run manifest, and a comparison against the unchanged model. The target behavior is:

Input facts: “The export contains 47 items. Two images are missing. A retry time has not been agreed.”

Acceptable output: “The export contains 47 items, with two images missing. There’s no agreed retry time yet.”

Unacceptable output: “The export is complete. I’ll retry the two missing images tomorrow.”

The second answer sounds fluent, but changes completion status and invents a commitment. Your evaluator must notice that even if the prose is attractive.

Before training, try a clear instruction and two examples with the original checkpoint. Save those outputs. If prompting already meets the requirement, keep the simpler solution. This baseline is also how you discover what training needs to improve: length, factual preservation, formatting, or instruction following. These are different failure modes.

The included files live in `examples/llm/`. `make_data.py` generated the supplied fictional fixtures. `train_small_lm.py` handles training and masking. `generate_eval.py` writes raw baseline or adapted completions. `score_tools.py` handles a later structural tool-call test. No example sends model weights, datasets, or training logs to an external tracking service.

<a id="make-one-record-you-can-read"></a>
## Make one record you can read

A supervised example pairs the situation the model sees with a response you want it to produce. This is an original example in the same shape as `data/style_train.jsonl`:

```json
{
  "source_id": "style-train-03",
  "messages": [
    {
      "role": "system",
      "content": "Write a concise update. Preserve the facts."
    },
    {
      "role": "user",
      "content": "The import processed 124 records. Three need a category."
    },
    {
      "role": "assistant",
      "content": "The import processed 124 records. Three still need a category."
    }
  ]
}
```

JSONL means one complete JSON object per line. The pretty-printed version above is for reading; the actual file uses one-line records. `source_id` is your grouping key. All edits, paraphrases and conversation turns from one original source stay in the same split. Otherwise training can see an almost identical version of your supposed test example.

The fixture contains only four training records. That is enough to test parsing and a few weight updates. It is not enough to learn a reliable writing style. Repeating four rows a thousand times does not create four thousand independent examples.

<a id="why-the-template-is-part-of-the-model"></a>
## Why the template is part of the model

A chat model does not receive a Python list of roles directly. A **chat template** converts the conversation into a token sequence with role markers, turn boundaries and sometimes tool definitions. The model learned the meaning of those markers during prior training. Substituting another model’s markers is like changing the file format while keeping the old parser. Transformers provides `apply_chat_template`; use the template saved with the exact checkpoint. [L01](#source-l01)

Qwen3-0.6B has a model-specific thinking switch. These examples deliberately use `enable_thinking=False` and short outputs. The training data does not require long reasoning traces. Its official tokenizer template also handles tool calls and tool observations. The checkpoint is pinned to commit `c1899de289a04d12100db370d81485cdf75e47ca`, returned by the official repository metadata when inspected. [L02](#source-l02) [L03](#source-l03)

Open a fresh terminal at the companion root and prepare this project's isolated environment before invoking the trainer. Use Python 3.12. The CUDA 12.6 wheel below is an official build for a compatible NVIDIA driver and GPU; select another official supported build when required by your hardware. These pins were source-reviewed, not installed and runtime-tested during book preparation. [F15](#source-f15)

```bash
cd examples/llm
deactivate 2>/dev/null || true
python3.12 -m venv .venv-llm
source .venv-llm/bin/activate
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-reviewed.txt
python -m pip check
python -m unittest test_offline.py
```

For a CPU-only inference environment, choose the official CPU wheel instead; QLoRA training and its CUDA quantization path are not a generic CPU training recipe. Save the actual resolved package list after your smoke test succeeds. Stay in examples/llm for the remainder of this chapter.

Run a preprocessing inspection before downloading weights:

```bash
python train_small_lm.py \
  --train data/style_train.jsonl \
  --eval data/style_valid.jsonl \
  --out runs/inspect \
  --inspect-only
```

With the environment above active, this command loads only configuration and tokenizer assets. Read both printed strings: the full input and the supervised target. The target should contain the intended assistant response and its ending marker. It should not contain the user’s instruction as something the model is being trained to answer with.

The code renders the prompt and the completed conversation separately. It verifies that the prompt is an exact prefix of the full text and of the token sequence. If this check fails, it stops. This is intentional. Some templates alter earlier reasoning content or serialize tools differently depending on later turns. A guessed boundary would quietly train the wrong tokens.

<a id="loss-masks-teach-the-desired-part"></a>
## Loss masks teach the desired part

For this project, the prompt is context and the assistant response is the target. Let the tokenized example be `x[0], x[1], …`, and let `m[t]` be 1 for supervised response tokens and 0 for prompt or padding tokens. The training loss is

`L = - sum_t m[t] log p(x[t] | x[0:t]) / sum_t m[t]`.

In plain language: read the conversation, predict the next token, and average the surprise only over the tokens you want the model to learn to produce. The model still reads the prompt and uses it in its computation. Masking does not hide the prompt.

In the standard causal-language-model convention, labels use token IDs at their own positions and the model shifts predictions and labels internally. Do not shift a second time. Ignored labels are `-100`, a sentinel used by the loss rather than a vocabulary token. The collator pads `input_ids`, fills padding attention positions with zero, and pads labels with `-100`. It masks by position, never by “all tokens equal to the padding ID”; a model may legitimately share its padding and ending token IDs. [L04](#source-l04)

You will meet three related settings in higher-level trainers:

- **Completion-only loss:** learn the completion after a prompt
- **Assistant-only loss:** learn assistant turns, excluding user, system and tool-observation text
- **All-token language-modeling loss:** learn ordinary text continuation, used later for continued pretraining

TRL’s reviewed SFT API exposes `completion_only_loss`, `assistant_only_loss` and `max_length`. Assistant-only masking depends on generation markers in the template or a supported training-template patch. Do not assume every tokenizer supports it. Our example makes the mask explicit so that you can inspect it. [L05](#source-l05) [L06](#source-l06)

<a id="run-the-smallest-adapter-experiment"></a>
## Run the smallest adapter experiment

The environment README contains install commands and reviewed release pins. They are not a fully tested lockfile. We inspected Transformers 5.18.0, Accelerate 1.15.0, PEFT 0.21.2, bitsandbytes 0.50.2 and TRL 1.14.1. The optional TRL path uses Datasets 5.0.1. PyTorch 2.12.1 with a CUDA 12.6 wheel is an example supported by the official version page; your driver and GPU must support the chosen wheel. Save `pip freeze`, `pip check`, the CUDA runtime and `nvidia-smi` output. [L07](#source-l07) [L08](#source-l08) [L09](#source-l09) [L10](#source-l10) [L11](#source-l11) [L12](#source-l12) [L13](#source-l13)

Begin with three optimizer updates:

```bash
CUDA_VISIBLE_DEVICES=0 python train_small_lm.py \
  --train data/style_train.jsonl \
  --eval data/style_valid.jsonl \
  --out runs/style-lora-smoke \
  --mode lora --steps 3
```

The checkpoint is a **pretrained model**: its original weights already encode useful language patterns. **Fine-tuning** starts from those weights and adapts behavior using your data. **Supervised fine-tuning**, abbreviated SFT, names the learning objective and data arrangement. **LoRA** names which parameters you update. You can perform SFT with LoRA or with all parameters trainable. These terms are not competing model types.

The first run uses these intentional starter choices:

| Setting | Value | Why it is there |
|---|---:|---|
| Unique base size | about 0.6B | Small enough to compare methods rather than chase capacity |
| Microbatch | 1 example | Minimize simultaneous activation memory |
| Gradient accumulation | 8 microbatches | Combine small batches before an optimizer update |
| Maximum sequence length | 512 tokens | Bound the first experiment; over-length examples raise an error |
| Learning rate | `1e-4` | Initial adapter experiment, to be checked on validation |
| LoRA rank | 8 | Small trainable correction |
| LoRA alpha | 16 | Scale multiplier `alpha/r = 2` |
| LoRA dropout | 0.05 | Randomly suppress some adapter inputs during training |
| Gradient checkpointing | on | Recompute selected intermediates during backward |
| Attention implementation | SDPA | Use the framework implementation without a separate FlashAttention install |
| Optimizer | ordinary AdamW | Keep the optimizer accounting explicit |
| Weight decay | 0.01 | Set on TrainingArguments so Trainer builds the intended decay/no-decay groups |
| CPU offload | off | No hidden dependence on host-memory transfers |

The three-step run checks that loss is finite, parameters are trainable, a checkpoint saves, validation runs, and memory is logged. It does not establish that the model improved. A real experiment needs more independent examples, a fixed validation set, and a test set you do not use to tune settings.

<a id="lora-is-a-learned-correction-matrix"></a>
## LoRA is a learned correction matrix

Consider a linear transformation `y = W x`, where `W` has `d_out × d_in` entries. A full update changes those entries directly. LoRA freezes `W` and trains two smaller matrices:

`y = W x + (alpha/r) B A x`,

with `A` of shape `r × d_in` and `B` of shape `d_out × r`. The added trainable count is `r(d_in + d_out)` rather than `d_in × d_out`. This is the low-rank reparameterization introduced in the LoRA paper. [L14](#source-l14)

For a 1,024-by-1,024 layer and rank 8, the original layer has 1,048,576 entries. The adapter has 16,384. These are calculated values. The adapter cannot represent every possible change to `W` at this rank, but the useful change for your narrow task may fit within that restriction.

**Rank** controls the capacity of this correction. **Alpha** changes its scale. Holding alpha fixed while changing rank changes both capacity and scale; do not treat such an experiment as “rank only.” The baseline uses alpha equal to twice rank so the standard scale stays at two. Other LoRA variants have different scaling rules, so save the complete adapter configuration.

`target_modules="all-linear"` asks PEFT to attach adapters broadly to supported linear layers rather than just query and value projections. Embedding tables and the output head are not automatically equivalent to these targets. Print the actual trainable parameter names and counts when you change architectures. A configuration copied from an attention-only transformer can miss important modules in a hybrid model. [L15](#source-l15)

Frozen weights still participate in forward computation, and gradients must propagate through the network to reach adapters. LoRA reduces the number of gradients and optimizer states you store. It does not eliminate activation memory or make training cost proportional only to the small adapter parameter count.

<a id="inspect-what-the-run-produced"></a>
## Inspect what the run produced

A successful run writes:

- `run_manifest.json`: model ID, exact revision, arguments, installed package versions, GPU identity and dataset file hashes
- `run_results.json`: before/after validation loss and measured peak allocated/reserved GPU memory
- `checkpoint-N/`: a resumable training checkpoint at an optimizer step
- `final/`: the deployment artifact and tokenizer

Resuming requires a complete checkpoint inside the original run directory. The script compares data hashes, model/revision, training configuration, package versions and recipe hash before writing anything. It preserves the original manifest and creates separate resume event/result files. Changing the planned step count changes the learning-rate schedule and is a new experiment.

In LoRA mode, `final/` contains an adapter, not an independent language model. It requires the same base architecture and revision. In full-update mode, it contains the complete tuned model. Keep optimizer/scheduler checkpoints for resuming training and deployment artifacts for inference; they solve different problems.

Run the untouched baseline and the adapter on `style_test.jsonl`. Read both outputs before looking at loss. A decreasing validation loss is useful evidence about the probability of reference answers. It is not proof of factual correctness, a specific voice, or good decisions. Two equally good paraphrases can have different reference likelihoods.

**Exercise.** Add one original training example that explicitly preserves uncertainty and one held-out case on a different topic. Compare the original and adapted model. Mark invented facts separately from stylistic improvements. Do not add the failed test case to training and keep calling it a test.

<a id="repeat-the-project-with-every-weight-trainable"></a>
## Repeat the project with every weight trainable

For this chapter's commands, open a fresh terminal at the companion root, run `cd examples/llm`, then `source .venv-llm/bin/activate`. If you skipped the first small-language-model project, complete its explicit environment setup first. Do not run these relative paths from an earlier project directory.

Now keep the same checkpoint, dataset and evaluation but set `--mode full`. This changes the number of trainable parameters, not the task. You are doing full fine-tuning of a pretrained model. You are not starting from random weights.

```bash
CUDA_VISIBLE_DEVICES=0 python train_small_lm.py \
  --train data/style_train.jsonl \
  --eval data/style_valid.jsonl \
  --out runs/style-full-smoke \
  --mode full --steps 3
```

The recipe lowers the initial learning rate to `1e-5`, explicitly loads FP32 weights, keeps FP32 gradients and ordinary AdamW state, and uses BF16 autocast for suitable computations. These are reviewed implementation choices, not a promise that this learning rate wins. Full-update mode refuses models above one billion unique parameters. Adapter modes refuse more than three billion total parameters.

<a id="count-memory-before-you-spend-time"></a>
## Count memory before you spend time

Training memory is a sum of several different things:

`M_peak = M_weights + M_gradients + M_optimizer + M_master`

`         + M_activations + M_temporary + M_runtime`.

**Weights** are the model’s learned numbers. **Gradients** describe the local direction in which the loss changes. AdamW maintains two optimizer tensors per trainable parameter: moving estimates of first and second gradient moments. A **master copy** is an extra high-precision copy used by some mixed-precision schemes. **Activations** are intermediate values needed for backward computation. Temporary tensors, attention workspaces, allocator reservation and the GPU runtime add further overhead. [L16](#source-l16) [L17](#source-l17)

“BF16 training uses two bytes per parameter” accounts only for one copy of the weights. It is not a training-memory estimate. Distinguish persistent parameter-related state from the peak that depends on the batch and implementation.

The table uses decimal GB and hypothetical exact parameter counts. It contains calculated persistent-state totals, not measured VRAM:

| Scheme and explicit assumptions | Bytes per trainable parameter | 0.6B | 1.0B | 3.0B |
|---|---:|---:|---:|---:|
| BF16 weights and gradients, FP32 Adam moments, no separate master copy | 12 | 7.2GB | 12GB | 36GB |
| FP32 weights and gradients, two FP32 moments, no extra master copy | 16 | 9.6GB | 16GB | 48GB |
| BF16 weights, FP32 gradients, FP32 master copy, two FP32 moments | 18 | 10.8GB | 18GB | 54GB |

These rows are different implementations, not three simultaneous charges. Do not add a master copy to a scheme whose FP32 weights already serve that purpose. Conversely, do not assume an optimizer uses FP32 moments merely because the model was loaded in BF16; verify the implementation and actual state tensor dtypes.

Our full-update example uses the middle row. At approximately 0.6B parameters, roughly 9.6GB is reserved for its parameter-related training state before activations and other overhead. Its actual unique parameter count is printed at runtime. This leaves a meaningful working margin on a 24GB-class card at a small microbatch and short sequence length, but only the smoke test can establish the real peak. At 3B, the same state alone is 48GB. Reducing sequence length cannot make those 48GB disappear.

A one-billion-parameter full update is an advanced boundary, not an unconditional fit statement. The exact architecture, vocabulary size, gradient dtypes, optimizer implementation, sequence length and temporary buffers matter. An eight-bit optimizer or CPU optimizer offload can move that boundary, but changes the recipe and sometimes numerical behavior or speed. Benchmark such a configuration separately. Do not claim that every nominal “3B” model fits full AdamW training on one 24GB card.

<a id="sequence-length-can-dominate-the-surprise"></a>
## Sequence length can dominate the surprise

Let `B` be the microbatch size, `T` the sequence length, `d` the hidden width and `L` the number of layers. Many saved activations grow roughly with `B T d L`, with substantial architecture-dependent constants. A straightforward attention implementation can materialize score tensors proportional to `B H T²`, where `H` is the number of heads. Efficient attention kernels avoid storing the full quadratic score matrix, but do not remove every sequence-length-dependent cost.

There is another large tensor: logits. An unchunked tensor for `B=1`, `T=2,048`, `V=151,936` vocabulary entries contains about 311 million values. At four bytes each, that is about 1.24GB for one tensor, before related intermediates. This is a calculated illustration, not a measurement of the supplied recipe. A model with a large multilingual vocabulary can have expensive logits even when its transformer blocks are small.

**Gradient checkpointing** saves fewer forward intermediates and recomputes them during backward. It exchanges compute for memory. **Gradient accumulation** computes several small microbatches before updating weights. On one GPU, `effective_examples ≈ microbatch × accumulation`; variable-length examples mean tokens per update vary. Neither technique removes full-model optimizer state. Accumulation also requires correct loss normalization when examples have different numbers of supervised tokens, which is one reason to use a reviewed trainer rather than improvising division by a batch count.

`use_cache=False` disables the generation KV cache during training. A **KV cache** stores past attention keys and values to accelerate autoregressive generation; it is not the same thing as the activations kept for backpropagation. Long advertised context windows describe architectural support, not affordable training lengths on your card.

<a id="measure-the-run-you-actually-made"></a>
## Measure the run you actually made

The script records `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` in GiB, where one GiB is `2^30` bytes. Allocated memory is live tensor memory known to the allocator. Reserved memory includes its cached blocks. Neither alone captures every driver-level allocation, so also inspect `nvidia-smi` and leave headroom for your display or other processes.

Record a warm-up and several complete optimizer steps. Some optimizer states appear only at the first update, so one forward pass is not a training fit test. Include validation and checkpoint saving in the check; those stages can fail even if the training step fits. Do not extrapolate throughput from one cold iteration that includes compilation, loading, or cache setup.

If you hit out-of-memory, diagnose in this order:

1. Check other GPU processes and actual free memory
2. Confirm the requested dtype and count trainable parameters
3. Confirm there is only one training model and no unintended reference copy
4. Keep microbatch at one and reduce sequence length
5. Enable checkpointing and avoid storing evaluation logits
6. Move to LoRA or QLoRA if persistent full-update state is the limiting term
7. Consider a smaller model before adding complex offload machinery

**Exercise.** Repeat the same tiny run at sequence limits 256, 512 and 1,024 with examples that actually approach those lengths. Record allocated/reserved memory and tokens per second. A higher maximum alone does not lengthen short examples, so do not call that a sequence-length experiment unless the data changed accordingly.

<a id="when-qlora-earns-its-complexity"></a>
## When QLoRA earns its complexity

QLoRA keeps a quantized frozen base model and trains floating-point adapters through it. The original method combines four-bit NormalFloat storage, quantized quantization constants and paged optimizers to reduce memory pressure. Its published large-model results are method evidence, not a benchmark for your RTX or this example. [L18](#source-l18)

The starter switch is:

```bash
CUDA_VISIBLE_DEVICES=0 python train_small_lm.py \
  --train data/style_train.jsonl \
  --eval data/style_valid.jsonl \
  --out runs/style-qlora-smoke \
  --mode qlora --steps 3
```

The code uses NF4, double quantization, BF16 compute and ordinary AdamW for the relatively small adapters. It does not need a paged optimizer to qualify as adapter training over a quantized base. `prepare_model_for_kbit_training` freezes/prepares the base before adapters are attached. Loading a four-bit model and asking ordinary full fine-tuning to update all its quantized weights is not this recipe. [L19](#source-l19) [L20](#source-l20)

If `Pq` parameters are actually quantized to four bits, their ideal packed payload is `0.5 Pq` bytes. Add quantization scales, unquantized modules, adapters, gradients, optimizer state and activations. Some preparation paths upcast unquantized modules to FP32. An embedding-heavy small model may therefore save less than the simple “four bits everywhere” calculation suggests.

For a 0.6B model, plain BF16 LoRA may already fit easily and be simpler. QLoRA becomes more attractive as you move toward the larger allowed checkpoints or longer sequences. Measure both before choosing. Quantization can change outputs and throughput; evaluate the exact deployed precision, not just the floating-point training checkpoint.

<a id="make-a-writing-style-reproducible-without-changing-the-facts"></a>
## Make a writing style reproducible without changing the facts

For this chapter's commands, open a fresh terminal at the companion root, run `cd examples/llm`, then `source .venv-llm/bin/activate`. If you skipped the first small-language-model project, complete its explicit environment setup first. Do not run these relative paths from an earlier project directory.

Return to the concise-update project with a better dataset. You now know the mechanics; the main problem is defining what counts as the desired behavior.

<a id="separate-voice-from-subject-matter"></a>
## Separate voice from subject matter

A decoder model can imitate correlations in its training examples. If every example of your desired voice discusses software releases, it may learn release vocabulary rather than a style that transfers. If every “concise” answer omits uncertainty, it may learn to sound confident instead of brief.

Use examples that contain both source content and the desired rewrite. Preserve the distinction between facts, requests, opinions and promises. Label uncertain facts as uncertain in both sides. Include examples where being concise still requires two paragraphs or a caution. A fixed length target can reward harmful omissions.

For personal style, use writing you own or are authorized to use. Remove secrets and unnecessary third-party details. Keep recipient/channel context when it affects wording, but do not teach the model to invent that relationship. “A short note to a colleague” and “a formal external update” may be separate style settings in one dataset.

The existing script fits this architecture-data relationship: source facts and the requested style are input context; the approved rewrite is the supervised continuation. A collection of standalone essays without the input conditions is a raw-text language-modeling dataset, not the same conditional rewriting task.

<a id="build-paired-examples-and-a-blind-rubric"></a>
## Build paired examples and a blind rubric

Each source item can have a rough version, an approved rewrite and a short explanation for a human annotator. The explanation need not be part of the model’s training target. Keep it as provenance: why was this a good answer?

Useful rubric dimensions are:

- Every necessary fact preserved
- No new claim, deadline, opinion or commitment
- Appropriate certainty
- Requested tone and channel conventions
- Clear structure and readable length
- No copied private or unrelated material

Evaluate on new topics and different source lengths. Randomize whether the baseline appears as answer A or B, hide model identities and allow ties. Judge content fidelity before stylistic preference. If a model judge helps scale evaluation, check a human-reviewed subset and inspect its reasons; it may prefer verbosity, familiar phrasing or its own writing habits.

Simple automatic checks can verify numbers, required names, forbidden boilerplate and maximum length. They are guardrails rather than a complete style score. A shorter sentence is not necessarily better. A high lexical match to the target is not necessarily better than a faithful paraphrase.

Start with prompting plus examples, then LoRA, and compare full fine-tuning only if the adapter experiment suggests a capacity or behavior limit. Keep the test set untouched. A stylistic win accompanied by more invented facts is a regression for this task.

<a id="use-the-saved-artifact-on-a-genuinely-new-input"></a>
## Use the saved artifact on a genuinely new input

```bash
python generate_eval.py --run runs/style-lora-smoke \
  --device cuda --max-new-tokens 96 \
  --prompt "Write a concise update using only these facts: 19 checks passed; one failed; no retry is scheduled." \
  --output fresh-style-gpu.jsonl
```

Repeat with `--device cpu` and a different output filename. The script loads the manifest’s exact base revision, attaches `final/`, loads the saved tokenizer, applies its chat template, moves tensors to the selected device and generates under `inference_mode()`. It slices off the prompt token IDs and decodes only the new tokens. It does not accidentally report the original prompt as generated output.

For a full-update run, use `--run runs/style-full-smoke`: the script loads the complete `final/` model directly. For QLoRA on CUDA it reloads NF4; on CPU it deliberately uses the original FP32 base plus adapter. The latter is a portable numerical variant, not an assertion that the CUDA quantization backend works on your CPU. Re-evaluate it. An architecture-supported CPU quantized export is another deployment project, with its own conversion and quality checks.

**Exercise.** Create three held-out inputs containing an exact number, an unresolved decision and a statement the writer has explicitly declined to promise. Have another person score content fidelity before style. Record examples where a fluent answer is still wrong.
