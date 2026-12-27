<a id="teach-a-small-language-model-one-useful-behavior"></a>
# Teach a small language model one useful behavior

You have a language model that almost does your job. It writes good sentences, ignores half of your rules, and now and then promises something nobody said. Collecting examples and training it feels like the serious answer. Often a better prompt or a lookup is the right one, and when training is right, most of the result is decided by the examples, before the first update.

> **Principle.** Train to change how a model behaves, never to tell it something that will change. A model learns whatever its examples have in common, including what you did not notice they had in common.
>
> **Use it when** the behavior is repeatable, you can check an answer, and a good prompt still falls short. **It misleads when** you judge the result by reading a few fluent answers. Fluency was there before you started.

<a id="prompt-retrieve-or-train"></a>
## Prompt, retrieve or train

First decide what kind of system you are building. One small decoder can play any of these roles:

| Pattern | What the model does | What your program must do |
|---|---|---|
| Completion | Continue a document or code | Limit the output, keep the original |
| Chat assistant | Answer in a conversation | Keep roles and history in the model's format |
| Structured extractor | Produce fields from a text | Validate the fields and reject unsupported values |
| Tool selector | Propose a function and arguments | Check permission, run it, return the result |
| Retrieval assistant | Answer from supplied passages | Find the right passages, check the citations |
| Style rewriter | Say given facts in a chosen voice | Check that the facts survived |

Then choose the cheapest method that closes the gap you can measure:

- **Prompt** when the model can already do it and needs a clearer request or two examples.
- **Retrieve**, or call a tool, when the answer depends on facts that are exact, recent or private. {{Ch:domain-knowledge}} shows what happens if you train them in instead.
- **Train** when you want the same behavior every time, you have examples of it, and the prompt has become long without becoming reliable.

A validator can make an output well formed. It cannot make a wrong field true. Training does not remove the need for either check.

<a id="the-deliverable-and-the-baseline"></a>
## The deliverable and the baseline

The project turns messy workplace messages into status notes in a house style. Here is a generated message with the revised wording.

> right, for the kitchen order I make it 378 plates unpacked. thought it was 378 plates, recounted, 376. 7 turned out chipped. Ivo has agreed to return them but hasn't picked a day.

The note it should become:

> Kitchen order: partly done. 376 plates unpacked, 7 chipped. Next step: Ivo will return them, no date set.

Four things make this harder than it looks. Numbers get corrected in passing. Chatter contains other people's names, days and numbers. The status word is a judgment. And about a third of the messages contain no plan at all, so the honest note says `Next step: not agreed.` A model that likes to be helpful will fill that gap.

The original `correct` score means **passes five automatic checks** for format, status, numbers, result and plan. The number check compares sets, the result checks a phrase and the plan checks names, days and whether agreement is missing. `unsupported` flags extra numbers, names or days. Swap two numbers or replace an action and the note can still pass. The companion now checks each field against the record and reports exact wording separately.

Jobs are the source. Notes about the kitchen order appear only in the test set, together with names and phrasings that training never shows. The splits follow the rule from {{ch:data}}: 16 jobs for training, 4 for validation, 6 for the final test.

Use validation jobs to decide whether training is worthwhile. Try the rules alone and then four examples. The receipt below is a retrospective look at the frozen test comparison. Save `--final-test` for after all choices are fixed.

```bash
cd examples/llm
python make_data.py
python compare_updates.py prompt --out runs/prompt
```

{{receipt:prompt-baseline}}

On the archived test, examples helped the format. The number set matched on {{m:prompt-baseline:shots_corrected}} of corrected messages and {{m:prompt-baseline:shots_unsupported}} of notes added a detected number, name or day. The old test said “wants to” for an undated plan. That overstated commitment in the reference. New messages say “has agreed to”, so keep new runs separate.

<a id="make-one-record-you-can-read"></a>
## Make one record you can read

A training example pairs what the model will see with what it should write. In the JSONL file each record is one line; here it is spread out:

```json
{
  "source_id": "updates-shelf-count",
  "messages": [
    {"role": "system", "content": "Rewrite the message as a status note in house style. ..."},
    {"role": "user", "content": "quick one: Shelf count finished, that's 112 bins counted. 3 are unlabelled. no plan yet."},
    {"role": "assistant", "content": "Shelf count: partly done. 112 bins counted, 3 unlabelled. Next step: not agreed."}
  ]
}
```

`source_id` names the original situation. Everything derived from one situation, every paraphrase and every conversation turn, keeps the same `source_id` and stays in one split. The training script stops if a source appears on both sides.

The last message is the target. The rest is context. This is **supervised fine-tuning**, SFT: start from pretrained weights and train on examples of the wanted output.

<a id="why-the-template-is-part-of-the-model"></a>
## Why the template is part of the model

The model never sees that JSON. A **chat template** turns the messages into one string with role markers, and the model learned those markers in its earlier training. Use the template stored with the exact checkpoint. Another model's markers are ordinary, confusing text. [L01](#source-l01)

Look before you train. This prints one example as the model reads it, then the part the loss counts, and stops:

```bash
python train_small_lm.py --train data/updates_train.jsonl \
  --valid data/updates_valid.jsonl --out runs/look --inspect-only
```

The second block must hold the note and its end marker, and nothing from the message. Qwen3 can also write a hidden reasoning passage before its answer. These projects switch that off, which leaves an empty pair of thinking markers in the prompt. [L02](#source-l02)

The script renders the prompt alone and the whole conversation, then checks that one is an exact prefix of the other, in text and in tokens. Some templates rewrite earlier turns. A guessed boundary would quietly train the wrong tokens, so the script stops instead.

<a id="loss-masks-teach-the-desired-part"></a>
## Loss masks teach the desired part

The model reads every token. The loss counts only the ones you want it to learn to write:

| Token | `3` | `missing` | `<end>` | `<assistant>` | `3` | `missing` | `.` | `<end>` |
|---|---|---|---|---|---|---|---|---|
| Read by the model | yes | yes | yes | yes | yes | yes | yes | yes |
| Counted in the loss | no | no | no | no | yes | yes | yes | yes |

With mask `m[t]` equal to 1 for counted tokens and 0 elsewhere:

`loss = − Σ m[t] · log p(token t | everything before it) / Σ m[t]`

Read it as the average surprise over the answer. Masking does not hide the prompt. It says "use this, but nobody will grade you on having written it".

Two details cause most bugs. Ignored positions carry the label `-100`, a marker for the loss function. And padding must be masked by its position, never by its token value, because many models use the same token for padding and for "end of answer". Mask that value everywhere and the model never learns to stop.

<a id="lora-is-a-learned-correction-matrix"></a>
## LoRA is a learned correction matrix

A linear layer computes `y = W x`. **LoRA** freezes `W` and learns a correction made of two thin matrices: [L14](#source-l14)

`y = W x + (alpha / r) · B A x`

Take a layer with two inputs and two outputs, rank `r = 1`, `alpha = 1`, and:

`A = [1  2]`, `B = [0.5, −1]` written as a column.

Then `B A` is the full 2 × 2 table `[0.5  1; −1  −2]`. Four numbers of correction came from four stored numbers, so nothing was saved. Now make the layer 1,024 × 1,024. The full table has 1,048,576 entries. At rank 8, `A` and `B` together have 8 × (1,024 + 1,024) = 16,384. The price is in the small example too: the second row is always −2 times the first. A rank-1 correction can only push in one direction. Rank 8 has eight.

`B` starts at zero, so training begins exactly at the pretrained model. `alpha / r` sets the size of the correction. If you double the rank and leave alpha alone, you change capacity and scale together. The project keeps `alpha = 2r`, so that rank is the only thing that moves.

The frozen weights still do their full share of the forward and backward pass. LoRA saves gradients, optimizer state and disk space. It does not make training as cheap as its parameter count suggests; {{ch:memory-and-compute}} shows where the memory goes.

<a id="run-the-smallest-adapter-experiment"></a>
## Run the smallest adapter experiment

```bash
python train_small_lm.py --train data/updates_train.jsonl \
  --valid data/updates_valid.jsonl --out runs/lora
```

| Setting | Value | Why |
|---|---:|---|
| Training rows | 400 | Small enough to read, large enough to learn from |
| Updates | 150, batches of 8 | Three passes over the data |
| Learning rate | `1e-4` | Chosen on the validation jobs, below |
| Rank, alpha | 8, 16 | A correction on every linear layer |
| Optimizer | AdamW, short warm-up, straight line to zero | From {{ch:training-loop}} |

[L15](#source-l15)

<a id="inspect-what-the-run-produced"></a>
### Inspect what the run produced

- `run.json`: model, exact revision, settings, hashes of the data files, validation curve
- `receipt.json`: time, memory, versions
- `final/`: the adapter and the tokenizer

`final/` is not a model. It is a correction, and it means nothing without the exact base it was trained on. That is why the commit is recorded.

<a id="use-the-saved-artifact-on-a-genuinely-new-input"></a>
### Use the saved artifact on a genuinely new input

```bash
python generate_eval.py --run runs/lora --output new.jsonl \
  --prompt "19 checks passed for the door test, one failed. no idea who looks at it."
```

`generate_eval.py` loads the base at the recorded commit, attaches the adapter and prints only the new text. Add `--device cpu` to run without a GPU: slower, in FP32, and worth re-scoring, because different arithmetic can change a close decision. This input is unlike the training data in one respect. Find it before you read the answer.

<a id="repeat-the-project-with-every-weight-trainable"></a>
## Repeat the project with every weight trainable

`--mode full` updates all 596 million parameters. Same data, same batches, same number of updates. Only the set of trainable numbers changes, and one thing that must change with it: the learning rate.

That exception is where most comparisons of this kind go wrong. A rate that suits a thin correction starting at zero is far too large for pretrained weights. Give both methods the same rate and you have tested the rate. So each method first gets its own small search on validation, then the winner of each runs with three seeds on the test jobs:

```bash
python compare_updates.py lr --out runs/lr
python compare_updates.py methods --out runs/methods --final-test
```

{{receipt:adapter-learning-rate}}

{{receipt:lora-vs-full}}

First compare with where we came from. The untouched model got no note fully right from the rules alone. Both kinds of training got most of them right, on jobs, names and phrasings they had never seen.

Full training led on the five checks in every test seed. On validation the two methods had tied. LoRA seed 0 scored {{m:lora-vs-full:lora_correct_s0}} and {{m:lora-vs-full:lora_rerun_s0}} on repeat. The original code seeded training after constructing the adapter. One factor starts random, even though the product starts at zero. We cannot attribute the gap to GPU arithmetic. New trials seed before construction. Compare initial tensors before diagnosing a repeat. [U17](#source-u17)

The same 60 unrelated questions recur during rate selection and testing. Treat them as regression probes. The untouched model scored {{m:lora-vs-full:untouched_retained}}, LoRA {{m:lora-vs-full:lora_retained}} and full training {{m:lora-vs-full:full_retained}}. At LoRA’s rate, full training scored {{m:adapter-learning-rate:full_0p0001_retained}}.

Run `python audit_saved.py notes runs/methods/answers.json --out runs/note-audit` on saved predictions. Each method answered 200 messages across three seeds. The stricter check catches a job swapped with its blocker. It can also reject an accurate paraphrase.

{{receipt:note-audit}}

<a id="measure-the-run-you-actually-made"></a>
### Measure the run you actually made

LoRA trained {{m:lora-vs-full:lora_trainable}} numbers and full training {{m:lora-vs-full:full_trainable}}, more than a hundred times as many. Peak memory was {{m:lora-vs-full:lora_peak}} against {{m:lora-vs-full:full_peak}}: about twice as much, and nowhere near a hundred times. The frozen weights and the activations are there in both cases.

On a 24 GB card and a model of this size, both fit. The memory argument for LoRA starts to matter with models several times larger. What LoRA gives you even here is a small file you can remove, and a choice of behaviors that share one base. What full training gives you is a few more correct notes and a second complete model to store.

Measure your own run the same way. `torch.cuda.max_memory_allocated()` after training, and the scores that made you start. The number of trainable parameters answers neither question.

<a id="when-qlora-earns-its-complexity"></a>
## When QLoRA earns its complexity

**QLoRA** stores the frozen base in four bits and trains a normal LoRA correction through it. [L18](#source-l18) [L19](#source-l19) The base shrinks to about half a byte per quantized parameter. Everything else stays: the adapter, its gradients and optimizer state, the activations, and any layer that is left unquantized, such as the embedding table.

The saving grows with the base. For a base of 0.6 billion parameters it is modest, and it was not free:

```bash
python compare_updates.py fourbit --out runs/fourbit --final-test
```

{{receipt:qlora-small-model}}

By the project's own score, QLoRA looks like a bargain: notes about as good as LoRA's, with less memory. The sixty unrelated questions tell another story. Storing the weights in four bits cost some of them before any training happened. Training on top of that cost more. LoRA on the full-precision base, with the same rate and the same data, lost none on average.

So QLoRA earns its place when the base does not fit otherwise. When it fits, use plain LoRA. And when you do quantize, measure the untouched *quantized* model first, because that is where your run really starts. A larger model may suffer less from four bits, or in other places. We did not test one, so test yours.

<a id="how-many-examples-and-how-much-rank"></a>
## How many examples, and how much rank

More data costs people's time, so it deserves the same kind of comparison. Below, the number of updates stays at 150, and only the number of *different* examples changes.

```bash
python compare_updates.py size --out runs/size --final-test
```

| Examples | Format | Missing plan check | Corrected number set | Five checks |
|---:|---:|---:|---:|---:|
| 25 | {{m:adapter-data-size:n25_format}} | {{m:adapter-data-size:n25_unknown}} | {{m:adapter-data-size:n25_corrected}} | {{m:adapter-data-size:n25_correct}} |
| 100 | {{m:adapter-data-size:n100_format}} | {{m:adapter-data-size:n100_unknown}} | {{m:adapter-data-size:n100_corrected}} | {{m:adapter-data-size:n100_correct}} |
| 400 | {{m:adapter-data-size:n400_format}} | {{m:adapter-data-size:n400_unknown}} | {{m:adapter-data-size:n400_corrected}} | {{m:adapter-data-size:n400_correct}} |

{{receipt:adapter-data-size}}

Twenty-five examples taught the format. With more examples the number set matched more often and missing plans more often stayed missing. Most of that came with the first hundred. From 100 to 400 the average rises a little and the seeds overlap, so on this evidence you could not promise that the last 300 were worth writing.

This is a useful order to know. If your adapter gets the *look* wrong, check the data for contradictions before you collect more of it. If it gets decisions wrong, collect more of exactly those decisions.

Rank is the other dial. It sets how rich the correction can be. Rank 8 is where this chapter started, and the training messages never forced a change, so treat it as a starting point. The first exercise lets you measure what less would cost. If you change rank, look at the learning rate again too.

<a id="make-a-writing-style-reproducible-without-changing-the-facts"></a>
## Make a writing style reproducible without changing the facts

A style is easy to imitate and easy to teach by accident. The rest of this chapter is about the examples.

<a id="separate-voice-from-subject-matter"></a>
### Separate voice from subject matter

The model learns every regularity in the targets. If all your examples of a friendly voice are about software releases, "friendly" comes with release vocabulary. If your writers were always confident, brevity comes with confidence. You cannot see this in the training loss, because the loss is excellent.

Here is that mistake on purpose. Two training sets have 400 notes each, from the same jobs, in the same style, with nothing false in either. In the second set every message happens to contain a plan. Nobody lied. The person collecting examples just picked the complete ones.

```bash
python compare_updates.py shortcut --out runs/shortcut --final-test
```

{{receipt:style-shortcut}}

Both adapters write the house format almost perfectly. Where a plan exists, both report it. They part on the messages without one. Two notes from the adapter that never saw a missing plan:

> Archive move: done. 266 crates moved, no problems. Next step: someone left 40 umbrellas in the lobby.

> Tree survey: partly done. 278 trees measured, 4 diseased. Next step: the lift will be stuck on Monday.

The model is not confused about the format. It learned that something always follows "Next step:", so it takes the nearest something. These two are easy to laugh at and easy to catch. `Next step: the team will file on the next day.` came from the same adapter, and nobody would catch that.

The prompt had not changed. It still said "Never add a plan". Four hundred examples outvoted one sentence. If your data has a hole, the instruction will not cover it.

So look for holes on purpose. For every field your output has, ask: is there an example where the honest answer is "not known"?

<a id="build-paired-examples-and-a-blind-rubric"></a>
### Build paired examples and a blind rubric

For your own voice, collect pairs: the rough version you received or wrote first, and the version you approved. Finished texts without their source teach a model to write *like* you about anything, which includes things that did not happen.

- Use writing you own or may use, with secrets and other people's details removed.
- Keep what changes the wording, such as the channel or the reader, as part of the input.
- Mark uncertain facts as uncertain on both sides.
- Put awkward cases in on purpose: missing information, a refusal to promise, two facts that conflict.
- Write down why you approved a version. Keep it as a note for people; it need not be a target.

A program can check numbers, names and format. It cannot tell you whether a paragraph sounds like you. For that, use a **blind comparison**: show two versions of the same input in random order, hide which is which, and ask two questions separately, in this order. Are all facts kept and none added? Only then: which do you prefer, or is it a tie? A preferred version that adds a promise has failed.

```bash
python blind_review.py make --a base.jsonl --b tuned.jsonl \
  --input data/updates_test.jsonl --out review
python blind_review.py score review
```

The first command writes a sheet to fill in and a separate key. A model can help you judge thousands of pairs, but compare it with your own judgment on fifty first. Model judges have tastes too, often for longer answers.

The receipts in this chapter come from programmed checks. No person rated the notes.

Before moving this adapter recipe to another model, check its assistant boundary and the layers that actually received updates. {{Ch:cross-family-adaptation}} gives you a three-family trial.

<a id="exercises-adapters"></a>
## Try it

1. Before running it, predict what rank 1 scores on the validation jobs. Then try `python compare_updates.py rank --out runs/rank --seeds 1`.
2. Add to `updates.py` a message type that states two conflicting plans, and decide what the right note is. Test the adapter you already have. Then add 20 such examples to the training set and test again. What must stay out of the training set?
3. Remove every message with a corrected number from the training set and keep 400 rows. Predict which score falls and which do not.
4. The shortcut does not need text. A classifier sorts photos of parts into "good" and "damaged", and all the damaged ones were photographed on the returns desk. What will it learn, and which test would show it?

**Checkpoint.** You can say why you are training instead of prompting, show the exact tokens that are graded, and name one regularity in your examples that you did not intend.
