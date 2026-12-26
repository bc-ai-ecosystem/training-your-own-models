<a id="train-a-miniature-language-model-from-random-weights"></a>
# Project: train a miniature language model from random weights

You are going to train a transformer that starts with random numbers and ends up writing, and answering questions about, a small world of lamps, clocks and rooms.

The training will go well either way. The loss will fall from 5.6 to about 0.2, the text will look right, and in one of the versions the model will be guessing half of its answers. The loss will not tell you which version. This chapter is about finding out.

> **Principle.** A model can only use what is inside its input. Measure the distance from the evidence to the answer, and make the input longer than that, before you train.
>
> **Use it when** an answer depends on something earlier: a fact in a document, a reading an hour ago, an object at the edge of a crop. **It misleads when** you take it as a promise. Evidence inside the window *can* be used. Whether it *is* used, you find out by scoring answers.

<a id="what-this-category-does"></a>
## What a small generative model is good for

A generative language model continues a sequence. That suits jobs whose output varies in length and wording: drafting a message, filling in a structured record, proposing a call to a tool that another program checks. If the output is one label from a short list, train a classifier. It is smaller and easier to score.

The model here has about 850,000 parameters and will know nothing except its little world. That is its advantage. When it fails, you can find the reason.

<a id="first-generate-the-raw-material"></a>
## Generate the raw material

```bash
python examples/tiny-transformer/make_data.py --output data/tiny-text
```

Open `train.txt`. Every record looks like this, with values drawn at random:

```text
Record item0042: the blue lamp is in the office. Its switch is on.
Question: Where is item0042? Answer: the office.
Question: What color is item0042? Answer: blue.
```

There are 800 records for training, 200 for validation, 200 for testing. An item number never appears in two splits, so on validation the model cannot have memorized "item0042 is in the office". It has to read the record.

There are five colors, four objects, four rooms. That is tiny: 133,000 bytes of training text. It is enough to teach one relationship and to check it.

<a id="why-this-architecture-needs-this-kind-of-data"></a>
<a id="count-the-distance-first"></a>
## Count the distance first

The model reads bytes and predicts the next byte. It sees a fixed number of bytes back, its **context**. Here is that record with the distances marked, from the first letter of the evidence to the place where the model must write the answer.

![The three lines of one record drawn as a strip of bytes. From the color word to the color answer it is 137 bytes; from the room to the room answer 67. A window of 128 bytes ending at the color answer starts after the color word. A window of 192 bytes covers it.](assets/figures/context-window.svg)

Over all combinations of colors, objects and rooms:

| Question | Distance from evidence to answer |
|---|---:|
| Where is it? | 65 to 69 bytes |
| What color is it? | 131 to 142 bytes |

A context of 128 sounds generous. When this model has to name a color, its window begins after the color word. In the shortest records, the word's last letter is 129 bytes back. **It misses by one byte.**

The first edition of this book used 128, warned in general that a context can be too short, and did not notice that its own model could not answer half of its questions. Nobody saw it, because the loss looked fine.

<a id="why-the-loss-looks-fine"></a>
### Why the loss looks fine

Five equally likely colors cost ln 5 = 1.61 nats for the whole word. Blue and black share an initial, so the first letter costs about 1.33 nats and later letters settle the remaining 0.28. Reading the record could save that cost once in about 166 bytes. The average saving per byte is

```text
1.61 / 166 ≈ 0.01 nats per byte
```

A perfect reader and a uniform guesser differ only in the second decimal place of loss, yet the guesser gets just one color in five right on average.

So the project scores what you want: **whole answers, exactly right, about items it has never seen.**

<a id="install-only-the-small-project-environment"></a>
<a id="run-a-smoke-test-on-the-cpu"></a>
## Test the machinery on the CPU

The project needs PyTorch, installed as in {{title:workspace}}, and downloads nothing. First the tests, then a run that is far too small to be useful:

```bash
python -m unittest discover -s examples/tiny-transformer

python examples/tiny-transformer/train.py \
  --data data/tiny-text --output runs/byte-smoke \
  --steps 20 --warmup 2 --eval-every 10 \
  --width 32 --layers 2 --context 32 --batch-size 2
```

The tests check, among other things, that later bytes cannot influence earlier scores, and that a run stopped halfway and resumed ends with exactly the same weights as one that was never stopped. From the small run, expect a finite loss and a `checkpoint.pt`. Do not expect sense.

<a id="understand-the-model-one-piece-at-a-time"></a>
## The model

`model.py` is the machine of {{ch:sequence-models}} in under 100 lines. Match them up as you read:

- 256 byte values, each with a row of 128 numbers. The same table scores the output.
- One learned row for each position in the window. This is why the context is part of the model's shape, and why you cannot make it longer after training.
- Four blocks: causal attention with 4 heads, then an MLP four times as wide.
- Normalization, and 256 scores at every position.

It is a teaching model. Current large models differ in the tokenizer, positions, normalization and attention layout.

Training takes random windows from the text. A window may start in the middle of a record. For one continuous stream that is fine; {{ch:sequence-training}} deals with documents that must be kept apart.

<a id="move-the-same-pipeline-to-the-gpu"></a>
## Run the experiment

Across five contexts and three seeds each, we hold updates and target bytes per update (3,840) fixed. The number of windows, learned position table and validation reset points change too. For a closer loss comparison, score identical target positions with each context ending just before the target.

```bash
python examples/tiny-transformer/context_experiment.py \
  --output runs/context --device cuda
```

This trains 15 models. On a CPU, start with `--contexts 128 192 --seeds 1` and let it run while you do something else.

**Predict first.** From the distances above: at which of the lengths 48, 96, 128, 160 and 192 will the model learn rooms? At which will it learn colors? What does a pure guess score?

{{receipt:byte-model-context}}

![Exact answers against context length. Room answers are near one quarter at 48 bytes and at 100% from 96 bytes. Color answers stay near one fifth up to 128 bytes and jump at 160 and 192.](assets/figures/context-accuracy.svg)

**The pencil was right.** Rooms need 65 to 69 bytes: guessed at 48, learned at 96. Colors need up to 142 bytes: guessed at 128, learned at 160. With a context of 128 the model got {{m:byte-model-context:room_128}} of the rooms and {{m:byte-model-context:color_128}} of the colors. Same model, same training, same text.

**The loss never said so.** It improved more from 96 to 128 bytes than from 128 to 160: from {{m:byte-model-context:loss_96}} to {{m:byte-model-context:loss_128}} and then {{m:byte-model-context:loss_160}}. The first step taught the model nothing about colors. The second took it from guessing to knowing. A longer window makes many bytes easier, probably the repeated item numbers most of all, and the colors disappear in that average.

**In reach is not the same as learned.** The box in the receipt tells of our first settings, which left all three models with context 160 guessing. In a window of 160 bytes, a color answer has its evidence in view only when it falls in the last 20 positions or so. Most windows teach nothing about colors. At 192 it is the last 50. Give the evidence some room, and look at the answers before you stop.

<a id="evaluate-the-behavior-you-actually-want"></a>
## Train one model and score it properly

```bash
python examples/tiny-transformer/train.py \
  --data data/tiny-text --output runs/byte --device cuda

python examples/tiny-transformer/score_answers.py runs/byte/checkpoint.pt
```

The defaults are the winning setting: context 192. The second command scores the validation split. Next to the model it prints baselines, because a number needs something to stand beside:

- **Counting.** Count next bytes given zero, one or four previous bytes, then predict from the counts.
- **The commonest answer.** Say the same color every time.

When you have finished making choices, and only then, score the test split once:

```bash
python examples/tiny-transformer/score_answers.py runs/byte/checkpoint.pt \
  --final-test --output runs/byte-test
```

{{receipt:byte-model}}

We skip the first two records for context. That leaves 396 questions per 200-record split, 198 of each kind. The model answered {{m:byte-model:room_accuracy}} of the room questions and {{m:byte-model:color_accuracy}} of the color questions about items it had never seen. The counting baselines show how much of the loss is mere spelling: four bytes of memory already bring it down to {{m:byte-model:count4_loss}}.

<a id="did-it-learn-the-rule-you-meant"></a>
### Did it learn the rule you meant?

Look at the last two rows. They come from a test the training text never contained: two records in a row, then a question about the *first* one. Of 200 draws, 156 had different rooms and entered this probe.

In {{m:byte-model:older_nearer}} of the cases the model gave the room of the second. In training, the right record was always the nearest one. "Copy the nearest room" and "find the item, then copy its room" gave the same answers, and nothing told the model which one you meant.

This is a **shortcut**. It is not a bug in the training. The data allowed two rules, and the scores you had looked at could not tell them apart. To find a shortcut, write a few cases where it gives the wrong answer.

And keep the whole thing in proportion. Ten lines of ordinary code would answer these questions perfectly. The transformer is here so that you could watch it learn, not because the job needs one.

<a id="every-training-control-in-this-project"></a>
## The controls

`python examples/tiny-transformer/train.py --help` lists them all. The ones that shape this model:

| Option | What it sets |
|---|---|
| `--context` | Bytes the model can see. Also the size of its position table. |
| `--width`, `--layers`, `--heads` | Numbers per position, blocks, attention heads. Width must be divisible by heads. |
| `--batch-size`, `--accumulation` | Windows per microbatch, microbatches per update. |
| `--steps`, `--warmup`, `--learning-rate` | Updates, updates spent speeding up, top speed. After the warm-up the rate falls along a curve to a tenth. |
| `--dropout`, `--weight-decay` | Two ways to discourage memorizing. |
| `--bf16` | Calculate in BF16. The stored weights stay FP32. Worth trying on larger models. |

{{Ch:training-loop}} explains what the optimizer settings do. These values work for this model. They are not a recipe for fine-tuning a pretrained one.

Each evaluation adds one line to `metrics.jsonl`: `step`, `time`, both losses, the learning rate and a few more, all plain numbers. Any plotting tool can read it.

<a id="inference-on-the-cpu-and-gpu"></a>
## Let it write

```bash
python examples/tiny-transformer/use_model.py runs/byte/checkpoint.pt \
  --prompt "Record item9999: the red lamp is in the hall."
```

The same file works with `--device cuda`. Add `--temperature 0.8` for variety. The two devices round differently in the last digits, so with a temperature the same seed can give different text on each.

This program calculates the whole window again for every byte. That is simple and slow. Real servers use a KV cache.

<a id="checkpoint-recovery-and-limits"></a>
## Stop and resume

`checkpoint.pt` holds more than weights: the optimizer state, the update number, and the state of the random number generators. All of them are needed to continue as if nothing had happened. To resume, repeat the original command and add `--resume runs/byte/checkpoint.pt`. The script refuses if the data or a setting that matters has changed.

"More updates" is not a resume. The learning rate follows a curve over the planned number of updates, so a longer plan is a new run. Exact continuation also needs the same PyTorch version and hardware. {{Ch:run-records}} has more on this, and on loading only files you trust.

<a id="exercises-5"></a>
## Try it

1. In `make_data.py`, swap the two questions, so that the color is asked first. Work out both distances. Then predict which answers a context of 128 gets right, and train it to check.
2. Two training runs show each model the same number of bytes. The first uses twice the width. The second uses the normal width and half the batch size, and so makes twice as many updates. Predict which one learns colors sooner, and compare exact answers, time and memory.
3. You predict tomorrow's river level from the last 48 hourly readings. Rain in the mountains takes three days to arrive. What will your loss look like, what will the model get wrong, and what would you change: the model, the training time, or the input?
4. In `make_data.py`, put two records before each room question. Ask about either item equally often in the same format. Work out the distance and choose a context. Predict the two-record probe score and test both distances separately.

After that, try a small collection of text you wrote or may use. Split it by document. Before you train, write down one question that a reader of the text could answer, and the distance from its evidence to its answer.

<a id="mini-language-model-checkpoint"></a>
## Checkpoint

You have trained a language model from nothing. You can say how far back its evidence lies and whether its window reaches it, and you can name the number that proves it answers rather than guesses.
