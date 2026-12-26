<a id="sequence-training"></a>
# Control what a sequence model learns from

Your model trains on windows of plain text, all the same length, and learns from every byte. Real training data is less tidy. Examples have different lengths. Some of the text is a question you want read but not imitated. Short documents are packed together to save time, and long ones are cut.

Each of those steps can go wrong without an error message. The loss still falls. This chapter makes five such mistakes on purpose, so that you can recognize them by their numbers.

> **Principle.** For every token, two questions have separate answers: *who may read it*, and *is the model graded on predicting it*. The attention mask answers the first. The loss mask answers the second. The loss you see is an average, and it means nothing until you know what was counted.
>
> **Use it when** you prepare sequences for training: chats, documents, event logs, music. **It misleads when** you check the masks by looking at the loss. The worst of these mistakes make the loss better.

<a id="attention-masks-and-loss-masks-solve-different-problems"></a>
## Two masks, two jobs

Here is a tiny training example. Each column is one position. The model reads the top row, and is trained to predict the row under it.

| | | | | | |
|---|---|---|---|---|---|
| Input | `Color?` | `Answer:` | `blue` | `END` | `PAD` |
| Next token | `Answer:` | `blue` | `END` | | |
| May be read by later positions | yes | yes | yes | yes | no |
| Graded | no | **yes** | **yes** | no | no |

An **attention mask** controls reading. The causal mask blocks later positions. A padding mask blocks positions that exist only to make the batch rectangular.

A **loss mask** controls grading. The question "Color?" must be readable, or the model cannot answer it. You do not want to train the model to invent questions, so predicting it earns no loss. Libraries mark ungraded targets with a special value, usually `-100`, which the loss function skips. [F13](#source-f13) It goes in the targets only. It is not a token and must never reach the input.

The two are independent. A batch can have a perfect attention mask while its loss mask grades the user's questions and ignores the replies.

Look at the last graded cell: after `blue`, predict `END`. That is how a model learns to stop.

<a id="run-the-masking-checks"></a>
## Make the mistakes

```bash
python examples/tiny-transformer/masking_checks.py --output runs/masking
```

It uses the text from {{ch:mini-language-model}}, trains two very small models on your CPU, and prints one line per check. This is what our run gave:

{{receipt:masking-checks}}

Each section below explains some of those rows.

<a id="a-leaked-future-token"></a>
## A leaked future token

The script trains the same model twice. The second time, its attention mask allows everything, so each position except the last can see the token it is asked to predict.

The logged loss of the leaky model is {{m:masking-checks:leaky_logged}}. The honest one has {{m:masking-checks:causal_logged}}. If you choose by that number, you choose the broken model.

Then the script asks both to predict the next byte at every eighth prefix length when the text really ends there, as it does in use. The honest model scores {{m:masking-checks:causal_honest}}, about what it did before. The leaky one falls to {{m:masking-checks:leaky_honest}}. A blind guess among 256 bytes scores 5.55.

The result fits copying from the right. Logged loss averages all positions. To isolate the effect of hiding the suffix, compare both scores at the same sampled positions.

Change later token IDs and compare earlier scores. With the causal mask the change was {{m:masking-checks:causal_past}}, without it {{m:masking-checks:leaky_past}}. For a causal regression test disable dropout, including functional attention dropout. In evaluation mode repeat the unchanged input first. Set and record a tolerance for that backend and precision before editing. [U10](#source-u10)

The same leak appears wherever a sequence has a direction: a forecast with a feature computed from the whole day, a heart signal smoothed over future samples.

<a id="the-count-behind-the-average"></a>
## The count behind the average

The training loss is an average over graded tokens. So the denominator is the number of *graded tokens*, and as soon as lengths differ, the number of examples is no substitute.

Two microbatches, accumulated into one update:

| | Graded tokens | Mean loss | Summed loss |
|---|---:|---:|---:|
| First | 100 | 2.0 | 200 |
| Second | 1,000 | 1.0 | 1,000 |
| **Average of the two means** | | **1.50** | |
| **Total loss / total tokens** | 1,100 | **1.09** | 1,200 |

Averaging the means gives each microbatch the same say, so a token in the short one counts ten times as much as a token in the long one. Often the short batch holds the short answers, and the model is quietly trained to care most about those.

The fix is to divide every summed loss by the count of the *whole* update:

```python
total = sum(count_graded(batch) for batch in microbatches)
if total == 0:
    raise ValueError("no graded tokens")
for batch in microbatches:
    (summed_loss(batch) / total).backward()
optimizer.step()
```

The script compares both with a single big batch of the same 1,100 bytes. Averaging the means gave a gradient that was off by {{m:masking-checks:mean_of_means}} of its length. With the shared count, the error was {{m:masking-checks:token_count}}.

You may want equal weight per example rather than per token. That is a fair choice for some jobs. Make it on purpose, and write down which average your loss is. The trainer of {{ch:mini-language-model}} divides by the number of microbatches, and gets away with it because every window has the same number of targets.

Two more things the count tells you:

- **Zero is possible.** With all targets ignored the mean loss was `{{m:masking-checks:empty_loss}}`. That scalar alone tells you neither the gradient nor the new weights. Skip both optimizer and schedule for an empty update. An empty microbatch can contribute zero summed loss to a valid update. [U11](#source-u11)
- **Speed needs a unit.** "Tokens per second" may count padding, questions, or only graded tokens. Log graded tokens and total positions separately.

<a id="padding-with-the-end-token"></a>
## Padding with the end token

Many tokenizers have no padding token, so people pad with the end token. Then this line looks reasonable:

```python
targets[targets == end_id] = -100      # wrong
```

It removes the padding from the loss. It also removes the one real end token after each answer. In a batch of three answers, {{m:masking-checks:ends_equality}} end tokens were still graded. With a mask built from the true lengths, there were {{m:masking-checks:ends_length}}.

Masking real stops removes their supervision. Check whether generation actually runs on. Build masks from lengths.

<a id="packing-and-truncation-are-modeling-decisions"></a>
## Packing

Padding wastes work. If answers are 30 tokens and the window is 512, most of the batch is empty. **Packing** puts several short examples into one window.

Now a token in the second document can look back into the first. You must decide whether that is acceptable. For the plain text stream of the last project it was: the model learns to continue a stream. For independent examples it is not, because it trains on neighbors that will not be there in use. They might even give away the answer.

Separate documents need two changes:

- **The attention mask becomes a row of triangles.** A position reads earlier positions *of its own document* only.
- **The positions start again at 0** for each document.

For a document of 3 tokens followed by one of 2:

```text
        may read            position
A1   1 0 0 | 0 0               0
A2   1 1 0 | 0 0               1
A3   1 1 1 | 0 0               2
     -------------
B1   0 0 0 | 1 0               0
B2   0 0 0 | 1 1               1
```

There is an exact test: a packed document must get the same scores as it does alone. The script packs two pieces of text and compares the second with itself unpacked. The largest change in any score:

| What was done | Largest change |
|---|---:|
| Causal mask only | {{m:masking-checks:packed_causal}} |
| Document mask, positions run on | {{m:masking-checks:packed_mask}} |
| Document mask, positions restart | {{m:masking-checks:packed_both}} |

The middle row is the one people miss. The mask is right, and the model still sees a document that begins at position 64. The last row is rounding error.

On supported hardware, PyTorch variable-length attention accepts cumulative sequence boundaries. That can save building the square mask. Still test causality, positions and which targets are graded at each join. [U12](#source-u12)

With rotary positions the middle row would look better, because attention then depends on the distance between two positions, which stays the same. Test your own model and find out. Also check the join: the last token of one document must not be graded on predicting the first token of the next.

<a id="cutting-long-examples"></a>
## Cutting long examples

A length limit has to drop something. Which end you cut decides which mistake you make. The script cuts every record of the household text to 128 bytes and looks at the color question at its end:

| Keep | Color answer still there | Color in the record still there |
|---|---:|---:|
| The first 128 bytes | {{m:masking-checks:cut_the_end_answer}} | {{m:masking-checks:cut_the_end_evidence}} |
| The last 128 bytes | {{m:masking-checks:cut_the_start_answer}} | {{m:masking-checks:cut_the_start_evidence}} |

Cutting the end can remove every target. Cutting the start can leave the answer without its evidence. Check accuracy and confidence separately before drawing conclusions about guessing. See {{ch:mini-language-model}}.

So count before you train. How many examples exceed the limit? How many graded tokens survive? In how many is the evidence gone? Then drop the examples, split them where it makes sense, or pay for a longer window with the arithmetic of {{ch:memory-and-compute}}.

<a id="inspect-one-batch"></a>
## Read one batch before every new run

Take one batch, after all the processing, and print for each position: the decoded token, its position number, its document number, and whether it is graded. Then check:

1. The graded text, decoded by itself, is what you want the model to produce, including the end token.
2. No row has zero graded tokens.
3. Changing a late token leaves earlier scores alone.
4. A packed document scores the same as it does alone.
5. The number you divide by is the number of graded tokens in the whole update.

It takes ten minutes, and it is the cheapest debugging in this book.

<a id="sequence-training-exercises"></a>
## Try it

1. Three microbatches have 10, 10 and 980 graded tokens and mean losses 4.0, 4.0 and 1.0. Calculate the average of the means and the average over tokens. Which one would worry you more on a loss curve, and which describes the batch?
2. In `packing_errors`, compare the leading document. Set `alone = model(first[None])[0]` and `tail = slice(0, len(first))`. Predict all three numbers first. Swapping arguments alone still tests the trailing document.
3. You train on weekly records from many machines: temperature every minute, with a repair marked now and then. You want to predict a failure in the next hour. What is a "document"? What is graded? Name one feature that would leak the future.
4. A trainer divides by the number of *positions* in the update, ungraded ones included. The gradient still points in the right direction. So what is different, and when would it matter?

<a id="sequence-training-checkpoint"></a>
## Checkpoint

For any position in your batch you can say who may read it, whether it is graded, and what the loss is divided by. You have one test that catches a leaked future, and one that catches a leaking neighbor.
