<a id="scale-a-working-experiment-toward-one-billion-parameters"></a>
# Scale one question at a time

Your transformer has nearly learned its little book by heart. Would a wider one read the next book any better?

> **Principle.** Change one dimension of capacity and keep the exam and the training budget fixed.
>
> **Use it when** deciding where to spend the next hour. **It misleads when** you forget to say whether the budget is hours, updates or examples.

<a id="the-next-experiment-should-answer-one-question"></a>
## Give it something it cannot learn

Read `A A C C F F`. After the first A comes another A. After the second A comes a fresh uniform draw from eight letters. Even a reader who knows the rule gives C only one chance in eight.

With equal numbers of copies and draws, the ideal average loss on new strings is (0 + ln 8) / 2, about 1.04. A model can do better on the strings on your desk. It only has to remember which guesses came true.

<a id="a-realistic-ladder-of-model-sizes"></a>
<a id="do-not-scale-all-costs-at-once"></a>
## Widen one block

```bash
cd examples/scaling
python widths.py --out widths
```

We borrow the byte transformer from {{ch:mini-language-model}}. One block, four heads, no dropout. Each of 16 strings has 17 bytes, so shifting for prediction gives 16 targets. Show the same batch 150 times. That buys 38,400 predictions and precisely 16 strings.

Repeat for three seeds. Each width gets the same training strings for a given seed and the same 256 fresh validation strings throughout. Average the final losses. The rate counts predicted bytes during updates, including the first update.

| Width | Trainable parameters | Training loss | Validation loss | Bytes per second |
|---:|---:|---:|---:|---:|
| 16 | {{m:scaling-curve:parameters16}} | {{m:scaling-curve:train16}} | {{m:scaling-curve:val16}} | {{m:scaling-curve:bytes/s16}} |
| 32 | {{m:scaling-curve:parameters32}} | {{m:scaling-curve:train32}} | {{m:scaling-curve:val32}} | {{m:scaling-curve:bytes/s32}} |
| 64 | {{m:scaling-curve:parameters64}} | {{m:scaling-curve:train64}} | {{m:scaling-curve:val64}} | {{m:scaling-curve:bytes/s64}} |
| 128 | {{m:scaling-curve:parameters128}} | {{m:scaling-curve:train128}} | {{m:scaling-curve:val128}} | {{m:scaling-curve:bytes/s128}} |

{{receipt:scaling-curve}}

The extra weights helped answer yesterday's questions. The fresh draws still came from a hat. A confident wrong guess costs more than the honest one in eight. I would try fresh strings before another width. We kept one learning rate and one stopping time. We did not find the best settings for each width or test the fresh-data remedy.

<a id="one-billion-is-a-project-boundary-rather-than-a-magic-number"></a>
<a id="what-the-three-billion-ceiling-actually-means"></a>
<a id="build-a-measured-budget-before-committing"></a>
## Three lines in your budget

**Fit.** For this model, vocabulary V, context T, width d and L blocks give `Vd + Td + L(12d² + 9d) + 2d` distinct parameters. The input and output share a table. At V = 256, T = 512, d = 1,792 and L = 24 that is about 927 million. This is arithmetic. Use {{ch:memory-and-compute}} to price a complete update and measure the peak at the needed length. Loading three billion frozen four-bit weights settles a different question.

**Throughput.** Divide planned predictions by measured predictions per second and add evaluation, saving and recovery. At an imaginary 2,000 per second, 20 million take 10,000 seconds before those extras. With masked answers count both processed and supervised tokens.

**Signal.** Count independent examples too. If the clue comes 2,000 tokens before the answer, a 128-token run can be cheap and quite useless.

<a id="three-different-meanings-of-full-training"></a>
<a id="compare-scratch-training-with-adapting-a-finished-model"></a>
<a id="understand-what-a-public-training-process-really-demonstrates"></a>
## What did you start with?

Full fine-tuning changes all the weights of a model that already learned something. Training from scratch starts with random weights. Continued pretraining starts with learned weights and gives them more prediction practice. Record the starting checkpoint as well as total and trainable counts.

For a rough dense transformer estimate, multiply six times the parameter count times the number of training tokens [L54](#source-l54). A billion parameters and 20 billion tokens give about 1.2 × 10²⁰ operations. Even at an assumed sustained 50 trillion per second that is about 28 days. Attention and repeated computations can change the estimate. See the [script audit](#audit-a-public-fine-tuning-script-before-running-it) before borrowing a public budget.

<a id="a-scaling-experiment-worksheet"></a>
<a id="a-stop-rule-that-matches-the-experiment"></a>
## Write down what would make you stop

In the Rheon lab, going from 256 to 1,024 training simulations at 10,000 updates cut median validation equation error by 15.5% and increased the worst error by 9.9%. One seed. If every proposal has to pass, a better median cannot sign the release [S73](#source-s73).

In another pilot, a model with history took longer to cross an error limit than the frozen baseline. In the larger comparison it crossed sooner on average. The cases changed too. This tells you why to repeat a pilot ranking, very little about real water [S74](#source-s74), [H03](#source-h03).

Before the next run, write the change, shapes, data split, budget, peak memory limit, score to beat and worst error you can accept. Stop at the budget. Keep the test set closed until you have picked a candidate.

<a id="exercises-10"></a>
## Try it

1. Predict the effect on the block term of doubling width. Compare with doubling depth.
2. Predict how many new speakers you get by showing each of 30 recordings four times. Which count belongs in the time estimate?

<a id="scaling-checkpoint"></a>
## Checkpoint

You can price a larger run and name the held-out result that would pay for it.
