<a id="read-and-control-the-training-loop"></a>
# Read and control the training loop

You have a dataset, a loss and a network. You start training and get a column of numbers. Are they good? If they are not, there are thirty settings you could change, and most of them are not the problem.

This chapter gives you an order to work in: prove the loop can learn at all, find a learning rate, and only then tune anything else. It uses a toy problem that trains in under a second on a CPU, so that you can make every mistake quickly.

> **Principle.** Check the machinery before you tune it. A loop that cannot memorize 32 examples has a bug, and no setting will repair it.
>
> **Use it when** you start any new network, dataset or loss. **It misleads when** you stop there. Memorizing a batch shows that the gradient flows. It says nothing about whether the labels are right or the model works on new data.

<a id="inspect-one-update-before-tuning-a-hundred-settings"></a>
## Inspect one update

The toy problem is three spiral arms on a plane. Two numbers in, one of three classes out, and no straight line will separate them. The network has two hidden layers of 64 units. Open `examples/foundations/spirals.py` and find these five lines in `fit`:

```python
logits = model(x[rows])                  # forward: [batch, 3]
loss = F.cross_entropy(logits, y[rows])  # one number, averaged over the batch
opt.zero_grad()
loss.backward()                          # a gradient for every parameter
opt.step()                               # the update
```

Before you train any network for longer than a minute, print these once and check them against what you expect:

- The shape and dtype of the input, the output and the target
- One decoded example: the actual input, beside the actual label
- The first loss. Before training, a classifier with K classes should cost about ln K: 0.693 for two, 1.099 for three, 2.303 for ten. Far above that means it starts out confidently wrong. Far below means the answer is leaking in
- The number of parameters that will be trained, and that each of them has a gradient which is finite and not all zeros

<a id="what-is-the-average-over"></a>
### What is the average over?

The loss you see is a mean, so ask what it is a mean of. Take two batches. The first has 2 examples with a mean loss of 3.0. The second has 8 examples with a mean loss of 1.0. The mean of the two means is 2.0. The mean over the ten examples is (2 × 3.0 + 8 × 1.0) / 10 = 1.4.

Neither is wrong, but they are different numbers and they train different models. In the first, each example in the small batch counts four times as much as one in the large batch. This happens in practice with the last, short batch of a validation set, which is why the scripts here add up losses and divide by the count at the end. With text, where examples have different lengths, it matters all the time. {{Ch:sequence-training}} deals with that.

<a id="overfit-one-batch-first"></a>
## Overfit one batch first

Take 32 examples and train on the same 32 again and again. A healthy network of any reasonable size should drive the loss to almost zero. It is allowed to memorize: that is the test.

Now break the loop on purpose, four ways:

```bash
python examples/foundations/one_batch_check.py --out runs/one-batch
```

- **Softmax twice.** The network's scores go through softmax before a loss that applies softmax itself. A very common bug, because both halves look right on their own
- **Gradients never cleared.** Each update uses the sum of all gradients so far
- **Last layer only.** The optimizer was handed one layer's parameters instead of the whole model's
- **Labels shuffled.** Inputs and labels were sorted differently somewhere, and no longer belong together

Which of the four will the one-batch check catch? Decide before you look.

{{receipt:one-batch-check}}

The healthy loop ends at {{m:one-batch-check:healthy_loss}}. Three of the bugs are caught: their loss stops well above zero, and you know something is wrong after a second of training.

**Softmax twice** deserves a closer look, because the loss curve gives it away exactly. The loss's own softmax now receives numbers between 0 and 1. The best it can be handed is 1 for the right class and 0 for the other two, and that gives a probability of e / (e + 2) = 0.58. So the loss can never go below ln(1 + 2/e) = 0.551, however long you train. Most of the ten runs stick a little higher, near 0.61, with two of the 32 examples on the wrong side. Once the network is sure of a wrong answer, its softmax is almost flat there, and hardly any gradient is left to bring it back. A loss that settles on a floor you can compute is a clue. Work out what the floor would be for the mistake you suspect.

Now look at that bug's accuracy after normal training: {{m:one-batch-check:double_softmax_acc}}, as good as the healthy loop. On this easy problem the picked classes come out right. Only the loss tells you, and if you had watched accuracy alone you would have shipped it, with probabilities that mean nothing.

**Shuffled labels** pass the check. The network memorizes 32 wrong labels as happily as 32 right ones. Then it scores {{m:one-batch-check:shuffled_labels_acc}} on validation, where guessing gets about 0.33. The one-batch check cannot see this. Reading ten decoded examples with their labels can, which is why that is on the list above.

<a id="what-the-loss-curve-tells-you"></a>
## What the loss curve tells you

| You see | Suspect first |
|---|---|
| Flat at ln K from the start | No gradient is reaching the parameters, the learning rate is far too small, or the inputs do not contain the answer |
| Falls, then flat well above zero on one repeated batch | A wrong loss, frozen layers, or a model that cannot express the answer |
| Jumps up and does not come back, or becomes `nan` | Learning rate too high, or a broken example |
| Training falls, validation falls with it | Keep going |
| Training falls, validation turns and rises | Overfitting: stop there, then look at the data |
| Validation far better than training | Regularization that is only active in training, or examples shared between the sets |
| Repeating saw-tooth | Data that is not shuffled, or one odd group of examples |

A batch loss is noisy because each batch is different. Plot an average over the last few dozen updates, and use the validation loss for decisions. {{Ch:diagnosis}} takes over when the table does not settle it.

<a id="learning-rate-and-schedule"></a>
## Learning rate and schedule

The learning rate is the first setting to tune and often the only one that needs it. Too low and the run is over before the model has learned much. Too high and each step lands somewhere the gradient never described.

Try a wide range, spaced by multiplying: 0.0001, 0.001, 0.01. Stepping by adding wastes most of the trials at one end.

```bash
python examples/foundations/learning_rate_sweep.py --out runs/lr-sweep
```

Guess first: across how many powers of ten will this network train well?

{{receipt:learning-rate-sweep}}

![Accuracy is low at both ends of the range and flat and high in the middle, with wide spread between random starts at the high end](assets/figures/learning-rate-sweep.svg)

With a constant rate, everything from 0.001 to 0.1 works: two powers of ten. That is typical of a small, easy problem, and it is why a coarse sweep is enough. Do not spend trials choosing between 0.01 and 0.012.

The two ends fail differently. **Too low**, the loss falls smoothly and is simply unfinished. At 0.00001 the network has hardly left its starting point. **Too high**, the loss jumps about and the results are a lottery: at a rate of 1, the worst of five starts got {{m:learning-rate-sweep:constant_1_worst}} and the best {{m:learning-rate-sweep:constant_1_best}}. Anyone who tried only the lucky start would call that rate fine. When repeating a run changes the answer a lot, try a lower rate. And if your best rate is the lowest or highest one you tried, you have not found the best rate. Widen the range.

A **schedule** changes the rate during the run. The common shape has two parts. **Warm-up** climbs from near zero over the first few percent of the updates, while the optimizer's running averages are still based on very few batches. **Decay** then lowers the rate, often along a cosine curve, so that the last updates are small enough to settle.

In the sweep the scheduled runs reached {{m:learning-rate-sweep:cosine_0.03}} at their best against {{m:learning-rate-sweep:constant_0.03}} for a constant rate, and they still worked at 0.3, where the constant rate was slipping. They did worse at 0.001, because a decaying rate covers only about half the distance. So sweep again after you add a schedule. None of this is free of the toy: the direction is common, the size is this problem's.

A schedule is defined over a number of updates. If you extend a finished cosine run from 1,000 to 2,000 updates, the rate at update 900 is no longer what it was. That is a new experiment, not a continuation.

<a id="optimizer-parameters"></a>
## The optimizer

Plain gradient descent uses one learning rate for everything. **AdamW** keeps two running averages per parameter, one of recent gradients and one of their squares, and divides the first by the square root of the second. Parameters with small gradients and parameters with large ones then move at a similar pace. It is a good default, and most of the projects here use it. [F02](#source-f02)

Its settings, in the order you are likely to touch them:

- **Weight decay** pulls every parameter slightly toward zero at each update. 0.01 is PyTorch's default. Many recipes leave biases and normalization layers out of it
- **beta1 and beta2** set how long the two averages remember. The defaults are 0.9 and 0.999. Leave them alone at first
- **epsilon** keeps the division from blowing up when the second average is near zero

A learning rate only means something together with its optimizer. Run the same sweep with plain gradient descent, here called SGD, and the good range moves up: 0.3 is the best constant rate, and 0.001, which was fine for AdamW, learns almost nothing. The receipt for that sweep is below.

{{receipt:learning-rate-sweep-sgd}}

So a recipe that says "learning rate 0.001" without naming the optimizer has told you very little.

**Gradient clipping** shortens the gradient when its total length passes a limit, keeping its direction. It protects a run from one bad batch. Log the length before clipping. Frequent clipping limits the gradient norm. Check the actual parameter changes too, since AdamW rescales each coordinate using its history.

<a id="batch-size-is-a-statistical-and-systems-choice"></a>
## Batch size

A batch is the group of examples behind one update. A larger one gives a steadier gradient and keeps the GPU busier. It also uses more memory and gives you fewer updates per pass through the data.

Start with the largest batch that fits with room to spare, then leave it. When you change it, the good learning rate moves too, so sweep the rate again before you conclude anything. If the batch you want does not fit, you can add up gradients over several smaller ones. That is **gradient accumulation**, and {{ch:sequence-training}} covers it.

<a id="epochs-steps-and-stopping"></a>
## Epochs, steps and stopping

A **step** is one update. An **epoch** is one pass through the training set. With 10,000 examples and a batch of 20, an epoch is 500 steps. Say which one you mean, and report steps when you compare runs with different batch sizes.

More steps improve the fit to the training set and can harm the fit to everything else. **Early stopping** keeps the checkpoint with the best validation score and gives up after a set number of checks without improvement. Decide that number, and the smallest improvement you would care about, before the run. With a small validation set the score wobbles, and a rule that reacts to every wobble picks a lucky moment, not a good model.

<a id="dropout-and-other-regularization"></a>
## Regularization

Anything that makes memorizing harder, so that the model has to find something more general, is **regularization**. In rough order of usefulness:

- **More independent examples.** Nothing below competes with this
- **Augmentation**: changed copies of the inputs whose label stays true. Mirroring a photo of a screw is fine. Mirroring a photo of the letter b is not. The test is always whether the label survives
- **Stopping early**, as above
- **Weight decay**
- **Dropout**: switch off a random fraction of the activations at each training update. It must be off when you evaluate, and `model.eval()` does that. Forgetting it gives different answers for the same input and a validation score that is worse than it should be

Add one when you see training and validation separate, and not before. None of them can repair wrong labels.

<a id="precision-policy-and-autocast"></a>
## Precision

Numbers can be stored in fewer bits to save memory and time. **FP32** uses 32 and is the safe choice. **BF16** uses 16, with the same range as FP32 and much coarser steps. **FP16** also uses 16, with finer steps and a much smaller range, so small gradients can vanish to zero.

**Autocast** selects a computation format for each eligible operation. The parameters stay in the format you supplied, here FP32.

```python
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = loss_fn(model(x), y)
loss.backward()
```

Use BF16 on a card that supports it in hardware, which {{title:workspace}} shows you how to check. FP16 also needs **loss scaling**: multiply the loss before the backward pass and divide the gradients after it, before clipping. PyTorch's examples give the exact order. [F12](#source-f12)

If the loss becomes `nan`, replay the same step in FP32 with the same inputs and starting state. A difference gives you a lead on a precision problem.

<a id="a-controlled-tuning-sequence"></a>
## A tuning sequence you can defend

1. Overfit one batch.
2. Run a short baseline with ordinary settings on all the data. Save its validation score.
3. Sweep the learning rate, a factor of three or ten apart, with short runs.
4. Run longer at the best rate, watching where training and validation separate.
5. Change one other thing, for a reason you wrote down first. Usually it is the data.
6. Run the finalist with several seeds, then score the test set once.

Keep the losing runs. A list of what did not help is worth as much as the winner.

<a id="spend-a-fixed-search-budget"></a>
### Spend a fixed search budget

Searching settings is an experiment too, and it has rules:

- **Fix the number of trials before you start.** Stopping when you see a number you like is a way of choosing your own answer
- **Give every method the same number.** A new idea with 50 trials against a baseline with 1 mostly measures patience
- **Prefer random settings to a grid.** Usually one or two settings matter and you do not know which. A 4 by 4 grid tries only four learning rates in sixteen runs. Sixteen random draws try sixteen. [G01](#source-g01)
- **Choose on validation data, and report how many trials you ran.** The best of many is partly the luckiest of many

The last two can be measured. This spends 16 trials on a grid and 16 at random over learning rate and weight decay, twenty times over, with a validation set of only 100 examples. Then it scores each winner on 5,000 fresh ones:

```bash
python examples/foundations/search_budget.py --out runs/search
```

{{receipt:search-budget}}

Two results, one large and one small.

The large one: the winners scored {{m:search-budget:grid_validation}} and {{m:search-budget:random_validation}} on the validation set that chose them, and {{m:search-budget:grid_fresh}} and {{m:search-budget:random_fresh}} on fresh data. Nobody cheated. Picking the highest of sixteen noisy scores picks good settings and good luck together, and the luck does not come with you. That gap is why the test set stays shut until the choosing is over.

The small one: random search found the better model in {{m:search-budget:random_wins}} repeats, and on average the two are close. The least lucky grid did worse than the least lucky random search, {{m:search-budget:grid_worst}} against {{m:search-budget:random_worst}}, which is where a grid's weakness should show: when its few rates fall badly, all of its trials fall badly with them. With one setting that matters and a wide range of good values, almost any search works. The case for random search grows with the number of settings, which this test did not try.

<a id="exercises-7"></a>
## Try it

1. Run the sweep with `--optimizer sgd`. Predict whether the best rate will be higher or lower than AdamW's, and by how much.
2. In `one_batch_check.py`, add a variant that forgets `loss.backward()`. Predict the one-batch loss to two decimals before you run it.
3. Run the sweep with `--batch 8`, so that each update sees 8 examples instead of 64. Which end of the range of good rates moves?
4. A different kind of data: you train a model on 40,000 product reviews to predict 1 to 5 stars. Its loss sits at 1.61 for 2,000 steps. What does that number tell you, and what are the first three things you check?

<a id="training-loop-checkpoint"></a>
## Checkpoint

You can say what the first loss of a new classifier should be, and what it means to fail the one-batch check. Given a tuned result, your first question is how many trials it took.
