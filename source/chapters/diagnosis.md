<a id="diagnose-failures-before-making-the-model-larger"></a>
# Find the first wrong boundary

The training finished without an error, and the model is bad. The tempting next step is to change the model: more layers, more steps, another learning rate. Each try takes an hour and may move the score a little, which feels like progress. If a label file was joined to the wrong rows, none of it will ever help.

> **Principle.** Data passes through a chain of steps on its way to a prediction. Find the earliest step where what is there differs from what should be there. Repair that one first, because everything after it is built on it.
>
> **Use it when** a result is worse, or better, than you can explain. **It misleads when** two faults sit on the same chain. Repair the first, then look again.

<a id="locate-the-first-wrong-boundary"></a>
## Locate the first wrong boundary

Here is the chain, with something you can look at after every step.

| After this step | Look at | Ask |
|---|---|---|
| Read the file | one raw record | Is this the record I meant? |
| Join the label | input and label side by side | Would I have given this label? |
| Prepare the input | the exact numbers or text the model gets | Is something cut off, swapped or scaled twice? |
| Make a batch | its shape, one item turned back into something readable | Do inputs and labels still line up? |
| Predict | the output's shape and range | Is it what the loss expects? |
| Compute the loss | the very first value | Is it what a model that knows nothing should get? |
| Compute the gradient | its size, layer by layer | Zero? Enormous? Not a number? |
| Update | how much each layer changed | Did the layers I meant to train move? |
| Save and load | predictions before and after | Are they the same? |
| Use | one known input, all the way through | Is it prepared the same way as in training? |

You need not go from top to bottom. Look in the middle. If the prepared input and its label are right, everything above them is right too, and you have halved the search.

It helps to have about ten inputs whose answers you know by heart: ordinary ones, an edge case, one with a missing value, one that should be declined. They come from the twenty you wrote by hand in {{ch:data}}. Run them after every change to the data code, the libraries or the export.

<a id="six-quiet-mistakes"></a>
## Six quiet mistakes

`broken_runs.py` trains the same small network seven times: once correctly, and once with each of six mistakes. None of them crashes. The task has four classes, so guessing scores about 0.25.

```bash
python examples/evidence/broken_runs.py --out runs/broken-runs
```

"Reported" is the score the training program prints. "In use" is the score on fresh data in the finished program.

| Mistake | Reported | In use |
|---|---:|---:|
| None | {{m:broken-runs:healthy_reported}} | {{m:broken-runs:healthy_in_use}} |
| Labels joined to the wrong rows | {{m:broken-runs:shuffled_labels_reported}} | {{m:broken-runs:shuffled_labels_in_use}} |
| Loss summed over the batch, not averaged | {{m:broken-runs:summed_loss_reported}} | {{m:broken-runs:summed_loss_in_use}} |
| Inputs scaled in training, not in use | {{m:broken-runs:raw_inputs_at_use_reported}} | {{m:broken-runs:raw_inputs_at_use_in_use}} |
| A column written after the answer was known | {{m:broken-runs:leaked_column_reported}} | {{m:broken-runs:leaked_column_in_use}} |
| A layer replaced after the optimizer was built | {{m:broken-runs:layer_not_updated_reported}} | {{m:broken-runs:layer_not_updated_in_use}} |
| `loss.backward(loss)` for `loss.backward()` | {{m:broken-runs:backward_loss_reported}} | {{m:broken-runs:backward_loss_in_use}} |

Look at the table before you read on, and ask which mistakes the training program would have told you about. Two of them score about as well as chance, so you would at least know that something is wrong. One looks like a mediocre model. Three look healthy, and one of those three looks *perfect*.

Now go through them with one test each. Every test has a healthy value you know in advance, without training anything.

<a id="labels-joined-to-the-wrong-rows"></a>
**Labels joined to the wrong rows.** *Symptom:* the training loss barely falls and validation stays at chance. *Test:* print forty rows with their labels and work out the answers yourself. Here the share that agreed was {{m:broken-runs:shuffled_labels_labels_agree}}, about what guessing gives. *Repair:* join on the record's `id`, never on its position in the file.

<a id="a-loss-with-the-wrong-size"></a>
**A loss with the wrong size.** *Symptom:* the loss jumps about and the model stays at chance. *Test:* look at the first loss, before any learning. A model that knows nothing about four classes should get ln 4 = 1.386. This one started at {{m:broken-runs:summed_loss_first_loss_ratio}} times that, close to the batch size, 64. The gradient was too large by the same factor, and every step overshot. *Repair:* average over the examples. The number ln K, for K classes, is worth remembering.

<a id="two-copies-of-the-preparation"></a>
**Two copies of the preparation.** *Symptom:* excellent in training, useless in the product. *Test:* send the same five records through the training code and through the prediction program, and compare the numbers that reach the model. Healthy is no difference at all. Here the largest was {{m:broken-runs:raw_inputs_at_use_input_mismatch}}, on numbers that should lie between about -3 and 3. *Repair:* save the preparation with the model, and let both programs load that one copy.

<a id="a-column-from-the-future"></a>
**A column from the future.** *Symptom:* a score that is too good. *Test:* shuffle one column among the rows, so that it no longer belongs to its row, and see how much accuracy goes. With this column shuffled, accuracy fell by {{m:broken-runs:leaked_column_unexplained_drop}}. Then ask when that column gets its value. A clerk filled it in after the case was closed. *Repair:* remove every column that does not exist at prediction time. The test finds what the model leans on. Only you can say whether it may.

<a id="a-layer-nobody-updates"></a>
**A layer nobody updates.** *Symptom:* the loss falls and then settles too high, like a model that is too small. *Test:* copy the weights before training, and compare afterwards. One layer had changed by exactly {{m:broken-runs:layer_not_updated_smallest_change}}. Its gradients were fine. The optimizer had been given the old layer and knew nothing of the new one. *Repair:* build the optimizer last. A larger model might have raised the score and hidden the fault.

<a id="a-gradient-with-the-wrong-size"></a>
**A gradient with the wrong size.** *Symptom:* none. This run scored as well as the healthy one. *Test:* nudge one weight up and down a little and measure how the loss changes. {{Ch:parameters-and-networks}} explains this finite-difference check. The slope you measure should equal the gradient the code computed, and here the gradient was {{m:broken-runs:backward_loss_gradient_ratio}} times too large at the start. The extra `loss` in the brackets multiplies every gradient by the current loss. This mistake sits in a published teaching notebook. [T21](#source-t21) It is harmless here, by luck. On a task whose loss starts at 100, or falls to 0.001, it would not be. *Repair:* `loss.backward()`. Use the check whenever you write your own loss or your own layer.

{{receipt:broken-runs}}

Each test rang for its own mistake and stayed silent for the five others, on every seed. That is what makes a test useful. "The loss looks strange" fits all of them, while "the first loss is {{m:broken-runs:summed_loss_first_loss_ratio}} times too large" fits one.

<a id="give-it-something-it-must-not-see"></a>
### One more test: change what it must not see

If some information must not reach the model, change that information and look at the output. It must not move, not even in the last decimal. Set the forbidden column to nonsense. Change the patient's name. When a model predicts the next word of a text, change a word that comes *later* and check that the earlier predictions stay the same. A language model that fails this one is reading the answer, and will show a wonderful loss. {{Ch:sequence-models}} explains why, and {{ch:mini-language-model}} runs the test.

<a id="when-loss-does-not-fall"></a>
## When the loss does not fall

Take one small batch and train on it over and over. A healthy model learns it by heart. {{Ch:training-loop}} shows how. If it cannot, the chain is broken between the batch and the update. Check in this order:

1. The first loss against ln K.
2. That input and label belong together *inside the batch*.
3. That the output is what the loss expects. PyTorch's cross-entropy wants raw scores, and a softmax before it is a common mistake.
4. That gradients are neither zero nor infinite, and are cleared between steps.
5. That every layer you want to train changes.

Only then touch the learning rate, and the size of the model last of all. If the model does learn the batch by heart, the machinery works. Shuffled labels pass this check, by the way. A model can memorize nonsense.

<a id="when-training-improves-and-validation-worsens"></a>
## When training improves and validation worsens

The model is learning things that are true only of the training data. This is **overfitting**, and the name is not yet a diagnosis. Ask what it could be memorizing. Is there an ID among the inputs? Are there many copies of few sources? Do the labels contradict each other, so that memorizing is the only way to be right? Is validation prepared by different code?

Then choose the cure that fits: more independent sources, fewer steps, fewer trainable weights, cleaner labels. If validation comes from another place or another month than the training data, stopping earlier will not help much. That is a gap in the data.

Read the errors one at a time. Twenty wrong answers sorted into piles say more than the curve does.

<a id="when-the-gpu-runs-out-of-memory"></a>
## When the GPU runs out of memory

Note *when* it happens, because each phase fills memory with something else.

| It fails while | Memory is taken by | Try |
|---|---|---|
| loading | the weights, sometimes in two copies | a smaller model, a more compact number format |
| predicting | values kept for the backward pass | a smaller batch, shorter inputs |
| computing gradients | those values and the gradients | recomputing instead of keeping (checkpointing) |
| the first update | the optimizer's own numbers, two per weight for Adam | training fewer weights |
| evaluating | a larger batch, or outputs collected in a list | smaller evaluation batches, no gradients |
| saving or merging | a temporary second copy | doing it on the CPU |

If memory grows with every step, something is being kept. The usual culprit is a list of losses that still hold on to their whole computation. Store `loss.item()`. {{Ch:memory-and-compute}} does the arithmetic.

Other programs use the same card. Look at who owns the memory before you stop anything.

<a id="when-the-gpu-is-mostly-idle"></a>
## When the GPU is mostly idle

The GPU is waiting for something: reading files, decoding pictures, preparing text. Time one step of each. Do slow preparation once and store the result. Load with a few worker processes, not forty.

A very small model may leave the card idle for another reason: starting each little operation costs more than doing it. A larger batch helps, or the CPU.

Compare speeds only with their units. Pictures per second at 256 pixels and at 1,024 pixels are different work. Tokens per second may or may not count padding. Say which.

<a id="when-outputs-look-memorized-or-repetitive"></a>
## When outputs look memorized or repetitive

Look for copies in the training data, too many passes over a small set, and settings of the generator that always pick the likeliest next piece. Then ask for a combination the data never contained: your style on a new topic, your object in another room. If the old room comes back with the object, the two were always shown together, and only more varied examples will separate them. Trying seeds until one looks good repairs nothing.

<a id="when-the-exported-model-differs"></a>
## When the exported model differs

Send the same inputs through every version you have made: the training checkpoint, the merged model, the compressed one, the running service. The first pair that disagrees names the step at fault. The usual causes are a different tokenizer or text template, different preparation, and a model left in training mode, where dropout still removes values at random.

Compressing a model changes its numbers, so some difference is expected. Run your evaluation again on the version you ship. That it loads proves little. {{Ch:shipping}} goes through this.

<a id="a-debugging-notebook-that-compounds-in-value"></a>
## A debugging notebook that compounds in value

Seven short lines for each failure: what you saw, the smallest way to make it happen, what you expected, what you found, the cause, the change, and how you know it worked. Mark clearly whether the cause is *confirmed* or a guess. It is confirmed when you can switch the failure on and off.

Such notes pay you back, because faults return. They also keep you honest. The model that improved last week may owe it to a corrected label file and not to the clever new layer you added the same day.

<a id="exercises-11"></a>
## Try it

1. In `broken_runs.py`, the summed loss ruins a run that uses plain gradient descent. Replace `torch.optim.SGD(...)` with `torch.optim.AdamW(model.parameters(), lr=0.01)`. Predict whether the score recovers, and whether the test still rings.
2. Two faults at once: put `leaked_column` and `raw_inputs_at_use` in one run. In which order would the chain find them, and what would you see after repairing only the first?
3. A model for chest X-rays does very well at the hospital where it was trained and poorly at every other. Name three boundaries where the cause could sit, and one test for each.
4. Take one of your own saved models. Load it in a fresh program, send in a training example, and compare the prediction with the one from training. Then change one preparation setting on purpose and see whether anything warns you.

<a id="checkpoint-diagnosis"></a>
## Checkpoint

When a run disappoints, you can say which boundary you checked last, what you found there, and what value you expected. You do not enlarge a model before the first loss, the labels and the updates have been checked.
