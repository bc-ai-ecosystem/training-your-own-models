<a id="train-your-first-model-before-learning-the-whole-field"></a>
# Train your first model before learning the whole field

You want to see a computer learn something, and to understand every part of what happened. Starting from a large model hides the learning behind downloads, libraries and billions of numbers. So start with three numbers.

This chapter trains a model with three learned values on your CPU, in under a second, with nothing installed but Python. Then it gives the same model a job it cannot do, and lets you watch it fail.

> **Principle.** Learning is a loop: predict, measure how wrong the prediction is, move each adjustable value a little in the direction that makes it less wrong, repeat.
>
> **Use it when** you have examples of inputs with the right outputs, and the rule connecting them is hard to write down. **It misleads when** the loop runs perfectly but the model has no way to express the rule. More repetition does not fix that.

<a id="what-small-supervised-models-do"></a>
## What small supervised models do

A **supervised model** learns a mapping from examples of inputs and desired outputs. A small one can score rows in a table, sort photographs for review, or say where an object is. The application around it still checks the input, decides what a score means, and handles the cases the model gets wrong.

If you can write the rule yourself, write it. A learned model is for the relationships you can show but not state.

<a id="the-smallest-complete-experiment"></a>
## The smallest complete experiment

The task: two numbers go in, `x1` and `x2`, each between -1 and 1. A class comes out, 0 or 1. We made the examples ourselves with a hidden rule: class 1 on one side of a slanted line, class 0 on the other. The model sees the answers and never the rule.

The model computes a **score**:

```text
score = weight1 * x1 + weight2 * x2 + bias
```

A **sigmoid** squeezes the score into a probability between 0 and 1. A score of 0 gives 0.5, a large positive score gives nearly 1, a large negative score gives nearly 0. At 0.5 or above, the model answers class 1.

The two weights and the bias are the model's **parameters**: the values training is allowed to change. They all start at zero.

Do one round by hand. Take one example, `x1 = 0.8`, `x2 = -0.4`, correct class 1.

| Step | Calculation | Result |
|---|---|---|
| Score | 0 × 0.8 + 0 × (-0.4) + 0 | 0 |
| Probability | sigmoid(0) | 0.5 |
| Error | 0.5 - 1 | -0.5 |
| Correction for weight1 | -0.5 × 0.8 | -0.4 |
| Correction for weight2 | -0.5 × (-0.4) | 0.2 |
| Correction for bias | -0.5 | -0.5 |
| Subtract half of each | 0 + 0.2, 0 - 0.1, 0 + 0.25 | 0.2, -0.1, 0.25 |
| New score | 0.2 × 0.8 + (-0.1) × (-0.4) + 0.25 | 0.45 |
| New probability | sigmoid(0.45) | 0.61 |

The model went from "no idea" to "leaning toward class 1", which is correct. That is learning. Everything later in this book is a larger version of that table.

<a id="run-it"></a>
## Run it

You need Python 3.10 or newer. Download the companion, unpack it, and open a terminal in its top folder. Every command in this book starts from there. If your computer calls the program `python3`, use that name.

```bash
python examples/first-model/train.py --output runs/first
python examples/first-model/predict.py runs/first/model.json 0.8 -0.4
```

The first command trains and prints the loss as it goes. The second loads the saved file in a new process and predicts one input. It should say class 1, with a probability very close to 1.

Open `runs/first/model.json` in a text editor. There are your two weights and a bias, plus the order of the features and the threshold. That is the whole trained model. The training examples are not in it.

{{receipt:first-model}}

![A slanted straight line separates circles from triangles, with a few points on the wrong side](assets/first-boundary.png)

The line the model learned, drawn over the validation examples. Shape and color show the correct class. The points near the line are the hard ones.

<a id="what-went-in-and-what-came-out"></a>
## What went in and what came out

An **example** is one input with its correct **label**. The script makes three separate sets of them:

| Set | Examples | Used for |
|---|---:|---|
| Training | 200 | Changing the parameters |
| Validation | 100 | Checking progress and choosing between experiments |
| Test | 200 | One final score, after all choices are made |

The three sets come from the same rule but share no examples. A model is judged on inputs it was not corrected on. {{Ch:evaluation}} has more to say about that.

The test set has its own command. Run it when you have stopped changing things:

```bash
python examples/first-model/evaluate.py runs/first
```

It refuses to score the same model twice. If you use the test set to choose between ideas, you have quietly turned it into a second validation set and have nothing honest left to report.

<a id="the-loss-says-how-wrong-the-probabilities-are"></a>
## The loss says how wrong the probabilities are

**Accuracy** is the fraction of correct answers. It is easy to read and jumpy: raising a correct prediction from 0.51 to 0.95 leaves accuracy exactly where it was, though the model has improved.

Training needs a measure that notices small improvements. That is the **loss**. Here it is **binary cross-entropy**: the negative natural logarithm of the probability given to the correct class. Probability 0.5 costs 0.693. Probability 0.61 costs 0.49. Probability 0.99 costs 0.01, and a confident mistake costs a great deal.

Remember 0.693, or ln 2. Giving each side half the probability costs that much. Other predictions can have the same average loss. Inspect a few probabilities and compare with always predicting the training class frequencies.

The loss compares the model with the labels. It knows nothing about the world. Reverse all the labels and the model will learn the reversed task, with an equally good loss.

<a id="the-update-is-a-small-correction"></a>
## The update is a small correction

For each example, the error is the predicted probability minus the label. Multiply it by a feature and you have the correction for that feature's weight, as in the table above. The script averages the corrections over all 200 training examples, multiplies by the **learning rate** (0.5 here), and subtracts. It does that 400 times.

This is **gradient descent**. The averaged correction is the **gradient**: for each parameter, how fast the loss would rise if you turned that parameter up. We go the other way. {{Ch:parameters-and-networks}} shows where the gradient comes from.

<a id="read-the-small-part-that-performs-learning"></a>
## Read the small part that performs learning

Open `examples/first-model/train.py` and find the function `train`. Without the loops over features, it does this:

```python
error = sigmoid(score(x, weights, bias)) - y      # how wrong, and in which direction
weight_gradient += error * x                      # summed over all examples
weight -= learning_rate * weight_gradient / number_of_examples
```

Dividing by the number of examples matters. Without it, doubling the dataset would double the size of every step.

After training, the script saves the model, loads it again, and checks that the copy gives exactly the same validation result. A model that only works inside the process that trained it is not finished.

<a id="every-control-in-the-first-command"></a>
## Every control in the first command

| Option | Default | Effect |
|---|---:|---|
| `--steps` | 400 | Number of updates. More steps use the same 200 examples again; they add no information |
| `--learning-rate` | 0.5 | Size of each step. Right for this problem, far too large for most others |
| `--labels` | `line` | The rule that wrote the labels: `line` or `xor` |
| `--output` | `runs/first` | A new folder. The script will not write into one that has files in it |

The random seeds are fixed, so you should get the same numbers as the receipt. The 0.5 threshold is not learned. It is a decision, and {{ch:sensor-project}} is about making it well.

<a id="xor-where-a-straight-line-fails"></a>
## XOR, where a straight line fails

Now change the rule. Class 1 when `x1` and `x2` have different signs, class 0 when they match. Programmers call this **XOR**. On paper it is four squares, colored like a chessboard. You could teach it to a child in a minute.

Guess what the validation loss will do, then run it:

```bash
python examples/first-model/train.py --labels xor --output runs/first-xor
```

{{receipt:first-xor}}

The loop did its job. Nothing crashed, and the training loss even went down in the fourth decimal place. The model ended with all three parameters close to zero: having tried every tilt, it found that the best straight line is almost no line at all. The validation loss sits at 0.695, the price of knowing nothing.

Ignore the accuracy, though it looks dramatic. Every probability is within about 0.02 of 0.5, so which side of the threshold an example lands on is close to an accident of the training sample. When the loss says "I know nothing", do not read tea leaves in the accuracy.

You might try more steps. Ten times as many leave the parameters unchanged to three decimals. For this model the loss surface is a single bowl, and the run is already at the bottom of it. The bottom is just high.

That separates two failures that look alike from outside:

- **The model has not got there yet.** More steps or a better learning rate will help.
- **The model cannot get there.** No setting will help. It needs a different form, or a better description of the input.

{{Ch:parameters-and-networks}} fixes this one in both of those last ways.

<a id="change-one-thing-and-predict-what-should-happen"></a>
## Try it

Write your prediction down before each run. Use validation results only.

1. Train on the `line` rule with `--steps 50`, then with 400 steps and `--learning-rate 0.05`. Which of the two ends with the lower validation loss, and why are they so close?
2. Run `predict.py` with `-0.4 0.8` instead of `0.8 -0.4`. The model file has not changed. What has, and which line in `model.json` is there to prevent the mistake?
3. In `make_data`, flip each training label with a probability of 0.2, leaving validation alone. Predict the training loss, the validation loss and the validation accuracy separately. Which moves least?
4. A different kind of data: a shop wants to flag messages that are "urgent". Your two features are the number of exclamation marks and the number of words. Describe a rule for urgency that this model could learn, and one that it could not.

<a id="the-first-project-checklist"></a>
## Checkpoint

You can say what the three parameters do, what 0.693 means, and how one update changes a weight. You can look at a loss that will not fall and name the two different reasons it might be stuck.
