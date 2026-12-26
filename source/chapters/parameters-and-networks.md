<a id="numbers-tensors-parameters-and-learning"></a>
# Parameters, tensors, networks and learning

The first model learned a straight line and then could not learn a chessboard. You want to know what to change, and "make it bigger" is not an answer: a bigger version of the same straight line is still a straight line.

This chapter takes the learning loop apart. You will compute a gradient by hand, check it without calculus, and build the smallest network that solves the problem the first model failed.

> **Principle.** A network is a chain of simple steps with adjustable numbers in them. The chain rule passes the blame for the error backwards through the chain, so every number learns which way to move.
>
> **Use it when** you want to know why a model is or is not learning. Follow the blame and see where it stops. **It misleads when** you read a gradient as advice about the world. It only says how to lower this loss on these examples.

<a id="a-model-is-a-computation-with-adjustable-values"></a>
## A model is a computation with adjustable values

You want to estimate how long an order takes to pack from the number of items. A simple model:

```text
minutes = weight * items + bias
```

The weight is the time each extra item adds. The bias is the setup work that even a tiny order needs. With weight 0.7 and bias 2, ten items are predicted to take 9 minutes.

Weight and bias are **parameters**: training changes them. The form of the computation, multiply then add, is the **architecture**: training does not change it. Choices you make about the experiment, such as the learning rate or the number of layers, are **hyperparameters**.

The distinction is practical. Change the architecture and an old set of saved parameters may no longer fit. Change how the inputs are prepared and the same parameters still load, and give different answers without an error.

<a id="features-are-the-information-you-make-available"></a>
## Features are the information you make available

The item count is a **feature**: a number that describes something about the input. If packing time depends mostly on who is packing, and that is not in the input, no amount of training will find it.

A feature also has to exist at the moment you predict. The time the parcel left the building would predict packing delay very well. It is also not known until the packing is finished. {{Ch:task-design}} turns this into a habit.

Text, images and sound have to become numbers too. Text becomes a list of integer IDs, one per piece of text. An image becomes a grid of pixel values. Sound becomes a long row of amplitudes.

<a id="move-from-feature-columns-to-neural-representations"></a>
<a id="scalars-vectors-matrices-and-tensors"></a>
## Tensors and shapes

One number is a **scalar**. A row of numbers is a **vector**. A table is a **matrix**. A **tensor** is the general word for all of them and for grids with more dimensions. Its **shape** says how many entries it has along each dimension.

| Data | Shape | Read as |
|---|---|---|
| 32 orders, 4 features each | `[32, 4]` | batch, features |
| 32 single answers | `[32, 1]` | batch, outputs |
| 8 color images, 224 by 224 pixels | `[8, 3, 224, 224]` | batch, channels, height, width |
| 4 texts of 256 token IDs | `[4, 256]` | batch, position |
| The same texts, 128 numbers per token | `[4, 256, 128]` | batch, position, features |

The first dimension is nearly always the **batch**: the examples handled together.

A tensor also has a **dtype**, the kind of number it holds, and a **device**, the memory it lives in. IDs and class numbers are integers. Weights and features are floating-point numbers. Moving a model to the GPU does not move the data you feed it.

Shape errors that crash are the kind ones. The dangerous case is a tensor with the right shape and the wrong meaning, such as an image whose height and width were swapped. When you meet a new model, print the shapes at each stage and say aloud what each dimension means.

<a id="a-loss-turns-a-desired-output-into-a-training-signal"></a>
## A loss turns a desired output into a training signal

For a number, the simplest loss is **squared error**: subtract the right answer from the prediction and square it. Predict 9 when the answer is 11 and the loss is 4. Averaged over the examples it is called **mean squared error**. Squaring makes one large mistake cost more than several small ones.

For a choice between classes, the model produces one raw score per class. These scores are called **logits**. **Softmax** turns them into positive numbers that add up to 1. **Cross-entropy** is then the negative natural logarithm of the number given to the correct class. Give it 0.8 and the loss is 0.223. Give it 0.1 and the loss is 2.303. The binary cross-entropy in {{ch:first-model}} is the two-class version.

The loss is where you tell the model what you want. It will take you literally.

<a id="the-gradient-tells-you-how-a-small-change-affects-loss"></a>
## The gradient tells you how a small change affects the loss

Turn one parameter up by a tiny amount and the loss changes by a tiny amount. The ratio of the two is the **slope** of the loss for that parameter. The slopes for all the parameters together are the **gradient**.

If the slope is 24, turning the parameter up makes things worse, quickly. So turn it down. **Gradient descent** does this for every parameter at once:

```text
new value = old value - learning rate * slope
```

The slope is only true where you are standing. Take too long a step and you land somewhere it never described. You will see that happen in a moment.

<a id="some-models-can-be-solved-instead-of-trained"></a>
### Some models can be solved instead of trained

Gradient descent is one way to find good parameters. It is not what learning means.

Three orders with 1, 2 and 3 items took 3, 3 and 6 minutes to pack. For a straight line and squared error there is a formula, called **least squares**. The averages are 2 items and 4 minutes. The slope is

```text
((-1)(-1) + (0)(-1) + (1)(2)) / ((-1)² + 0² + 1²) = 3 / 2 = 1.5
```

and the intercept is 4 - 1.5 × 2 = 1. That is the best possible line. No learning rate, no steps, no wondering whether it has finished. Now compare:

```bash
python examples/foundations/closed_form.py
```

Gradient descent creeps toward the same two numbers: 1.60 and 0.78 after ten steps, 1.51 and 0.98 after a hundred, 1.5 and 1 after a thousand.

When a formula exists and the data fit in memory, use it. Descent earns its place when there is no formula, which is the case as soon as a nonlinear step sits between two layers of adjustable numbers.

<a id="a-neural-layer-is-a-learned-transformation"></a>
## A layer, and why it needs a bend

A **linear layer** takes a vector in and gives a vector out. Each output is its own weighted sum of all the inputs plus its own bias. With 10 inputs and 20 outputs, that is 10 × 20 weights and 20 biases: 220 parameters. In shapes, `[32, 10]` goes in and `[32, 20]` comes out.

Now stack two layers. First `h = 2x + 1`, then `y = 3h - 4`. Substitute and you get `y = 6x - 1`. Two layers have become one. This happens with any number of linear layers of any size: the stack is always equal to a single linear layer. It can only draw a straight boundary, whatever it cost you.

The cure is to put a bend between them. The most common one is **ReLU**: keep positive numbers, replace negative numbers with 0. Such a step is called a **nonlinearity** or **activation function**. It has no parameters.

With a bend, four numbers in the middle are enough for the chessboard, and you can choose the weights yourself:

```text
h1 = relu(x1 - x2)     h2 = relu(x2 - x1)
h3 = relu(x1 + x2)     h4 = relu(-x1 - x2)
score = h1 + h2 - h3 - h4
```

| x1 | x2 | h1 | h2 | h3 | h4 | Score | Answer |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.8 | -0.4 | 1.2 | 0 | 0.4 | 0 | 0.8 | 1, signs differ |
| 0.8 | 0.4 | 0.4 | 0 | 1.2 | 0 | -0.8 | 0, signs match |
| -0.5 | -0.1 | 0 | 0.4 | 0 | 0.6 | -0.2 | 0, signs match |

Try any other pair. The score is positive exactly when the signs differ. The numbers in the middle are called **hidden units**, because they are neither the input nor the answer.

So a small network *can* express the rule. Whether training *finds* those weights is another question, and it needs a gradient that reaches back through the bend.

<a id="one-backward-pass-by-hand"></a>
## One backward pass, by hand

Take the smallest network with a bend, one number wide:

```text
a = w1 * x      h = relu(a)      y = w2 * h      loss = (y - target)²
```

Set `w1 = 0.5`, `w2 = 3`, `x = 2`, and `target = 1`.

**Forward.** `a = 1`, `h = 1`, `y = 3`, `loss = 4`. The prediction is too high.

**Backward.** Start at the loss and walk back. At each step ask one question: if this number went up a little, how much would the next one move?

| Question | Local slope | Slope of the loss so far |
|---|---|---:|
| Loss, if `y` moves | 2 × (3 - 1) = 4 | 4 |
| `y`, if `w2` moves | `h` = 1 | 4 × 1 = **4** for `w2` |
| `y`, if `h` moves | `w2` = 3 | 4 × 3 = 12 |
| `h`, if `a` moves | 1, because `a` is positive | 12 × 1 = 12 |
| `a`, if `w1` moves | `x` = 2 | 12 × 2 = **24** for `w1` |

Multiplying the local slopes along the path is the **chain rule**. Doing it from the loss backwards, and reusing the running product, is **backpropagation**. When several paths reach a parameter, add their contributions. A network with a billion parameters does this same walk with bigger tables.

**Check it without calculus.** Move `w1` a hair each way and look at the loss. At 0.501 it is 4.024036. At 0.499 it is 3.976036. The difference divided by 0.002 is 24. This is a **finite-difference check**. It is far too slow to train with, and it is the best way to find out whether a gradient you wrote yourself is right.

**Update.** With a learning rate of 0.01, `w1` becomes 0.5 - 0.24 = 0.26 and `w2` becomes 3 - 0.04 = 2.96. The new prediction is 1.54 and the loss falls from 4 to 0.29.

Let the computer agree with you:

```bash
python examples/foundations/backward_by_hand.py
```

If PyTorch is installed the script also asks **autograd**, the part of PyTorch that records each operation on the way forward and does this walk for you. [F01](#source-f01)

Now run it with ten times the learning rate:

```bash
python examples/foundations/backward_by_hand.py --learning-rate 0.1
```

`w1` jumps from 0.5 to -1.9. Now `a` is negative, `h` is 0, the prediction is 0, and the loss is 1. That is lower than 4, so it looks like progress. But work out the next backward pass: the slope through ReLU is 0 when `a` is negative, so everything multiplied after it is 0, and `w2` has slope 0 because `h` is 0. For this example the network will never move again. This is called a **dead unit**, and one long step was enough to make it.

<a id="what-one-training-step-actually-means"></a>
## What one training step means

Every training loop in this book is these five lines with more around them:

```python
prediction = model(x)          # forward: keeps the middle values for later
loss = loss_fn(prediction, y)  # one number
optimizer.zero_grad()          # forget the previous slopes
loss.backward()                # the walk back: one slope per parameter
optimizer.step()               # move every parameter a little
```

![Inputs flow to predictions, are compared with targets, and an update flows back to the parameters](assets/learning-loop.png)

Training goes round the loop. Using the finished model, called **inference**, is the forward pass alone.

The middle values, such as `a` and `h`, are called **activations**. The walk back needs them, so they are stored until it is done. That is one reason training takes several times the memory of inference. {{Ch:memory-and-compute}} counts it. {{Ch:training-loop}} is about controlling the loop.

<a id="a-small-network-solves-xor"></a>
## A small network solves XOR

Same 200 training examples as before, same loss, same plain gradient descent. The only changes are the network and PyTorch doing the backward pass.

```bash
python examples/foundations/xor_network.py --out runs/xor
```

The script trains nine models from 20 random starts each. Before you look, guess three things: whether eight hidden units without a bend beat the straight line, how many hidden units are enough, and what happens if every weight starts at the same value.

{{receipt:xor-network}}

![Three square panels. The straight line cuts across the chessboard, while the line with the product and the network both mark the two correct quarters](assets/figures/xor-boundaries.svg)

The first random start of three of the nine models, drawn over the validation examples.

Start at the top of the receipt. Eight hidden units without a bend score exactly what the straight line scores, {{m:xor-network:no_relu_median}}. They are the same model wearing a larger coat.

Next, the two networks whose weights all start equal. Starting at 0, no blame gets through: every hidden unit outputs 0 and every output weight is 0, so every slope except the last bias is 0. The network learns to give one answer to everybody. Starting at 0.5, there are slopes, but they are the same for all eight units. They move together for ever and behave like one unit. Random starting values are there to break this tie, and that is why every library uses them. Learning cannot tell the units apart unless you do.

The random starts bring a surprise. You saw above that four units *can* solve this exactly. Training found a solution from only {{m:xor-network:relu_4_solved}} starts. With eight units it was {{m:xor-network:relu_8_solved}}, with sixteen {{m:xor-network:relu_16_solved}}. The extra units are not needed to express the answer. They are extra tickets in a draw: more units start in useful places, and fewer runs depend on a unit that died or points the wrong way.

Two things follow. A network larger than strictly necessary is often easier to train. And a single run that failed, or worked, tells you about one start.

<a id="a-good-representation-can-make-a-hard-problem-easy"></a>
## A good representation can make a hard problem easy

Look at the second line of the receipt again. Same straight-line model as in {{ch:first-model}}, one extra input: `x1 * x2`. That product is negative exactly when the signs differ, so a single weight on it is enough. Four parameters do at least as well as the best networks, from every start. The loss for this model is a single bowl, so there is no lucky or unlucky start to worry about.

There are two ways to get a good representation. You can build it, when you know something about the problem, as we did with the product. Or a network can learn it: the hidden units are new features, and the last layer is a straight line drawn through them. Much of the rest of this book uses a third way, which is to borrow the representation from a model somebody else trained. {{Ch:image-classifier}} and {{ch:retrieval}} both do that.

Before you add layers, ask whether you can describe the input better.

<a id="when-networks-get-deep"></a>
## When networks get deep

**Width** is the number of units in a layer. **Depth** is the number of layers in a row. More of either lets a network express more, including the noise and the mistakes in your labels.

Depth has a cost you can now work out. The slope that reaches the first layer is a product with one factor per layer. Twenty factors of 0.5 make about one millionth. Twenty factors of 2 make about a million. Two standard parts keep that under control:

- A **residual connection** adds a block's input to its output: `y = x + block(x)`. The local slope is then 1 plus the block's own, so the blame has a direct path home even when the block contributes little
- A **normalization layer** rescales the values inside the network to a steady size, so that no layer is handed numbers a thousand times larger than it was built for

Our two-layer networks need neither. You will meet both in {{ch:sequence-models}}, where a stack of transformer blocks would be hard to train without them. The paper that introduced residual connections shows plain networks getting worse as layers were added, even on their own training data. [G02](#source-g02)

<a id="learning-does-not-mean-storing-a-clean-database"></a>
## What the parameters do not hold

A trained network does not store its examples as records you can look up, correct or delete. What it learned is spread over all of its parameters. It may reproduce a sentence it saw many times and get another one wrong that it saw once. If your application needs a particular current fact, fetch the fact. {{Ch:domain-knowledge}} and {{ch:retrieval}} are about that choice.

<a id="exercises-2"></a>
## Try it

1. Work the backward pass by hand for `x = -2`, all else unchanged. Predict both slopes before running `backward_by_hand.py --x -2`. What would this network need from the other examples in the batch in order to learn?
2. Add a bias to the first step, `a = w1 * x + b1`, with `b1 = 0`. What is the slope of the loss for `b1`? You can read it off the table without new arithmetic.
3. A batch holds 16 texts of 128 token IDs. Write its shape. Each ID is then replaced by a vector of 64 numbers. Write the new shape, and say which of the two tensors holds integers.
4. A different kind of data: a phone records its height above the ground 50 times a second. You want to detect falls. Give one input feature, computed from the raw heights, that would make the job nearly linear, and say what a network fed only single raw heights could never learn.

<a id="parameters-and-networks-checkpoint"></a>
## Checkpoint

You can work a backward pass through two steps and check it by nudging a weight. You can say why a stack of linear layers is one linear layer, and name two ways to make a chessboard easy.
