<a id="diffusion-principles"></a>
# Learn to turn noise into data

You want a model that makes new things: a sound, a picture, a plausible sensor trace. The methods so far do not obviously help. A classifier or a regressor learns one answer for each input. Here the input is "a ping, please", and thousands of different pings are all correct. Train a network to go straight from the request to one ping and it will answer with the average of them all, which is not a ping.

This chapter shows the way around that, on data so small that you can see every point: two crescents in a plane. {{Ch:sound-generator}} then uses the same method on sound, and {{ch:image-adapter}} uses it on pictures.

> **Principle.** Removing a little noise is a problem with a good average answer, so a network can learn it with ordinary squared error. Generate by repeating that small step. Data, target, loss, schedule and sampler form one contract: change one, and the others must agree.
>
> **Use it when** many different outputs are right for the same request. **It misleads when** you read the training loss as quality, or when one answer is wanted: a transcript, a class, a measurement.

<a id="squared-error-answers-with-an-average"></a>
## Squared error answers with an average

Suppose a weather model must say how much rain falls tomorrow. Half the days like tomorrow are dry, half bring 20 mm. The number with the smallest average squared error is 10 mm. It describes no day at all.

Pictures and sounds behave the same way. The average of many sharp images is a blurry image. The average of many pings with different pitches is close to silence. Blur is what an honest squared-error model does when it is unsure.

You could give up on squared error. Diffusion keeps it and changes the question. It asks a question whose average answer is useful.

<a id="damage-an-example-then-ask-what-it-was"></a>
## Damage an example, then ask what it was

Take a clean example. Add a random amount of noise. Ask the network what the clean example was. Making such training pairs costs nothing: you made the damage, so you know the answer.

Write the mix like this:

```text
mix = a * original + s * noise
```

`noise` is a fresh draw from a **Gaussian** (bell-shaped) distribution with mean 0 and standard deviation 1. `a` and `s` say how much of each is in the mix. A time `t` sets both: at `t = 0` the mix is the clean example, at `t = 1` it is noise. The rule from `t` to `a` and `s` is the **noise schedule**, also called the path. The simplest is a straight line, `a = 1 - t` and `s = t`.

![Top row: 350 points on two crescents dissolve into a round cloud as t goes from 0 to 0.98. Bottom row: a round cloud of noise becomes two crescents over 64 generation steps.](assets/figures/diffusion-noise-and-back.svg)

The top row is arithmetic; nothing is learned there. The bottom row is the model from this chapter going the other way.

<a id="the-best-guess-is-an-average-of-the-possible-originals"></a>
### The best guess is an average of the possible originals

Do one by hand. The whole dataset is two numbers, -1 and +1. Someone picked one of them, mixed it half and half with noise (`t = 0.5`), and shows you 0.2. What was the original?

| | If it was +1 | If it was -1 |
|---|---:|---:|
| Mean of the mix, `0.5 * original` | 0.5 | -0.5 |
| Distance from 0.2 | 0.3 | 0.7 |
| Likelihood, `exp(-distance² / (2 * 0.5²))` | 0.835 | 0.375 |
| Share | 69% | 31% |

The guess with the smallest squared error is the average weighted by those shares: `0.69 * 1 + 0.31 * (-1) = 0.38`.

The original was never 0.38. The guess is a compromise between two possibilities, and that is why it cannot be the final output. It is still useful. It says "probably the right-hand one, not surely", and it points the right way.

At pure noise independent of the original, direct squared-error prediction of the clean example gives the dataset mean in expectation. That explains the blur in this exercise. Distillation and consistency training can produce varied samples in one step. SD-Turbo is one example of a distilled generator. [U25](#source-u25) [U26](#source-u26)

<a id="revisit-the-theory-noise-prediction-score-prediction-and-flow-matching"></a>
## Three targets for the same information

The network does not have to output the original. The mix is known, so any one of these gives you the others:

- **Clean data**: the original. In the example, 0.38.
- **Noise**: what was added. Solve the mix for it: `(0.2 - 0.5 * 0.38) / 0.5 = 0.02`.
- **Velocity**: how the mix changes as `t` grows. On the straight line that is `noise - original`, so `0.02 - 0.38 = -0.36`.

| Target | Its weak end | You will meet it in |
|---|---|---|
| Noise | Near pure noise, finding the original means dividing by a tiny `a`, so small errors grow | {{Ch:image-adapter}}, and the original DDPM work [D01](#source-d01) |
| Clean data | Near clean data, finding the noise means dividing by a tiny `s` | This chapter's script, with `--target data` |
| Velocity | Neither end divides by something tiny | {{Ch:sound-generator}} |

These conversions work where the coefficients you divide by are nonzero, but the loss does not treat them alike. A squared error on the noise counts mistakes near clean data heavily; the same error on the clean data counts mistakes near pure noise heavily. So the choice of target is also a choice of what the network works hardest on.

Two more names for the same thing appear in papers. The **score** is the direction in which noisy data becomes more probable. For the best possible predictor it is the predicted noise with its sign flipped, divided by `s` for nonzero `s` [D02](#source-d02). It has nothing to do with a quality score. **Flow matching** trains the velocity along a chosen path from noise to data, then follows it like a leaf on a stream [D03](#source-d03). On the straight line above, that is our velocity target.

Be careful with the word velocity. In a **v-prediction** model the schedule is a quarter circle (`a² + s² = 1`) and `v = a * noise - s * original`. In a flow model the path is usually the straight line. Some codebases run `t` from noise to data, which flips the sign. Read the code that builds the target. The name will not tell you.

<a id="just-enough-diffusion-what-target-did-the-network-learn"></a>
## The five parts must agree

Before you train, change or borrow a generative model, fill in this table. Here it is for this chapter's script:

| Part | Question | Here |
|---|---|---|
| Data | What tensor is noised, in what range? | Two numbers per point, spread of about 1 |
| Target | What does the network output? | Velocity, `noise - original` |
| Loss | How is it scored, at which noise levels? | Mean squared error, `t` drawn evenly from 0 to 0.98 |
| Schedule | How much signal and noise at time `t`? | Straight line |
| Sampler | How is the output read and used? | As velocity, on the same line, in 64 equal steps |

The training loop knows the first four and the sampler lives in another function, often in another library. Nothing in the file format forces them to agree. Tensors of noise and of velocity have the same shape, so a mistake raises no error.

Try it on the hand example. The network was trained on noise and outputs 0.02. A sampler that takes this for a velocity computes the original as `mix - t * velocity = 0.2 - 0.5 * 0.02 = 0.19` and the noise as `0.2 + 0.5 * 0.02 = 0.21`. It concludes that nearly nothing needs to move. The right reading was 0.38 and 0.02.

When you adapt a pretrained model instead of training one, the first four rows are already settled. Ask four questions before you change a command: What tensor enters the denoiser? What condition does it accept? What target was it pretrained to predict? Which parameters does this trainer update?

<a id="generate-by-guessing-many-times"></a>
## Generate by guessing many times

The sampler starts from fresh noise at high `t` and repeats four lines:

```text
guess the original and the noise in the current mix
pick a slightly lower t
mix the guessed original and the guessed noise again, at the new t
continue from there
```

By hand, one step from `t = 0.5` to `t = 0.25`: `0.75 * 0.38 + 0.25 * 0.02 = 0.29`. The point moved from 0.2 toward +1. At the new, lower noise level the evidence for +1 is stronger, so the next guess is bolder. This start favors +1. Start exactly at zero and symmetry keeps this deterministic mean update at zero.

The starting noise decides where a point ends. This version adds no more randomness, so the same start always gives the same result. DDPM samplers, like the one in the next chapter, add a little fresh noise after each step. Match the sampler to the path, schedule and prediction target.

Three things are called steps or schedules in such a project. Keep them apart:

- the **learning-rate schedule** changes how far each optimizer update moves the weights;
- the **noise schedule** fixes the training mixtures;
- the **sampling steps** are how many times you call the finished network for one result. You can change their number after training.

<a id="project-two-crescents-in-under-a-minute"></a>
## Project: two crescents in under a minute

From the companion folder:

```bash
python examples/diffusion/diffusion_2d.py learn --out runs/learn
```

It trains a small fully connected network on 4,000 points and needs no GPU. The line that matters is the whole of diffusion training:

```python
guess = net(mix(kind, data, noise, t), t, label)
loss = (guess - make_target(target, kind, data, noise, t)).square().mean()
```

The script measures the result in two ways. **Off the moons** is the share of points further from both crescents than real points stray. **Distance** (energy distance) is zero when two sets of points have the same distribution; real points against other real points show how small it gets in practice. For comparison there is a naive generator: one Gaussian cloud with the right mean, width and tilt.

{{receipt:diffusion-2d}}

![Five panels with the same model using 1, 2, 4, 8 and 64 steps. One step gives two small clumps near the middle of each crescent's bend. The crescents fill out as steps are added.](assets/figures/diffusion-sampling-steps.svg)

The panels show the average at work. After one step every point sits in one of two small clumps. Each clump is the mean of a crescent: the best single guess when you know the label and nothing else. With more steps the points spread out along the shape.

Look at the two measures for one step. Only {{m:diffusion-2d:off_1}} of the points are off the moons, which sounds excellent. The clumps just happen to lie close to a crescent. The distance, {{m:diffusion-2d:distance_1}}, is worse than that of the naive Gaussian cloud, and it tells the truth: nearly all the variety is gone. **A measure of "does each sample look right" says nothing about "do the samples cover the range".** You need both kinds.

By 16 steps the distance is as small as between two sets of real points. After that, more steps buy almost nothing here.

The full record also holds a check you can rarely do on real data. With only 4,000 originals, the best possible guess can be computed exactly, as in the hand example. At `t = 0.5` the network's guesses miss the original by {{m:diffusion-2d:net_error_0.5}} on average (root mean square), and the best possible guesses by {{m:diffusion-2d:best_error_0.5}}. The network is close to perfect and still misses, because the noise has destroyed the answer. That is why the training loss settles far above zero and stays there. A diffusion loss that no longer moves does not mean that the samples stopped improving, and its height means little by itself.

<a id="a-perfect-denoiser-is-a-copy-machine"></a>
### A perfect denoiser is a copy machine

What happens if you put the exact best guess into the sampler, in place of the network? It generates training points. The median distance from a generated point to its nearest training point falls to {{m:diffusion-2d:copy_exact}}. For the network it is {{m:diffusion-2d:copy_net}}, the same as for fresh real points, {{m:diffusion-2d:copy_real}}.

So the perfect solution to the training problem is a machine that repeats its training set. The network makes new points because it cannot represent that solution in every detail. It smooths between neighboring originals, and that smoothing is the useful part. Give a large network few examples and enough time, and it comes closer to the copy machine: networks trained on few images do repeat them [N02](#source-n02), and training images have been pulled out of large public image generators [N01](#source-n01). That is why every generative project needs a check for copies. {{Ch:sound-generator}} does one.

<a id="ask-for-something-conditioning-and-guidance"></a>
## Ask for something: conditioning and guidance

To choose what is generated, give the network a **condition** as an extra input: a class, a caption, an earlier frame. The target does not change. The network still predicts velocity or noise, but its average now runs only over originals that fit the condition.

During training the script hides the label from about one example in ten and passes "no label" instead. The network thus learns both predictions: with the condition and without. **Classifier-free guidance** combines them while sampling:

```text
prediction = without + g * (with - without)
```

At `g = 1` this is just the conditioned prediction. Above 1 it goes further in the direction the condition suggests, beyond anything the network was trained to say. It costs two network calls per step and changes no weights.

![Four panels with guidance 1, 2, 4 and 8 toward the upper crescent. At 1 the samples cover the crescent. As guidance rises, they crowd into the outer half.](assets/figures/diffusion-guidance.svg)

Compare the panels. The samples get tidier, and they cover less and less of the crescent: the spread falls from {{m:diffusion-2d:guided_spread_1}} at `g = 1` to {{m:diffusion-2d:guided_spread_8}} at `g = 8`. Yet {{m:diffusion-2d:guided_right_1}} were already on the correct crescent without any guidance. Guidance bought nothing here and cost variety. On harder tasks it does buy a closer match to the condition, at the same price [D04](#source-d04).

The direction of the loss is worth a thought too. The samples gather at the outer end, away from the other crescent. Guidance favors what sets the class apart. It does not favor what is typical of it.

The label also makes the task easier. Without one, {{m:diffusion-2d:off_no_label}} of the points end up off the moons: inside the bends and in the gap between the two. A smooth network cannot jump cleanly from one crescent to the other. It also saw the "no label" case in only one example out of ten.

<a id="break-the-contract-on-purpose"></a>
## Break the contract on purpose

```bash
python examples/diffusion/diffusion_2d.py contract --out runs/contract
```

This trains nine networks, three seeds for each target, all on the straight line. Each one is sampled four times: read as noise, as clean data and as velocity, and once read correctly but on another schedule, a quarter circle (`cosine`). Predict the result before you look. Which mistakes will be obvious?

{{receipt:diffusion-contract-mismatch}}

![Three rows, one per training target, and four columns. Where the reading matches the target, the samples form two crescents. Most mismatches give scattered points or empty panels. A noise model read as velocity gives a smaller, smeared pair of crescents. A noise model on the other schedule gives clean crescents that are too small.](assets/figures/diffusion-contract.svg)

The training losses of the nine networks give no warning, because training was fine. The fault lies in how the output is used.

Some mistakes are loud: points fly out of the picture. Two are quiet, and those are the ones that cost you a week.

- **Noise read as velocity.** You can still see two crescents, smeared and too small. It looks like a model that needs more training. More training would not help.
- **Right reading, wrong schedule.** The noise model makes clean, tidy crescents that are too small. Only {{m:diffusion-contract-mismatch:noise_other_schedule_off}} of its points are off the moons, fewer than with the correct sampler ({{m:diffusion-contract-mismatch:noise_as_noise_off}}). The distance to real points is {{m:diffusion-contract-mismatch:noise_other_schedule}} against {{m:diffusion-contract-mismatch:noise_as_noise}}.

One row did not break, and we expected it to. The velocity network does as well on the other schedule as on its own. There is a reason. A velocity says "move this way", and a small step along it is the same step whatever recipe you believe made the mix. Noise and clean data are statements about the mix, so they need the right recipe to turn into a move. This escape works for small steps and for these two schedules, which start and end alike. Treat it as a lucky property of this case. Fill in the table anyway.

What to take from this: a mismatch raises no error, it can look like undertraining, and it can even improve a measure that only looks at single samples. Compare against real examples, with a measure that sees the whole spread.

<a id="try-it-diffusion-principles"></a>
## Try it

Predict first, then run.

1. **By hand.** The originals are still -1 and +1, `t` is 0.5, and the mix is -0.4. Work out the best guess of the original, and the noise and velocity that go with it.
2. **Another target.** Run `learn` again with `--target noise`. At which numbers of sampling steps do you expect the largest difference from velocity? Why there? The table of weak ends above is a hint.
3. **Another schedule.** Run `learn` with `--path cosine`. Which parts of the contract changed with that one flag, and why does the result still work?
4. **Other data.** A shop's daily sales are either near 20 items or near 200, depending on whether a tour bus stops. One team needs a single number to report as the forecast. Another needs a hundred plausible days to test a stock rule. Which of the two needs a generative model, and what would each get from a network trained with squared error on sales?

<a id="checkpoint-diffusion-principles"></a>
## Checkpoint

You can explain why predicting a clean example directly from independent noise with squared error gives the mean, and how a series of smaller steps can preserve detail. For any generative model you meet, you can name its data, target, loss, schedule and sampler, and say which of them you may change after training.
