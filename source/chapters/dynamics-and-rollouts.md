<a id="dynamics-and-rollouts"></a>
# When a model must live with its own predictions

You train a model to predict the next moment: the next position, the next hour of demand, the next token. You test it one step ahead, and it is excellent. Then you put it to work, where every prediction becomes its next input, and after a few hundred steps it produces nonsense. Nothing broke. You tested a different thing from the one you use.

> **Principle.** A model that predicts one step from the truth and a model that feeds on its own output are two different systems, even when the weights are the same. Measure the one you will use, for as long as you will use it.
>
> **Use it when** an output goes back in as an input: simulation, forecasting, generated text, robots, games. **It misleads when** fresh truth arrives at every step. A forecast that is corrected by a new reading each hour needs to be good one hour ahead, and no further.

<a id="one-good-step-is-not-a-good-simulation"></a>
## One good step is not a good simulation

A clock gains 30 seconds every hour. Set it right, wait one hour, and compare. It is 30 seconds off on a dial of 12 hours, an error of 0.07%. If somebody sets it right again every hour, it will always look that good.

Now leave it alone for ten days. It is two hours off. It is still the same clock.

Two words for the two tests. In a **one-step** test, each prediction starts from the truth. In a **free run**, or **rollout**, it starts from the previous prediction. Training on true inputs is called **teacher forcing**, and most training works that way, because it is simple and every step can be computed at once.

There is a warning you can see already in the first hour. The clock had one job, to add 3,600 seconds, and it added 3,630. Measured against the whole dial the error is 0.07%. Measured against *what had to change* it is 0.83%, twelve times larger. {{Ch:evaluation}} calls this [scoring the change](#score-the-change-not-only-the-state).

<a id="a-wave-on-a-ring"></a>
### A wave on a ring

The project is a wave that travels round a ring of 32 cells and slowly fades. You could draw it by hand. The exact motion is known at every step, so every error belongs to the model.

The wave moves a tenth of a cell per step. That is typical of a simulator: it takes small steps, and the state barely changes from one to the next. A network of three small convolutions, 3,169 numbers in all, sees the wave now and predicts the wave one step later. Two versions are trained. One predicts the next wave. The other predicts only the *change*, and the program adds it to the wave it was given.

Beside them run two rivals without a network. **Persistence** says that nothing changes. The other says that each new cell is five fixed numbers times the five nearest cells, and finds the five by [least squares](#some-models-can-be-solved-instead-of-trained).

```bash
python examples/dynamics/one_step.py --output runs/one-step
```

It takes a minute or two on a CPU. Before you run it, guess which of the four is best after 400 steps. (While you experiment, the scripts score validation waves. The receipts in this chapter come from one last run on reserved test waves, with `--final-test`.)

{{receipt:one-step-vs-rollout}}

Follow the network that predicts the next wave. One step from the truth its error is {{m:one-step-vs-rollout:state_state}}. You could call it 98% accurate and mean it. But persistence, which does nothing, has an error of {{m:one-step-vs-rollout:stay_state}}, and of the change itself the network gets {{m:one-step-vs-rollout:state_change}} wrong. Four hundred steps on its own output later its error is {{m:one-step-vs-rollout:state_free}}. A flat line would have scored 100%.

The network that predicts the change has the same size and the same training. Its free run ends at {{m:one-step-vs-rollout:change_free}}. The first network spends its effort on copying a wave it was already given, and copies it slightly wrong. The second gets the copy for free. When the next state resembles the present one, predict the difference.

And the five numbers beat both, at {{m:one-step-vs-rollout:five_free}}. This wave obeys a law that five numbers can almost express. When an exact or classical method fits the problem, it wins, and you should be pleased: it is cheaper, and you can read it.

<a id="error-size-and-direction"></a>
## One error number hides two failures

What does an error of 100% mean here? The error is the size of the mistake divided by the size of the true wave. Predict zero everywhere, and the mistake is the whole wave: exactly 1, or 100%. So **1 is the score of predicting nothing**. Write that line on every plot.

Take a single sinusoid over a whole period and shift it by a quarter period. Extra harmonics can change this result. Its overlap with the truth is zero, and its error is √2, about 1.41. The perfect wave in the wrong place scores worse than no wave.

So report three numbers.

- **Error**, as above.
- **Energy ratio**: the squares of the predicted cells added up, divided by the same for the truth. 1 is right. Near 0 the model has gone flat, and above 1 it is inventing motion.
- **Direction** uses cosine. One means aligned. Zero means orthogonal for nonzero waves, even when one is a predictable phase shift of the other. The code also returns zero for a silent prediction. Check energy to tell them apart.

The identity holds per wave. The program averages each measure separately, so inserting the averages can break it. With *q* the square root of the energy ratio and *c* the direction,

```text
error² = (q − 1)² + 2 q (1 − c)
```

Check it with the misplaced wave: q = 1 and c = 0 give error² = 2. The first term is about size, the second about direction. Now you can say *which* failure you have, and the next sections need that.

<a id="choose-the-time-step"></a>
## Choose how far one prediction reaches

If errors come from feeding back, take fewer, larger steps. One prediction of 20 steps feeds back once where twenty predictions feed back twenty times. The price is a harder prediction, and a model that cannot see far enough cannot make it at all.

It also changes *what* is computed, even with a perfect rule. Put one full cell of dye on the ring and move it right by averaging neighbors, the way many simulators do. To move a quarter of a cell, each cell keeps three quarters of its dye and hands one quarter on. Do that twice:

```text
start                         0       1       0       0
after a quarter cell          0       0.75    0.25    0
after another quarter         0       0.5625  0.375   0.0625

one move of half a cell       0       0.5     0.5     0
```

Both conserve the dye. Both move its center by exactly half a cell. They are different answers. Two half-steps are not one full step, so a model trained on one kind of step is not a drop-in replacement for the other.

Now the wave again, over the same 400 steps, in jumps of 1, 5, 20 and 80:

```bash
python examples/dynamics/time_step.py --output runs/time-step
```

{{receipt:time-step-choice}}

The network that predicts the next wave gains from larger steps, up to 20: fewer copies, fewer copying errors. The one that predicts the change hardly cares. At 80 both fail. The wave now moves 8 cells per prediction, and three convolutions can look only 6 cells to each side. The piece of wave that will arrive is out of view, and the network has to guess it from the piece it can see.

Look at the five numbers. At jumps of 20 their single prediction is off by {{m:time-step-choice:five_20_one}}, far better than either network. Their free run explodes. Fitting showed them only broad waves with up to three humps, and there they are superb. But they also do *something* to finer ripples that never appeared in the data, and one of those they multiply by {{m:time-step-choice:growth_20}} at every use. Rounding always supplies a faint one, around a ten-millionth of the height of the wave. Twenty uses later it is the only thing left.

No one-step score on ordinary data could have warned you. A free run does, in a second.

<a id="training-on-its-own-predictions"></a>
## Training on its own predictions, and how it can fool you

The cure looks obvious. If the model will live on its own output, train it that way: let it run for 16 steps, compare all 16 with the truth, and send the gradient back through the whole run. Simulation papers do this, and so do sequence models that mix their own guesses into training. [Q03](#source-q03) [Q01](#source-q01) It can work well.

It can also win for a bad reason. To see it, make the task unfair. Give every wave its own speed, anywhere from 0.5 to 1.5 cells per step, and *do not tell the network*. From a single snapshot it cannot know.

Four networks, with the same number of updates, model calls, training waves and targets. Half are fed the truth while training, half their own predictions. Half are told the speed.

```bash
python examples/dynamics/rollout_training.py --output runs/rollout-training
```

{{receipt:rollout-training-damping}}

![Three small charts of one wave after 32 steps. Trained on true inputs, the forecast is a full-sized wave in the wrong place. Trained on its own predictions, it is almost a flat line. Told the speed, it follows the true wave.](assets/figures/rollout-damping.svg)

*The same wave after 32 steps, seed 0. The middle forecast has a better error than the left one.*

Compare the first two. The network trained on its own predictions has the lower error, {{m:rollout-training-damping:own_error}} against {{m:rollout-training-damping:truth_error}}, in every seed. A table with one column would say that rollout training works.

Its waves have {{m:rollout-training-damping:own_energy}} of the true energy. Its direction is {{m:rollout-training-damping:own_direction}}. It has learned to make the wave disappear.

This is not a bug in the training. When a network cannot know where the wave will be, the guess with the smallest [average squared error](#squared-error-answers-with-an-average) is the average over all the places it might be, and an average of many shifted waves is flat. The other network has kept a wave of roughly the right size, in a place unrelated to the truth. Neither is a forecast. One of them looks like one.

Then give the network the speed. Now both ways of training follow the wave, and training on its own predictions scores {{m:rollout-training-damping:own_told_error}} against {{m:rollout-training-damping:truth_told_error}} on average. That is a hint and no more: in one seed of three it was the other way round. The missing input did what no training scheme could. {{Ch:task-design}} has the general form: [information that is not in the input cannot be trained in](#a-model-cannot-recover-what-its-input-leaves-out).

**Keep the budgets equal.** A network trained on 16-step runs makes 16 model calls per update. Compare it with one that makes a single call, and you are also comparing sixteen times the training. Give both the same updates, calls and data, as this script does, and change one thing.

<a id="cover-the-motions-you-need"></a>
## Cover the motions you need

A free run visits states you did not plan for. So does the world. Train one network on waves that move right, and one, with the same budget, on waves that move either way. Both are told the speed.

```bash
python examples/dynamics/coverage.py --output runs/coverage
```

{{receipt:motion-coverage}}

The variety pays where it is relevant. For waves that move left, the error falls from {{m:motion-coverage:narrow_left}} to {{m:motion-coverage:varied_left}}. For waves that move right it *rises*, from {{m:motion-coverage:narrow_right}} to {{m:motion-coverage:varied_right}}: the same number of examples now has twice the ground to cover. And for waves faster than any in either set, neither network is usable.

"More diverse data" is not a direction to walk in. List the situations the free run will meet, and check that each is in the data.

<a id="keep-the-total"></a>
## Some things must stay exactly right

Some quantities are not allowed to drift: the amount of water, the money in an account, the number of items in a warehouse. There are two ways to say so. A **soft penalty** adds the violation to the loss, and the model weighs it against everything else. A **hard constraint** builds the rule into the computation, so that no weights can break it.

For a total, the hard version is simple. The network does not decide what each cell will contain. It decides how much crosses each border between two cells. What leaves one enters the other, so the sum cannot change, not even with random weights.

```bash
python examples/dynamics/conserve.py --output runs/conserve
```

{{receipt:conserved-but-wrong}}

The penalty did its job for one step: the total was off by half as much. After 400 steps on its own output it was off by *more* than with no rule at all, and the ripples were worse throughout. The hard version kept the total to the last digits, always.

It did not keep the shape. After 100 steps the hard version is no better than the network with no rule at all, and after 400 it is the worst of the three. In some seeds its ripples grow without limit while the sum of the cells stays perfect. The averaging rule at the top of the receipt shows the opposite failure. Three full cells, carried once round the ring in quarter steps, come home with their total intact and their peak at {{m:conserved-but-wrong:quarter_peak}}.

A conserved total is a rule worth building in. It is not evidence that the answer is right.

<a id="what-the-lab-saw"></a>
## The same things, seen in a laboratory

The Rheon surrogate lab spent the last months of 2026 training models to replace parts of a 3D fluid simulator, and later the whole of it. {{Ch:tools}} says what it is. These are its measurements, mostly on small sealed boxes. "Error" means disagreement with the simulator the models imitate, so none of this says how real water behaves.

**One good step.** A network with 118,629 parameters predicted a complete flow. Placed on the exact state one step before the end, its error at the next output was 0.00194, a fifth of a percent. Its error on the predicted *change* was 1.788, worse than predicting no change at all. Left to run on its own for 600 steps, it finished with 93% of the true energy and a direction of −0.00086. It was moving about as much as it should, in directions that had nothing to do with the truth. [Q05](#source-q05)

**Winning by standing still.** The lab then trained on the model's own predictions, with equal updates and equal model calls, three seeds each. At long range these models had the lower error in every seed. They ended with between 0.0081% and 0.18% of the true energy. They had stopped the fluid. A plain "nothing moves" forecast scored 1.0, and five of the six runs beat it, by 0.004 at most. [Q05](#source-q05)

**Ten times worse alone.** A later model jumps four frames at a time and reads two earlier states. Given true history, its average worst speed error was 0.33%. On its own history it was 4.0%. For the dye carried by the flow, 0.69% became 7.2%. [Q06](#source-q06)

**Variety where it matters.** Training the same model on more varied motions, with an equal budget, cut the dye error in one kind of flow from 12.7% to 8.0% and changed the others a little, some for the worse. The speed error overall improved by 2.4%, where the lab had asked for 10% in advance. [Switching the learned corrections off](#switch-the-learning-off) did slightly better than either. [Q07](#source-q07)

**Conserved and blurred.** One rule for carrying dye past obstacles let the total grow by 61% to 75%. Its replacement kept the total to sixteen digits. In a test with a known answer both were about 64% wrong, and both had flattened the peak to a third. Exact bookkeeping, same blur. A better formula, which draws a sharper profile inside each cell before moving it, cut that error by 37% to 52%. Nothing in it was learned. [Q08](#source-q08) [Q09](#source-q09)

**A better formula instead of a learned correction.** To move dye you look upstream: where was the fluid in this cell a moment ago? The lab had a good formula for that, with a worst error of 0.29% over twelve test cases. It added a small fitted correction. The training loss fell by 24%, and the worst error rose to 0.44%. Then came a better idea: take the slope of the flow on the side the fluid comes from, not the average of both sides. That formula has no trained numbers. Its worst error was 0.0037%. [Q10](#source-q10)

**Two moves or one.** The small table with 0.5625 in it comes from the lab too. Its simulator moves dye at every step. Moving it once per two steps, along exactly the same path, raised the average peak error from 0.0275% to 0.81%, about thirty times. It saved no time worth mentioning. [Q11](#source-q11)

**Corrections that arrive too late.** A natural idea: let the model run, record where it goes wrong, and train on how to get back. In a study of water and air the lab did that once, with a frozen model's mistakes, and an equal-budget control that got ordinary data instead. The corrected model failed at the first saved moment in all 24 test cases. The corrections described the mistakes of a model that, once training began, no longer existed. The usual remedy is to repeat: run, collect, train, run again. [Q02](#source-q02) The lab has not tested that, and says so. (Its reference for water and air turned out to smear, so read this as a result about imitation, not about fluids.) [Q12](#source-q12)

<a id="rollouts-outside-physics"></a>
## The same thing without any physics

| Where | What feeds back | How it goes wrong | What to measure |
|---|---|---|---|
| Forecasting sales | Tomorrow's forecast becomes the day after's input | It settles into a flat average or a steady climb | Error at 1, 7 and 28 days, beside "same as last week" |
| Writing text | Each token joins the prompt | One odd word leads to a stranger sentence, or a loop | Whole answers, not loss per token |
| Speech to text | Words already written guide the next | A repeated phrase, or fluent text over silence | Whole recordings, with silence in them |
| Robots | An action moves the robot to a place the demonstrations never visited | It has no example of getting back | Whole attempts, started from awkward places |
| Games and tools | The world answers each move | An early mistake changes every later question | Finished episodes |

{{Ch:tool-use}} measures the tool version, and {{ch:speech}} covers [repetition and silence](#silence-noise-and-hallucination-probes).

There is one important difference. A sentence can be good in many ways, so a generated text that leaves its reference is not wrong for that. Text drawn from a language model with some randomness also does not average itself flat. A wave has one right answer. Decide which kind you have before you choose a metric.

Four remedies are worth trying, in this order:

1. Give the model the input it is missing.
2. Predict the change, and choose a sensible step.
3. Train on slightly wrong inputs, by adding a little noise to the true ones, so that the model learns to come back. [Q04](#source-q04)
4. Train on its own runs, with equal budgets, watching energy and direction beside the error.

And before all four, ask whether something that needs no training already does the job.

<a id="try-it-dynamics"></a>
## Try it

> **Try it.** Write down your prediction before you run anything.
>
> 1. **A longer free run.** The rollout-trained networks saw runs of 16 steps. Run `rollout_training.py` again with `--steps 100` and a new output folder. Will the ones that were not told the speed stay flat? Look at every seed.
> 2. **More training.** Give `one_step.py` five times the updates with `--updates 1500`. Does the network that predicts the next wave become usable? Does it overtake the one that predicts the change?
> 3. **By hand.** Carry the dye pulse by a quarter cell four times, and by a half cell twice. Which peak is higher, and what is each total?
> 4. **A shop.** A model forecasts tomorrow's sales from the last seven days, with an average error of 4%. To plan a month, somebody feeds its forecasts back in. The monthly plan looks smooth and is praised for it. Which two numbers would you ask for?

<a id="checkpoint-dynamics"></a>
## Checkpoint

> **Checkpoint.** You can say why a 98% accurate step can lead to a useless run, what an error of 1 means, and why a falling rollout error is not good news until you have seen the energy and the direction.
