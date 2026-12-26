<a id="task-design"></a>
# Turn a wish into a prediction task

"I want an AI that helps the bakery" is a wish. You cannot train it, because nothing in the sentence says what goes in, what comes out, or how you would notice it was wrong. The usual next move is to choose a model. That leaves the hard question untouched and adds a second one.

This chapter is about the page you write before the model. It takes an hour. It decides more about the result than anything you do afterwards.

> **Principle.** A model can only turn the information it is given into the answer it was shown. Decide both before you decide anything else.
>
> **Use it when** you start a project, and again when a trained model disappoints you. **It misleads when** you treat the page as finished. Real data will correct it, usually in the first week.

<a id="from-a-wish-to-seven-answers"></a>
## From a wish to seven answers

A bakery wants help. After some talk, the wish turns out to be about bread: some days forty loaves are thrown away, and some days the shelf is empty by noon. Now the questions have answers.

| Question | The bakery's answer |
|---|---|
| What comes out? | A number: loaves of rye to bake |
| For what, exactly? | One product, one shop, one day |
| When must the answer exist? | 18:00 the evening before |
| What is known at that moment? | Past sales, the weekday, holidays, today's *forecast* for tomorrow |
| What does a mistake cost? | A leftover loaf costs $1. A missing loaf loses a $3 sale |
| What do we do today, without a model? | Bake what we sold on the same weekday last week |
| When would we give up? | If a season of trying does not beat that rule by $20 a day |

Four of these rows deserve a second look, because each hides a way to fail.

**The unit of prediction** is the "for what, exactly" row. It says what one example is. Predicting a day's total for all products is a different task from predicting one product, with different data and different mistakes.

**The prediction time** decides which columns are allowed. Your records contain tomorrow's actual weather, because by now tomorrow has happened. The baker will not have it at 18:00. If you train on the weather that occurred, the model looks good on old data and gets worse the day you use it. For every input column, ask: at what moment does this value exist?

**The target** is what the records call the right answer. The bakery records sales and wants demand. When the shelf empties at 60 loaves, keep the observation as a lower bound. Dropping sellouts removes busy days. Record requests after the shelf empties or try a larger supply on selected days to learn how much demand went unseen.

**The cost of a mistake** decides what "better" means. Suppose tomorrow's demand is 50.

| Forecast | Mistake | Cost |
|---:|---|---:|
| 45 | 5 too few | 5 × $3 = $15 |
| 55 | 5 too many | 5 × $1 = $5 |

Both forecasts are wrong by five loaves. One costs three times as much. If you score models by average error alone you will call them equal, so write the cost down now and score with it later. With observed demand, minimizing this cost targets the conditional 75th percentile because 3/(3 + 1) = 0.75. Quantile loss fits that target. It cannot tell you how many people walked away from an empty shelf. [U04](#source-u04)

The last two rows protect you from yourself. The rule you use today is the **baseline**: the score to beat. The giving-up line is easy to write before you have spent a month and hard to write after.

<a id="the-prediction-contract"></a>
## Put it on one page

Those answers, written down, are the **prediction contract**. The companion has a form for it in `templates/prediction-contract.md`. It is a contract in a plain sense: the training code, the test and the program that uses the model must all agree with it, and a change to it is a change to the project. You will write one for your own idea in {{ch:independent-project}}.

A quick test of whether it is finished: give the page and one input to a careful friend. If they cannot say what a correct answer would look like, a model cannot either.

<a id="a-model-cannot-recover-what-its-input-leaves-out"></a>
## A model cannot recover what its input leaves out

Here is the most expensive mistake on that page. It produces a model that trains, runs and can never work.

The Rheon surrogate lab trains models to imitate a fluid simulator. One of its experiments looks at the simplest motion a liquid can have: in a layer one meter deep, some depths slide left and others right, and friction between the layers slowly stops them. How fast it stops depends on the **viscosity**, the thickness of the liquid. Honey stops sooner than water.

The lab started two simulations with exactly the same speeds at every depth. One liquid had no viscosity, the other had some. After two seconds the first was still moving at full speed and the second had 4.3% of its speed left. Now ask a model to predict the speeds after two seconds, and give it only the starting speeds. It receives the same numbers in both cases, so it must give the same answer in both cases, and the right answers are far apart. Whatever it says, it is at least 91.8% wrong about one of them. That figure comes from the two right answers alone. No model was involved in computing it, so no model can beat it. [H02](#source-h02)

You can check the argument with two numbers. Say the right answers are 100 and 10. Answer 100 and you are 900% wrong about the second. Answer 10 and you are 90% wrong about the first. The best compromise is about 18, which is 82% wrong about both. The formula is the distance between the answers divided by their sum: 90 / 110 = 82%.

Then the lab told the model the viscosity. A law with two adjustable exponents, fitted to 20 runs, was enough. It found that the rate of slowing grows with viscosity to the power 1.0018 and with the number of waves in the starting motion to the power 1.9821. Physics says 1 and 2. On runs it had not seen, it got the rate within 5% in 28 of 28 cases. Without the viscosity the same fit managed 0 of 28. [H01](#source-h01)

One missing column cost more than any network could repair.

<a id="run-the-missing-input-experiment"></a>
### Run a small copy of it

`missing_input.py` contains its own simulator, about ten lines long, and repeats the experiment on flows it makes itself.

```bash
python examples/evidence/missing_input.py --out runs/missing-input
```

{{receipt:missing-input}}

The first two rows are about the model that was not told. The floor of {{m:missing-input:floor}} is the best any model could do on the hardest pair, even one that had memorized both answers. The fitted law did worse than the floor, as a real model will.

The rest is about the model that was told, and it contains a second lesson. All {{m:missing-input:rate_pass}} test cases passed the check on the *rate*. Only {{m:missing-input:end_pass}} of {{m:missing-input:cases}} passed the check on the *speed after two seconds*. In the worst case a rate error of {{m:missing-input:worst_rate_error}} became a speed error of {{m:missing-input:worst_end_error}}, because the small error was applied again at every moment. The lab saw the same: its largest miss turned a 2.03% rate error into 6.59% at the end, and 8 of its 32 cases failed the 1% target they had been set. [H01](#source-h01) A model can pass the check you thought of and fail at the thing you wanted. So test the thing you wanted. {{Ch:dynamics-and-rollouts}} is about this kind of growth.

<a id="ask-whether-the-answer-is-in-the-input"></a>
### Ask whether the answer is in the input

You rarely get to prove the point this neatly, but you can always ask three questions.

1. **Could an expert do it from the input alone?** Not "with experience", but from exactly the columns or pixels the model gets. A photograph of a sealed box does not show what is inside.
2. **Are there two rows with the same input and different answers?** Search for near-twins in your data. If identical support messages went to different teams, something else decided, and it is not in your input.
3. **Does adding one column change the error?** Fit something quick with and without it. A large drop tells you what the task depends on.

When information is missing you have four honest choices: get the missing input, predict a range of outcomes instead of one, narrow the claim to cases where the input suffices, or let the model say it does not know. A larger model is not among them.

<a id="when-not-to-train"></a>
## When not to train at all

- **The rule is known.** Converting units, checking a date, applying a published fee table: write the code and test it. A trained version adds mistakes and removes the explanation.
- **The answer changes faster than you retrain.** Today's stock belongs in a database that you look up. {{Ch:domain-knowledge}} and {{ch:retrieval}} cover the case where a model should read the answer instead of remembering it.
- **The baseline is good enough.** If last week's sales already meet the need, you are finished, and early.
- **You cannot tell right from wrong.** With no way to judge an answer there is no training signal and no test.
- **There are too few cases.** Ten recorded failures can start a rule or a checklist. They cannot support a model and an honest test of it.
- **A mistake cannot be undone.** Do not let a first model act alone where an error injures somebody or cannot be reversed.

<a id="generalize-the-project-to-your-own-input-to-output-task"></a>
## Choose the output, then the loss, then look for the trap

The shape of the answer you want decides how a model represents it, and that decides which loss fits. Treat this table as a place to return to. Several rows use words that later chapters explain. A **logit** is a model's raw score, before it is turned into a probability.

| Desired output | Representation | Starting objective | Important trap |
|---|---|---|---|
| One of K exclusive classes | K logits and one integer label | multiclass cross-entropy | It assumes exactly one label is right |
| Any subset of K labels | K independent logits and K yes/no labels | binary cross-entropy per label | A missing annotation is not automatically a "no" |
| One or several numbers | one or several continuous outputs | mean absolute error, mean squared error, or Huber (a mix of the two) | Units and target scales change the objective |
| A bounded fraction | sigmoid output | a loss matching what the fraction represents | A proportion, a probability and an arbitrary score out of ten mean different things |
| A label for every pixel | class logits at every pixel | per-pixel cross-entropy | Mostly-background images hide total failure on the object |
| Keypoint locations | coordinates, or one heat map per point | coordinate regression or a heat-map loss | Resizing and cropping must move the coordinates too |
| A label for every position in a sequence | one label distribution per position | cross-entropy on real positions | Padding must not count as a target |
| A sequence of any length | tokens with an end marker | next-token cross-entropy | Several outputs may be right; exact match misleads |
| An unordered set of objects | slots, each with a class and a location | matching first, then class and location losses | An arbitrary order in the labels teaches contradictions |
| A ranked list | a score for each query and document | pairwise or contrastive ranking loss | A document nobody labeled may still be relevant |

If the output has two parts, the losses are added with a weight: `total = first + weight * second`. That weight is an exchange rate between two kinds of mistake. Write down what it means, or it will be chosen by whichever loss has the larger units.

If the input has two parts, say a photograph and four sensor readings, train on each alone as well as on both together. An input that was supposed to help may add nothing, or may turn out to be a shortcut.

Notice that no row names an architecture. A neural network earns its place when useful features are hard to write by hand, when position or order matters, or when a pretrained model already knows something useful. For a modest table of numbers, fit a line and a set of decision trees first. {{Ch:sensor-project}} does exactly that.

<a id="four-gates"></a>
## Four gates between here and a useful model

A project can fail in four separate places. Passing one gate says nothing about the next, so take them in order.

1. **Data.** The examples are valid, clearly labeled, allowed to be used, and split so that the test is fair. {{Ch:data}}.
2. **Correctness.** A tiny run learns, and a saved model gives the same answers after loading. {{Ch:training-loop}} and {{ch:diagnosis}}.
3. **Feasibility.** The real run fits in memory, time and disk, measured and not guessed. {{Ch:memory-and-compute}}.
4. **Quality.** On held-out cases the model beats the baseline by enough to matter. {{Ch:evaluation}}.

They are ordered by cost. An unclear label found at gate 1 costs an afternoon. Found at gate 4, it costs everything in between. {{Ch:independent-project}} walks your own project through all four.

<a id="exercises-task-design"></a>
## Try it

1. Compare the two thinnest liquids by adding `--pair 0.00125 0.0025`. Before you run it, predict whether the floor rises or falls. Afterwards, check it by hand from the two speeds it prints.
2. Run it with `--train-cells 8`, which trains on a coarser simulator. Predict which of the two exponents will move further from physics.
3. A clinic wants to predict, at the moment of booking, whether a patient will miss the appointment. The table has these columns: age, days until the appointment, number of reminders sent, whether the patient confirmed by phone, past missed appointments. Which may the model use? What single question decides?
4. Take a wish of your own and fill in the seven answers. Then find two cases with the same input and different right answers. If you find them easily, say which missing input separates them.

<a id="checkpoint-task-design"></a>
## Checkpoint

You can describe your task without naming a model: what one example is, what is known at prediction time, what comes out, what each kind of mistake costs, and which simple rule you must beat. And you can say why more layers would not help a model whose input leaves out the answer.
