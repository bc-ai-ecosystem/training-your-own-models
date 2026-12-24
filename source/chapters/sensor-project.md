<a id="project-turn-four-sensor-readings-into-a-useful-prediction"></a>
# Project: turn four sensor readings into a useful prediction

A machine reports temperature, vibration, load and age. You want a warning before it fails. That sounds like one question and is really three: how likely is a fault, how sure are we of that number, and when is it worth sending somebody to look?

This is the first complete project: a task you could write down, data split the way {{ch:data}} asks, baselines, a decision, and a test. The rows are small enough to read. The models are not neural networks, because on a table like this they are the ones to beat.

> **Principle.** A score, a probability and a decision are three different things. Build and check each one separately.
>
> **Use it when** a model's output leads to an action that costs something. **It misleads when** you compare models by one number from a small validation set. The difference may be smaller than the noise.

The machines are fictional and we wrote the rule that breaks them. That lets us check, at the end, something you can never check on real data.

<a id="name-the-input-the-target-and-the-decision"></a>
## Name the input, the target and the decision

| Part | Here |
|---|---|
| Input | Temperature in °C, vibration in mm/s, load from 0 to 1, age in months |
| Target | 1 if the fault happened, 0 if not |
| Independent unit | The machine. Each one gives five rows |
| Decision | Alert when the predicted probability reaches a threshold |
| Missing input | 3% of readings are missing; the model must still answer |

On real data the target needs more words: "a fault within seven days, not counting planned maintenance, using only readings taken before noon today". And you must decide what to do with a machine whose seven days are not over yet. Calling it healthy would be inventing a label.

The five rows from one machine share its wear, so they resemble each other. If some land in training and some in validation, the model can score well by recognising the machine. All five go to the same side. {{Ch:task-design}} and {{ch:data}} explain the reasoning; here it is one function, `split_machines`.

A tiny example of the last row of the table, by hand. Three machines get calibrated fault probabilities of 0.10, 0.35 and 0.60. A visit costs 1. A missed fault costs 4. Visiting pays when probability × 4 is more than 1, so from 0.25 up. Visit the second and third. Nothing about the model decided that. The costs did.

<a id="start-with-a-baseline-you-can-beat"></a>
## Start with a baseline you can beat

The script trains three candidates:

- **Constant.** Gives every row the fault rate of the training set. This is what you can do without looking at the readings
- **Logistic regression.** One weight per input and a sigmoid. It is the model of {{ch:first-model}} with four inputs and a better solver
- **Gradient boosting.** A sequence of small decision trees, each one correcting what the earlier ones got wrong. A tree asks questions such as "is the load above 0.8?", so it can learn thresholds and combinations that a weighted sum cannot [M03](#source-m03)

The hidden rule does contain a jump at load 0.8, so boosting has something to find that logistic regression cannot express. That is a reason to try it. It is not evidence that it wins.

<a id="separate-fitting-calibration-selection-and-testing"></a>
## Give each choice its own data

With 400 machines and five rows each, whole machines are dealt into four sets:

| Set | Machines | Rows | Used to |
|---|---:|---:|---|
| Training | 240 | 1,200 | Fit the models, the scaling and the filling-in of missing values |
| Calibration | 60 | 300 | Correct the chosen model's probabilities |
| Validation | 40 | 200 | Choose the model and the threshold |
| Test | 60 | 300 | Give one final score |

Logistic regression needs every value present and on a similar scale. Missing readings are replaced by the training median, with an extra input saying "this was missing", and each column is shifted and scaled by its training mean and spread. Those numbers come from the training rows only and are saved inside the model. Computing them from the full dataset would let the test machines influence training. [M01](#source-m01)

The boosting model handles missing values itself. Its built-in early stopping is switched off, because it would hold out random rows and split up our machines without telling us. A library default can undo a careful split.

<a id="run-the-sensor-project"></a>
## Run it

```bash
python examples/tiny-ml/train_tabular.py --out runs/classification
python examples/tiny-ml/predict_tabular.py runs/classification/model.joblib --values 72 3.5 0.9 36
```

The first command trains, chooses and saves. The second gives a hot, shaky, heavily loaded machine to the saved model.

When you have finished choosing, and only then:

```bash
python examples/tiny-ml/train_tabular.py --final-test runs/classification
```

{{receipt:sensor-tabular}}

<a id="read-the-first-result-before-tuning"></a>
## Read the first result before tuning

**Average precision** sorts the rows by score and asks how many of the top ones are real faults, averaged over every place you could cut the list. Guessing scores the fault rate, here {{m:sensor-tabular:test_fault_rate}} on the test machines, so read {{m:sensor-tabular:test_ap}} against that and not against zero. {{Ch:evaluation}} has the other metrics.

At the chosen threshold the test set gives this table of counts:

| | Alert | No alert |
|---|---:|---:|
| **Fault** | {{m:sensor-tabular:tp}} | {{m:sensor-tabular:fn}} |
| **No fault** | {{m:sensor-tabular:fp}} | {{m:sensor-tabular:tn}} |

The chosen threshold is {{m:sensor-tabular:threshold}}. **Precision** is the share of alerts that were real: {{m:sensor-tabular:tp}} out of {{m:sensor-tabular:alerts}}, or {{m:sensor-tabular:precision}}. **Recall** is the share of faults that were caught: {{m:sensor-tabular:tp}} out of {{m:sensor-tabular:faults}}, or {{m:sensor-tabular:recall}}. Whether that is good depends on the cost of a visit and the cost of a missed fault.

The script picks the threshold with the best validation **F1**, a compromise between precision and recall. That is a classroom default. In a real project use the costs, as in the three-machine example, or the number of visits your crew can make in a day.

<a id="is-boosting-really-better"></a>
## Is boosting really better?

Boosting won on validation, {{m:sensor-tabular:val_boosting}} to {{m:sensor-tabular:val_logistic}}. The script saved it. Would you bet on it?

That gap rests on 40 machines. There are two cheap ways to find out how solid it is. The first is the grouped bootstrap from {{ch:evaluation}}: draw 40 machines from the 40, with replacement, so that some appear twice and some not at all. Compute the gap again. Do that 2,000 times and look at the spread. Draw machines, not rows, because machines are what you have independent evidence about.

The second is to repeat the whole project from different seeds. And because these machines are fictional, there is a third, which real life does not offer: make 2,000 more and look.

```bash
python examples/foundations/compare_tabular.py --out runs/compare
```

{{receipt:sensor-comparison}}

The interval from the bootstrap runs from {{m:sensor-comparison:first_low}} to {{m:sensor-comparison:first_high}}. Zero sits comfortably inside it. The 40 machines cannot tell the two models apart, and an honest report of the first run says exactly that.

The repeats show the same thing from outside. On 40 validation machines boosting won {{m:sensor-comparison:val_wins}}, with gaps from {{m:sensor-comparison:val_min}} to {{m:sensor-comparison:val_max}}. On 2,000 machines, where the noise is small enough to see through, it won {{m:sensor-comparison:fresh_wins}}. The first edition of this book reported boosting's 0.703 against 0.681 as a result. It was luck. At this amount of data, logistic regression is slightly the better model.

The difference is also tiny: {{m:sensor-comparison:fresh_mean}} on average. Either model would do. What would not do is a decision, a new system to maintain, or a paragraph in a book, built on a gap that small from 40 machines.

<a id="how-the-architecture-changes-the-data-you-need"></a>
### How much data does the better model need?

The same script trains both models on more and more machines and scores them on the 2,000 fresh ones.

| Training machines | Logistic regression | Boosting |
|---:|---:|---:|
| 60 | {{m:sensor-comparison:logistic_60}} | {{m:sensor-comparison:boosting_60}} |
| 120 | {{m:sensor-comparison:logistic_120}} | {{m:sensor-comparison:boosting_120}} |
| 240 | {{m:sensor-comparison:logistic_240}} | {{m:sensor-comparison:boosting_240}} |
| 480 | {{m:sensor-comparison:logistic_480}} | {{m:sensor-comparison:boosting_480}} |
| 960 | {{m:sensor-comparison:logistic_960}} | {{m:sensor-comparison:boosting_960}} |
| 1,920 | {{m:sensor-comparison:logistic_1920}} | {{m:sensor-comparison:boosting_1920}} |
| 3,840 | {{m:sensor-comparison:logistic_3840}} | {{m:sensor-comparison:boosting_3840}} |

Logistic regression is nearly finished learning at 240 machines. It has nine numbers to find (four readings, four "was missing" flags and a bias), and more data does not give it a way to express the jump at load 0.8. Boosting starts well behind, because it has to discover the shape of everything from examples. It catches up somewhere between 240 and 480 machines and then pulls ahead.

So "which model is better?" had no answer without "with how much data?" Plot this curve for your own project by training on a quarter, a half and all of your independent units. A curve that is still climbing says that more data will help. A flat one says it will not, and that you need a better input or a different model.

Look at the last line of the receipt too. Even scoring with the true fault probabilities, the ones we used to roll the dice, gives only {{m:sensor-comparison:ceiling}}. The rest is chance. Apart from luck on a small sample, no model gets past that, and on real data nobody will tell you where the ceiling is.

<a id="a-probability-is-a-claim-that-needs-checking"></a>
## A probability is a claim that needs checking

If the model says 0.8 for a hundred rows, about eighty of them should have faults. Checking that is **calibration**. The script fits a small correction on the calibration machines, which the model has not seen, and then compares claims with reality on the test machines: [M02](#source-m02)

| Test rows, sorted into fifths | Average claim | Faults observed |
|---|---:|---:|
| Lowest | {{m:sensor-tabular:claim_0}} | {{m:sensor-tabular:seen_0}} |
| Second | {{m:sensor-tabular:claim_1}} | {{m:sensor-tabular:seen_1}} |
| Third | {{m:sensor-tabular:claim_2}} | {{m:sensor-tabular:seen_2}} |
| Fourth | {{m:sensor-tabular:claim_3}} | {{m:sensor-tabular:seen_3}} |
| Highest | {{m:sensor-tabular:claim_4}} | {{m:sensor-tabular:seen_4}} |

Claims and reality rise together and stay close. Each line of the table holds only 60 test rows, so differences of a few hundredths mean nothing. To check the numbers more finely you would need more machines.

Calibration describes the past. If the machines get older, the sensors are replaced or the maintenance schedule changes, yesterday's 0.8 may no longer mean 0.8. A confident prediction for a row unlike anything in training is not evidence either. Check units and ranges before the model sees a row, and let the application say "I cannot tell".

<a id="what-each-tabular-control-changes"></a>
## What the settings change

| Setting | Value here | Effect |
|---|---:|---|
| `--machines` | 400 | Independent machines, five rows each |
| `--seed` | 42 | Which fictional machines you get and how they are split |
| Logistic and ridge `alpha` | 1 | Larger values hold the weights closer to zero. Logistic regression called this `C`, the other way up, before scikit-learn 1.10 |
| Boosting `learning_rate`, `max_iter` | 0.06, 120 | How much each tree corrects, and how many trees. Halve one, double the other |
| Boosting `max_leaf_nodes`, `min_samples_leaf` | 7, 25 | How detailed one tree may get, and how many rows must back up each answer |

The training folder holds the model, the settings, the validation scores and the list of machines in each set. The model file is a **joblib** file, and opening one can run code. Load only your own. [M24](#source-m24)

<a id="inference-on-the-cpu-and-what-the-gpu-changes"></a>
### Where it runs

On the CPU, in a fraction of a second. These models have no GPU switch and do not need one. To serve them you need the saved file, the four inputs in the right order and units, and `nan` for a missing reading. Zero is a temperature. It is not a way to say "missing".

<a id="change-the-output-predict-a-number-instead"></a>
## Predict a number instead

Same inputs, different target: a fictional number of hours left.

```bash
python examples/tiny-ml/train_tabular.py --task regression --out runs/regression
python examples/tiny-ml/train_tabular.py --final-test runs/regression
```

{{receipt:sensor-regression}}

The constant now predicts the average, and logistic regression is replaced by **ridge regression**, a least-squares line with its weights held back a little. There is no threshold and no calibration.

**Mean absolute error** is the average miss, in hours. **Root mean squared error** charges more for large misses. **R²** compares your squared error with that of always answering the average: 1 is perfect, 0 is no better, and below 0 is worse.

Ridge won, by {{m:sensor-regression:val_ridge}} hours to {{m:sensor-regression:val_boosting}} on the validation machines. You know by now what to think of that gap. The same script, data and seed under an older version of scikit-learn chose boosting instead, because the trees come out slightly differently there. When a software update can change the winner, there was no winner. The rule behind the hours is close to a straight line plus a random 20 hours or so, and there is little for the trees to find.

If you predict several numbers at once, watch their units. A squared error in millimetres and one in dollars do not add up to anything sensible, and the larger one takes over. Scale each target by its training spread first, and convert back before you report.

One number cannot say "probably 40 hours, but possibly 5". If that matters, train a model to predict a low and a high value, and check how often the truth falls between them.

<a id="sensor-project-try-it"></a>
## Try it

1. Run the first command with `--seed 7` and a new output folder. Before you look, say how surprised you would be if logistic regression won.
2. A visit costs 1 and a missed fault costs 4. On the 200 validation rows, work out the total cost of visiting everything and of visiting nothing. Then change the script to report the cost at thresholds 0.25 and at the one it chose. Is the difference large enough to act on?
3. Change `split_machines` so that it deals out rows instead of machines. Predict what happens to the validation score. Then explain why the answer would change if each machine had a hidden defect that no sensor reports.
4. A different kind of data: a clinic wants to predict missed appointments. Name the independent unit, a feature that would not be known in time, the two kinds of mistake and who pays for each, and the baseline you would try before any model.

<a id="checkpoint-what-you-should-now-be-able-to-do"></a>
## Checkpoint

You can say which data chose the model, which corrected its probabilities, which set the threshold, and which one you have used once. When somebody tells you that model A beats model B, you ask on how many independent cases.
