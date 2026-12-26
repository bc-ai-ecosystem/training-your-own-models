<a id="decide-whether-the-model-actually-improved"></a>
# Decide whether the model actually improved

Your new model scores 78%. The old one scored 53%. That looks settled, and it may still be luck: a handful of test cases that happened to suit the new one. Or the old one may have been a poor opponent. Or 78% may be the wrong number to look at. This chapter is about being able to say "better" and mean it.

> **Principle.** An improvement is a difference between two systems, measured on the same cases, larger than the difference luck would make, against the best simple alternative you have.
>
> **Use it when** you choose between two versions, or report a result. **It misleads when** the test cases do not resemble real use. A careful comparison on the wrong cases gives a precise answer to a question nobody asked.

<a id="make-the-baseline-answer-first"></a>
## Make the baseline answer first

Before training, let the simplest plausible system answer the validation cases, and save its answers. A few that cost almost nothing:

| Task | Simple system |
|---|---|
| Choose a label | Always the most common label; a few keyword rules |
| Predict a number | The training average, or last week's value |
| Find a document | Count shared words, and favor rare ones |
| Generate text or images | The pretrained model, untouched, with a careful prompt |
| Predict what happens next | Nothing changes |

Save the outputs, not just the score. A month from now you will remember the old system as worse than it was.

Then choose one **primary metric**, the number you are trying to move, and two or three **guardrails**, the numbers that must not get worse: a rare class, the response time, the share of answers that a program can read.

<a id="beat-the-best-simple-method"></a>
## Beat the best simple method, not the weakest

It is easy to win against "always the most common label". The result means little if a slightly less simple method would have beaten you both.

The Rheon surrogate lab has a clear example. It trained 35 models to predict a fluid simulator's complete next state on a GPU. The best of them had worst-case pressure errors around a twentieth of a percent. Beside them ran the simulator's own arithmetic, written as an ordinary GPU program with nothing learned in it. On the same 64 cases its worst error was smaller than that of every one of the 35, and its median time was 7.6 to 31 times lower. The cases even came from scenes the models had been trained on. [H05](#source-h05)

The scenes were small sealed boxes of water, where the ordinary method is cheap, so this is no verdict on learned simulators everywhere. It did change what the lab trains next. That is the use of a strong baseline: it tells you where learning has something left to add.

So ask what a skilled person would do *without* training. A formula, a search, a rule, a library. Give it an honest afternoon, and compare with that.

<a id="classification-needs-more-than-one-accuracy-number"></a>
## Classification needs more than one accuracy number

A detector inspects parts. Twenty are really defective. It finds 18 of them, and raises 12 false alarms.

- **Recall** asks how many of the defective parts were found: 18 / 20 = 0.90.
- **Precision** asks how many of the alarms were real: 18 / 30 = 0.60.

Suppose there were 1,000 parts. The detector was right about 986 of them, so its accuracy is 98.6%. That number is true, and it hides the 12 false alarms and the 2 missed defects, which are all you care about. A detector that never rings would score 98.0%.

A **confusion matrix** is the table that shows it all: true classes in rows, predicted classes in columns, counts in the cells. Look at it before any single number. **F1** folds precision and recall into one number, their harmonic mean, which is useful for ranking and hides which of the two went wrong.

With several classes, say how you average. A **macro** average counts every class equally. A **micro** average counts every case equally, so large classes dominate. An average can rise while the class you care about falls.

When the answer is a number, use the average absolute error, in units you can picture, and look at the errors for small and large values separately. If one kind of mistake costs more, score with the costs from your contract.

<a id="score-the-change-not-only-the-state"></a>
## Score the change, not only the state

Some tasks have an answer that is almost the same as the input: tomorrow's temperature, the next frame of a video, a lightly edited sentence. Here a good score comes free.

It is 20.0 degrees now and it will be 20.3 in an hour. A model predicts 20.6. Its error is 0.3 degrees, about 1.5% of the temperature, which sounds excellent. But the temperature *changed* by 0.3 and the model said 0.6. It was wrong by 100% of the only thing it had to predict. "No change" would have done as well.

The forecast "nothing changes" is called **persistence**. Whenever the output resembles the input, report it, and report your error as a share of the change. {{Ch:dynamics-and-rollouts}} builds on this.

<a id="small-samples-have-uncertainty"></a>
## Small samples have uncertainty

Your model gets 18 of 20 cases right. The score is 90%. What you want to know is how it would do on all the cases you have not collected, and 20 cases say only that it is probably between 70% and 97%. This range is a **95% confidence interval**: a recipe that, used many times, catches the true value about 95 times in 100.

For a quick guess, the interval reaches at most about 1 / √n to either side. Twenty cases give ±22 points, a hundred give ±10, a thousand give ±3. To halve the uncertainty you need four times the cases. If two models differ by one point on 200 cases, you have learned nothing yet.

<a id="compare-the-two-models-case-by-case"></a>
### Compare the two models case by case

Test both models on the same cases and subtract, case by case. Hard cases are hard for both, and the subtraction cancels that. What remains is the difference you want.

Do it by hand once. Ten customers each sent ten messages. This row shows how many *more* messages the new model got right for each customer:

```text
+3  +1   0  +2  -1  +2   0  +1  -2  +4        average +1.0
```

The average is one more message in ten. How much would it wobble with ten other customers? Subtract the average from each number, square, add up: 30. Divide by 9, one less than the number of customers, and take the root: 1.83. That is the typical distance of one customer from the average. The average of ten customers wobbles less, by 1.83 / √10 = 0.58. Two of those on either side give the interval: from -0.2 to +2.2.

Zero is inside. The new model may be better, and these ten customers cannot show it.

<a id="resample-the-groups"></a>
### Let the computer do it, by group

The **bootstrap** replaces the formula with a simulation. [H10](#source-h10) Pretend your ten customers are the whole world. Draw ten from them at random, allowing repeats, and compute the average. Do that ten thousand times. The middle 95% of those averages is your interval. It works for most metrics, including many with no handy formula.

What matters is *what* you draw. Draw the independent things, the customers, and take all their messages along. If you draw single messages, you pretend to have a hundred independent facts when you have ten.

Try it on the two models from {{ch:data}}. The program needs one saved row per case, and it needs the smallest gain worth having, chosen before you look. Here that is five points, or 0.05.

```bash
python examples/evidence/bootstrap_compare.py compare runs/leaky-split/predictions.csv \
    --baseline nearest --candidate line --group machine --margin 0.05 --out runs/bootstrap
```

{{receipt:bootstrap-comparison}}

The straight line leads by {{m:bootstrap-comparison:difference}}, a huge margin, on {{m:bootstrap-comparison:cases}} rows, which sounds like plenty. But those rows are {{m:bootstrap-comparison:groups}} machines. Resampled by machine, the interval runs from {{m:bootstrap-comparison:low}} to {{m:bootstrap-comparison:high}}. The honest verdict is *{{m:bootstrap-comparison:verdict}}*. Treat the rows as independent and the interval shrinks to {{m:bootstrap-comparison:row_low}} to {{m:bootstrap-comparison:row_high}}, and you announce a victory.

On a thousand fresh machines the estimated gap for this same pair is {{m:leaky-split:saved_gain}}. The line still wins, by less than half the first estimate. Even a thousand machines are a sample.

Can the interval itself be trusted? That can be tested too: invent many test sets where the true difference is known, and count how often the interval contains it.

```bash
python examples/evidence/bootstrap_compare.py coverage --out runs/bootstrap-coverage
```

{{receipt:bootstrap-coverage}}

It should be 95%. Resampling rows falls far short, and more groups do not cure it. Resampling groups comes close when there are many groups, and drops to {{m:bootstrap-coverage:group_5}} when there are five. With few groups the interval is too narrow even when done properly, a known weakness. [H11](#source-h11) So with a handful of groups, your real doubt is larger than the interval shows.

[Practical Data Analysis](https://mrscripty.github.io/practical-data-analysis/), a sibling of this book, takes the statistics further.

<a id="write-the-decision-rule-first"></a>
## Write the decision rule before the result

Once you have seen a number, you will find a reason to like it. So write the rule first, with three outcomes:

- **Adopt** if the whole interval is above zero and the average gain is at least the smallest gain worth having.
- **Keep the baseline** if the whole interval is below that smallest useful gain.
- **Inconclusive** in every other case. Collect more groups, or stop.

The third line is the one people leave out. Without it, every weak result gets rounded up to a win. Inconclusive is a finding. It says this test could not have settled the question, which is worth knowing before you build on it.

The second line can surprise you. A gain can be real and too small to be worth the trouble. With enough cases, almost any two models differ.

`templates/experiment-plan.md` has a place for the rule. Fill it in, save it, then run.

<a id="switch-the-learning-off"></a>
## Run once with the learning switched off

You trained something, and the whole system now works. Did the training do it? The surrounding code, the preparation, the rules and the pretrained parts are all still there, and they were working too.

Find out by removing only the learning. Set the learning rate to zero, or train on shuffled labels, or replace the learned part with "add nothing". Run everything else exactly as before.

The lab did this with a fluid model in which a network adds corrections to a fixed calculation. Its two trained versions had average worst-case speed errors of 4.01% and 3.92%. With the corrections switched off, the error was 3.74%. [H02](#source-h02) The network had been trained, and on that measure the system was slightly better without it. Comparing the two trained versions with each other could never have shown this.

<a id="test-behavior-outside-the-easiest-distribution"></a>
## Test behavior, not only averages

An average says how often the model is right. Paired tests say *why*.

Change one fact and see whether the answer follows. "Send 3 boxes" becomes "send 5 boxes": the quantity should change and nothing else. Then change only the wording and see that the answer stays. For an image classifier, keep the object and change the background. If the answer follows the background, you know what it learned.

Add a small set of awkward cases: an empty input, contradictory facts, something off-topic, a case where the right answer is "I can't tell". Write it before training, while you are still curious about failures.

<a id="generated-outputs-need-decomposed-tests"></a>
## Take generated answers apart

A generated answer can fail at several points, and one score mixes them up. Test in order, and stop at the first failure.

1. Can a program read it? (If you asked for a table, is it a table?)
2. Are all the parts there, with allowed values?
3. Are the values *right*? A perfectly formed answer with the wrong account number is wrong.
4. Should there have been an answer at all?

If the model was given documents to work from, ask first whether the right passage was among them. If it was not, the fault lies in the search and not in the model.

For style, pictures and sound, people have to judge. Give them a list of things to look for, show the two systems' outputs in random order without names, and keep the prompts and seeds fixed. The chapters on images and sound say what to look and listen for.

<a id="calibration-and-abstention"></a>
## Calibration and abstention

A model that says 0.9 should be right nine times out of ten when it says so. If it is, it is **calibrated**. Do not assume it. Gather all the cases it scored near 0.9 and count. {{Ch:decisions}} shows how to correct it, on data set aside for that purpose.

A trustworthy confidence lets the model pass difficult cases to a person. Then two numbers belong together: the accuracy on the cases it answered, and **coverage**, the share it answered. Either alone is easy to fake. A model that answers only its easiest case can be right every time.

<a id="loss-and-task-quality-can-disagree"></a>
## Loss and task quality can disagree

The loss is what training pushes down. It stands in for what you want, and the two can part company. A language model lowers its loss by getting the punctuation right while it still picks the wrong tool. A classifier can become more confident about cases it already had right, so the loss falls and no answer changes.

Watch both. Run the task's own test at a few saved points during training, and choose the version by that test and the guardrails, on validation data. If the loss improves and the task gets worse, look at the labels and at what the loss rewards before you change the model.

<a id="open-the-test-set-once"></a>
### Open the test set once

Freeze the metric, decision rule, baseline and candidate before scoring both systems on the same untouched cases. [U02](#source-u02) Every choice you make by looking at a score teaches *you* something about those cases. After fifty choices, the validation score is flattering, because you kept what suited it. That is what the test set is for. It stays closed until you have stopped choosing, and then it is opened once.

If the test reveals a problem, by all means fix it. But that test has now been used. The next honest claim needs new cases. {{Ch:run-records}} suggests keeping a log of every opening.

<a id="an-evaluation-report-you-can-use"></a>
## An evaluation report you can use

Half a page is enough. The task and the data version. How the split was made and by which group. The baseline and the candidate. The primary metric with its interval and with counts. The guardrails. The rule you wrote down first, and which of the three outcomes it gave. What you did not test.

Then five failures, chosen to be typical and not to be kind, sorted into a few types: wrong label, missing field, invented fact, cut-off input, should have declined. That list is usually the most useful part, because it says what to do next.

<a id="exercises-4"></a>
## Try it

1. Take the row of ten customers. A colleague suggests dropping the customer with -2 because "that account is unusual". Predict what happens to the interval, then compute it. When would dropping that customer be legitimate?
2. Run `compare` again with `--margin 0.6`. Predict the verdict first. What does it say that "inconclusive" did not?
3. Run `leaky_split.py --machines 400 --seeds 5 --out runs/leaky-400`, then compare again on its predictions. Predict what happens to the width of the interval with five times as many machines.
4. A speech recognizer is tested on 600 recordings from 12 speakers. What do you resample, and what would you say about a two-point improvement?

<a id="checkpoint-evaluation"></a>
## Checkpoint

You can state a comparison in one sentence that names the baseline, the difference, its interval, the number of independent groups, and the outcome of a rule you wrote before you looked. You have also run the system once with the learning switched off.
