<a id="make-a-run-reproducible-and-recoverable"></a>
# Leave evidence you can check later

In three months you will find a folder called `final_v2_good` with a weight file in it. You will want to know what data it saw, which code made it, and whether the 91% in your notes belongs to it. The weights cannot tell you.

> **Principle.** A result is worth what you can check about it later. Save enough to run it again, and enough to recompute its score without running it again.
>
> **Use it when** a run takes longer than a coffee, or when somebody will rely on its number. **It misleads when** record-keeping replaces thinking. A perfect record of a bad comparison is still a bad comparison.

This chapter needs no special tool. A folder, Git and a few lines of Python do the job. {{Ch:tools}} describes a program that automates much of it, once you know what you are automating.

<a id="save-the-experiment-rather-than-only-the-weights"></a>
## Save the experiment, not only the weights

One folder per run, never used twice. In it:

- the weights, and everything needed to use them: the shape of the model, the tokenizer or column order, the preparation settings, the names of the classes
- every setting as it was *used*, defaults included, because defaults change when a library is updated
- which code: the commit
- which data: the hash of each file
- the versions of Python and the main libraries, and the graphics card
- the predictions on every validation case, one row each
- the log

A name is not enough for a model you downloaded or a library you installed from a branch, because the contents behind a name can change. Write down the exact revision, the long code, not the word "main".

The training scripts in this book write a `receipt.json` with much of this. The boxes you have been reading are made from those files.

<a id="run-from-committed-code"></a>
### Run from committed code

If you run edited files that you never saved in Git, the code that made the result may no longer exist by evening. Commit first, then run, and record the commit:

```bash
git status --short       # should print nothing
git rev-parse HEAD       # the code that is about to run
```

Trying things out in a messy folder is fine. Call those runs scratch, and do not quote them. When one of them looks good, commit and run it again.

<a id="record-inputs-by-content"></a>
### Record inputs by their content

A file name says what somebody called it. A **hash** is computed from the bytes, and changes when one of them does.

```bash
sha256sum data/train.jsonl data/validation.jsonl data/test.jsonl
```

Record the hashes of what went in and of what came out. If the output of one step is the input of the next, the hashes link up, and you can follow a score back through the model and the prepared data to the raw files. That chain is called **lineage**. When a mistake turns up in one file, lineage says which results are affected.

<a id="write-the-rule-then-check-then-spend"></a>
## Write the rule, check cheaply, then spend

Two things happen before a long run.

**Write the decision rule.** {{Ch:evaluation}} explains it: what you compare, by which number, and what you will do for each of the three outcomes. Put it in the experiment plan and commit the file. Git dates can be set by the author. For proof of timing, lodge the plan with an independent timestamping service before the run. [U05](#source-u05)

**Do a preflight.** Spend one minute trying to make the run fail before it spends eight hours. Read all the input files and check their hashes. Run two updates at the largest input size. Save, load and evaluate once. Check the free disk space against the size of all the checkpoints you plan to keep. Most long runs that die do so at the first save or the first evaluation, on something this would have found.

<a id="randomness-has-several-sources"></a>
## Randomness has several sources

Starting weights, the order of the examples, dropout, augmentation and sampling all use random numbers. Set the seed of each generator you use: Python's, NumPy's, PyTorch's, and those in the data-loading processes.

Set a seed and test replay on the same machine with the same software. It does not promise the same numbers on another card or in another version, and some GPU operations vary by themselves. PyTorch says so plainly. [F14](#source-f14)

A seed also hides something. If model A beats model B with seed 7, seeds 8 and 9 may disagree. Before you believe a small difference, run both with several seeds and look at the spread. If the difference disappears in the spread, report that.

<a id="checkpoints-serve-different-purposes"></a>
## Checkpoints serve different purposes

A checkpoint for *using* the model needs the weights and the preparation. A checkpoint for *continuing* the training needs more: the optimizer's memory of past gradients, the step number, which sets the learning rate, and the state of every random generator, including the one that decides which examples come next.

An adapter ({{ch:adapters}}) is smaller still. It holds only the changes to a base model, and it is useless, or quietly wrong, on any other base. Store the exact base revision with it.

Save to a temporary name first, and rename the file when it is complete. If the power fails halfway, the previous checkpoint is still whole. Never delete the last good one before the new one has been loaded once. How often to save? As often as the work you are willing to lose.

<a id="practice-interruption-on-a-tiny-run"></a>
## Resuming is not the same as continuing

"The run resumed without an error" and "the run went on as if nothing had happened" are two claims. Try them on something small.

`resume_drill.py` trains one small model without a break. It then stops copies of the same run halfway and lets a fresh Python process pick each of them up, from checkpoints that leave something out.

```bash
python examples/evidence/resume_drill.py --out runs/resume-drill
```

{{receipt:resume-drill}}

Every one of them resumed without a complaint. Only the complete checkpoint arrived at the same weights, bit for bit.

Look at the last one, which had kept nothing but the weights. It reached the *lowest* loss of all. It is also the most broken: without the step number it started counting from zero and trained for 600 updates where the others had 400. If you had compared it with another method, you would have credited the method with the extra training.

Not every project needs an exact continuation. Every project needs to know which kind it has. Write one of these in the record: "continues identically, tested", or "resumes with a new order of examples".

<a id="recompute-the-claim"></a>
## Recompute the claim

A summary is something a program or a person wrote. The predictions are the evidence. If you saved one row per case, anybody can compute the score again in a second.

```bash
python examples/evidence/recheck.py runs/leaky-split
```

`recheck.py` reads `predictions.csv`, computes the accuracy of each model, and compares it with `summary.json`. Now open `summary.json` in an editor, raise one score by three points, and run it again. It objects. It also notices rows that were dropped, rows that appear twice, and changes to the set of case IDs. Swapping predictions while preserving accuracy can escape this check. Compare saved outputs by ID to catch that.

The last check deserves its own rule. **Matching counts are not matching cases.** Two results on "200 test cases" can be compared only if they are the same 200. A split made again with another seed has the same size and other contents. Compare the list of case IDs, or its hash:

```bash
python examples/evidence/recheck.py runs/new --same-cases-as runs/old
```

Do this to your own results first. The most likely author of a wrong summary is you, last month, copying from the wrong window.

<a id="logs-should-answer-operational-questions"></a>
## Logs should answer questions

During the run you want to know: is it learning, is it healthy, when will it finish? So log the step, the training loss, the learning rate, the validation score, the time, the speed with its unit, and the peak memory. Add what your project tends to get wrong, such as the number of inputs that were cut off.

Keep a few fixed examples and save the model's answers to them at every evaluation. A number shows that something changed. An example shows what.

Some training libraries send logs to a website by default, or upload the model at the end. Search the settings for words such as `report_to` and `push_to_hub`, and turn off what you did not ask for, before private data leaves the machine.

<a id="log-every-opening-of-the-test-set"></a>
### Log every opening of the test set

Keep a small text file with one line for each time the test set was scored: the date, the model, the commit, the reason. One line is a test. Nine lines are a second validation set, whatever the file is called. The first project in this book refuses to score the same model on its test set twice, for this reason.

<a id="a-minimal-run-ledger"></a>
## A minimal run ledger

The ledger is one table for the whole project, one row per run. Two invented rows:

| Run | Question | Data | Commit | Result | Status | Next |
|---|---|---|---|---|---|---|
| 014 | Does a second hidden layer help? | v3 | `a41f…` | +0.4 points, interval -1.1 to +1.9 | inconclusive | more sites, not more layers |
| 015 | Same with a larger batch | v3 | `a41f…` | none | failed: out of memory at first update | halve the batch |

Row 015 is as useful as row 014. **Keep the failures**, with the step at which they failed. They stop you trying the same thing again in spring, and they are the honest answer when somebody asks how you arrived at your settings. If you tried thirty versions and show one, say thirty.

A run worth keeping also gets one page of its own, the **run card**: what was done, why, what came out, what it does *not* show, and what would be needed to do it again. The surrogate lab writes one for every model it keeps, more than two hundred so far. The part to copy first is the sentence in each that says what the number is not. One of them warns that a column named "validation" had been computed on training cases. [H06](#source-h06) `templates/run-card.md` has the form.

<a id="exercises-8"></a>
## Try it

1. Change one character in a data file, and compute its hash before and after. Then rename the file and compute it again. Which change does the hash notice, and which one should you care about?
2. In `resume_drill.py`, the last checkpoint also loses the step number. Move `"step"` out of that list, so that the step is saved. Predict the validation loss before you run it.
3. Take a result you published or told somebody. Can you recompute it from files you still have? If not, what was the missing file?
4. Read a training script you downloaded, and look for uploads, downloads, code fetched and run from elsewhere, and output folders it would overwrite. Do this before you run it.

<a id="checkpoint-run-records"></a>
## Checkpoint

Somebody who has your run folder and has never met you can say which code and data made it, recompute its score, and tell whether continuing it would give the same run.
