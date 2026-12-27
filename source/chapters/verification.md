<a id="companion-guide-and-verification-record"></a>
# What was run, and what was not

<a id="the-code-follows-the-same-learning-ladder"></a>
<a id="what-was-actually-executed"></a>
## What was run

This table is made from the run receipts when the book is built, so it cannot claim more than they do. Each receipt holds the command, the versions, the seeds and the limits. The CPU and GPU runs shared the machine with other work, so read them as "minutes, not hours" and not as a benchmark.

The book download includes small checks under `examples/model-selection` and `examples/studies`. Their commands recompute scores or compare recorded outputs. For the original training commands, use the [separate companion](https://github.com/MrScripty/training-your-own-models-companion) at revision `c29d0478332e045e2b05e6bbe8c133602a5233fa`. Each project names its own environment. The revision includes the earlier runs cited in the individual chapters.

The December 26 comparison used a shared Linux laptop. A clean companion clone passed the seven projects’ test suites and Tuldok definition checks. We repeated the five CPU router fits, rankings, teacher and student experiment, exported application and private MiniLM serving check. The GPU projects were trained or sampled in the working checkout. The clean replay checked their saved cases. It did not train those models again.

The managed Tuldok trial covers the two classical routers and their split. The Pumas check covers only the pinned private CPU embedding route. The image panel was judged once by an AI reviewer. The worksheet and fallback are in `docs/independent-project.md` and `docs/decision-worksheet.md` in the separate companion.

<a id="workshop-record"></a>
## Repeat an investigation

For the Experimental Workshop, use the [training companion](https://github.com/MrScripty/training-your-own-models-companion) at revision `7d62adeb0d6900d65ce4b275d553c1fb0c5df4f2`. Start in `workshops/`. The book download includes a copy of the walkthroughs in `examples/workshops`. They run offline on standard Python. Each validation curve connects distinct experiments in the order we tried them. A point represents a decision, not an epoch.

We ran all six investigations and saved the cases before writing the chapters. Each comparison was locked in Git before its test run. A clean checkout repeated every validation round, including training the starting adapters. Five investigations reproduced every validation decision. The inspection fits differed. See {ch:workshop-inspection} for both sets of results on the same parts. Only inspection had a second test pass.

Tuldok ran the individual validation replays and the six locked comparisons on CPU. The [tools appendix](#tools-tuldok) explains the optional setup. The jobs recompute results from saved outputs. They do not fit the models.

<a id="all-book-runs"></a>
## Run index

{{runs}}

<a id="what-was-not-executed"></a>
## What the runs do not show

- One machine, one operating system. Nothing was tested on Windows, macOS or an AMD card.
- The data is mostly generated. That makes a lesson clear and a score flattering. A result on generated data says nothing about your data.
- Identify what each seed changes. Several sampling seeds for one image adapter probe generation variation. To measure variation across training runs, repeat training. Record split and evaluation seeds separately.
- The first edition ran almost none of its neural projects. Where a chapter still describes a project without a receipt, treat its settings as a starting point nobody has checked.

<a id="your-local-acceptance-checklist"></a>
## Check your own copy

Before you trust a project on your machine, take it through five steps, each cheaper than the one after.

1. Check the environment: `python examples/shared/check_environment.py`.
2. Run the project's tests: `python -m unittest discover examples/<project>`.
3. Make the data and look at ten examples with your own eyes.
4. Train for a handful of steps. Save, load the result in a new process, and compare the outputs.
5. Run the published command and compare results. If the ordering reverses, check data, settings and uncertainty across repeats before judging reproducibility.

If step 5 gives a different conclusion, that is worth an [issue](https://github.com/bc-ai-ecosystem/training-your-own-models/issues), with your receipt attached.

<a id="where-to-keep-your-own-evidence"></a>
## Keep your own receipts

The companion's scripts write a receipt beside each run. Keep them, including the disappointing ones. {{Ch:run-records}} says what else to save and why, and `templates/` has pages to copy.
