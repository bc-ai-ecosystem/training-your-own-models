<a id="companion-guide-and-verification-record"></a>
# What was run, and what was not

<a id="the-code-follows-the-same-learning-ladder"></a>
<a id="what-was-actually-executed"></a>
## What was run

This table is made from the run receipts when the book is built, so it cannot claim more than they do. Each receipt holds the command, the versions, the seeds and the limits. The times are from a laptop card that was doing other work too, so read them as "minutes, not hours" and not as a benchmark.

{{runs}}

<a id="what-was-not-executed"></a>
## What the runs do not show

- One machine, one operating system. Nothing was tested on Windows, macOS or an AMD card.
- The data is mostly generated. That makes a lesson clear and a score flattering. A result on generated data says nothing about your data.
- A receipt with one seed shows that something can happen. Only the receipts that list several seeds say how often.
- The first edition ran almost none of its neural projects. Where a chapter still describes a project without a receipt, treat its settings as a starting point nobody has checked.
- Seven pages still carry the first edition's text, apart from links and numbering: {{ch:scaling}}, {{ch:shipping}}, {{ch:architectures}}, {{ch:architecture-costs}}, {{ch:independent-project}}, {{ch:model-table}} and {{ch:public-projects}}. Their figures and model names were last checked in October 2026 or earlier.

<a id="your-local-acceptance-checklist"></a>
## Check your own copy

Before you trust a project on your machine, take it through five steps, each cheaper than the one after.

1. Check the environment: `python examples/shared/check_environment.py`.
2. Run the project's tests: `python -m unittest discover examples/<project>`.
3. Make the data and look at ten examples with your own eyes.
4. Train for a handful of steps. Save, load the result in a new process, and compare the outputs.
5. Run the published command and compare your result with the receipt. The numbers will differ a little. The conclusion should not.

If step 5 gives a different conclusion, that is worth an [issue](https://github.com/bc-ai-ecosystem/training-your-own-models/issues), with your receipt attached.

<a id="where-to-keep-your-own-evidence"></a>
## Keep your own receipts

The companion's scripts write a receipt beside each run. Keep them, including the disappointing ones. {{Ch:run-records}} says what else to save and why, and `templates/` has pages to copy.
