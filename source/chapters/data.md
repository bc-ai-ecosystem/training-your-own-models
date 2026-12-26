<a id="build-a-dataset-that-teaches-the-job"></a>
# Build a dataset that teaches the job

You have a page that says what goes in and what comes out. Now you need examples, and the obvious plan is to collect as many as possible. That plan fails in three ways. The examples may disagree with each other. They may be many copies of a few. And the test you set aside may contain what the model has already seen, so your score is good and your model is not.

> **Principle.** A dataset is a claim about the cases you will meet. Count independent sources, not rows, and keep each source on one side of the split.
>
> **Use it when** you collect, split, copy, augment or generate anything. **It misleads when** you group by a convenient ID that is not the thing that repeats. The group must match the promise you want to make: new customers, new recordings, next month.

This chapter covers what a trainer must know. The craft of labeling, licensing and releasing a dataset fills a book of its own, [Dataset Production](https://mrscripty.github.io/dataset-production/book/), and this one will point there instead of repeating it.

<a id="start-with-twenty-examples-you-can-defend"></a>
## Start with twenty examples you can defend

Before collecting thousands, write twenty real examples by hand. For each one, note the input, the right answer, *why* it is right, and where it came from.

Take a router for support messages with three labels: billing, delivery and other. "Where is my order?" is delivery. "I was charged twice" is billing. "Please cancel the order because it is late" stops you. Is it about canceling, about delivery, or about whichever team can act? You need a rule, and a hundred more examples will not supply one. They will contain both answers, and the model will learn to be undecided.

Write the rules next to the data. For each label, say what belongs, what does not, what wins in a tie, and what to do when the message says too little. If two careful people still disagree about a case after reading the rules, fix the rules or add an "unclear" label.

Twenty examples is also the size at which you still read every one. Keep them. They become the diagnostic set in {{ch:diagnosis}}, the rows whose answers you know by heart.

<a id="a-practical-record-format"></a>
## A practical record format

JSON Lines stores one record per line. A program can read it a line at a time, and an error message can name the line that is broken.

```json
{"id": "ticket_0042", "group": "customer_17", "input": "I was charged twice", "target": "billing", "source": "owned_support_export", "split": "train"}
```

`id` names the record. `group` names the thing that repeats, here the customer, and decides which records must stay together. `input` is what the model receives and `target` is what it should produce. `source` says where the record came from. `split` says which part it was given to. This book uses the same names everywhere, sometimes with `input` replaced by more specific fields.

Everything outside `input` is for you. Never let the model see it by accident.

Check every record with a script before training: required fields, allowed labels, unique IDs, files that exist, lengths within limits. Make the script stop on a bad record. A loader that quietly skips what it cannot read may be training on half your data.

Keep one clean master file. When a trainer wants another layout, convert a copy.

<a id="split-related-things-before-making-derivatives"></a>
## Split related things before making derivatives

Training data teaches the model. **Validation** data helps you choose between versions. **Test** data gives the final estimate, once, after the choices are made. All three must be drawn from cases that are independent of each other, and rows seldom are.

Ten messages from one customer share a writing style, a product and a problem. Five crops of one photograph share the photograph. Frames of one video, clips of one recording session, questions written about one document, paraphrases of one sentence: in every case, seeing one row gives away something about the others. If they land on both sides of the split, the test asks the model to recognize instead of to predict. This is called **leakage**.

So split first, by group, and only then crop, paraphrase or augment. The group follows from the claim:

| You want to say | Keep together | Hold out |
|---|---|---|
| It works for new customers | everything from one customer | whole customers |
| It works on new recordings | everything from one session | whole sessions |
| It works at a new site | everything from one site | whole sites |
| It will work next month | everything from one period | the most recent period |

The percentages matter less than the counts. A test set with ten rare cases tells you little, whether it is 10% of the data or 50%.

<a id="watch-a-split-lie"></a>
### Watch a split lie

`leaky_split.py` invents 80 machines with eight readings each. The task is to flag machines that will fail. One sensor carries a real but modest signal. Each machine also has readings of its own that look alike, as readings from one machine do.

Two models compete. **Nearest neighbor** finds the most similar training reading and copies its answer. The **straight line** is a weighted sum of the sensors. Both are scored twice, once after a random split of the rows and once after a split of whole machines. Then comes the part you can never do at home: both are tried on a thousand new machines.

```bash
python examples/evidence/leaky_split.py --out runs/leaky-split
```

{{receipt:leaky-split}}

With random rows, nearest neighbor scores {{m:leaky-split:random_nearest}}. Take those same fits to new machines and the score drops to {{m:leaky-split:random_new_nearest}}. The line scores {{m:leaky-split:random_new_line}} there. Recognizing the machine helped only while familiar machines kept turning up.

For each draw, choose the higher held-out score, taking the line on a tie. Count a mistake only if the other fit wins on fresh machines. Random rows chose wrongly in {{m:leaky-split:fooled}} of {{m:leaky-split:datasets}} draws. Whole machines chose wrongly in {{m:leaky-split:fooled_group}}. Even a well designed split can be unlucky.

One warning sign needs no experiment. If a model that memorizes does best on your test, ask what it is recognizing.

<a id="three-quieter-leaks"></a>
### Three quieter leaks

**Duplicates.** The same item arrives from two sources, or twice with a different timestamp. Exact copies are found by comparing file hashes. Near copies need a comparison suited to the data and a person to look at the closest pairs. Do not clean away differences that matter, such as capital letters in part numbers.

**Preparation that looked ahead.** An average used to fill gaps, a list of useful columns, a vocabulary: each is learned from data. Learn it from training data only, then apply it unchanged to the rest. [F09](#source-f09)

**Columns from the future.** A field that is filled in after the outcome is known gives the answer away. {{Ch:task-design}} explains the question to ask of every column, and {{ch:diagnosis}} shows what such a run looks like.

<a id="new-variants-are-not-new-kinds"></a>
## New variants are not new kinds

A group split can be done correctly and still promise too much. The Rheon surrogate lab ran a study of water and air with a model that imitates a fluid simulator. It kept 24 final cases aside, all with starting conditions the model had never met. No case appeared twice. The split was clean.

Later somebody counted what the cases were made of. All of them, in training, development and final test, came from the same eight scene generators. In 15 of the 24 final cases, as in 43 of the 67 training cases, the only obstacle was a single solid box. The study had tested new *variants* of eight known scenes. It had not tested a new kind of scene, and the lab wrote exactly that at the top of its results. [H03](#source-h03)

The same happens with documents that share a template, photographs taken in one room, and questions written by one person in one afternoon. Before you say "it generalizes", list how the held-out cases were *produced*. If you want to claim new kinds, hold out a whole kind.

<a id="audit-the-labels-before-training"></a>
## Audit the labels before training

A model learns your labels, including their mistakes, and it is scored against them, so the score will not complain. Labels need their own test, on cases where you know the answer without them.

The lab's labels came from a simulator, which sounds safer than people. The test was a slab of water, half a meter thick, sliding one meter through a channel at a uniform speed. Nothing should mix. The slab should arrive with edges as sharp as it started with. It arrived smeared: 75% of the channel was now filled with something between water and air. And the total amount of water was still exactly right, 0.125 cubic meters, so the check everybody runs had passed. [H04](#source-h04)

A model trained on those runs would have learned to smear, and would have been praised for it. The lab stopped building large datasets with that method until the reference was fixed.

Copy the idea, whatever your labels are:

- Find cases where the answer is known for certain, and see whether the labels agree.
- Test the property you care about, here a sharp edge, as well as the total that is easy to check.
- Have a second person label fifty items without seeing the first labels. If the two agree on 85% of them, do not expect a model to be measured as better than that.
- Look again after preparation. Cropping, cutting and format changes break labels that were fine.

[Dataset Production](https://mrscripty.github.io/dataset-production/book/#chapter-labels-measurements) treats labels as measurements and goes much further.

<a id="teach-the-difficult-cases-on-purpose"></a>
## Teach the difficult cases on purpose

If 95 of 100 support messages are about delivery, a model that always answers "delivery" is right 95% of the time and useless for billing. Count examples per label, and per **slice**: a part of the data that matters by itself, such as one language, night photographs, or long messages.

Rare cases can be helped in three ways, and they are different tools. Showing them more often changes what the model practices. Weighting their loss changes how much each mistake counts. Moving the decision threshold changes nothing in the model, only what you do with its output. Whichever you use, test on the mix you expect in real use as well as on a balanced one.

A model also has to learn when *not* to act. Include photographs with no object, questions that need no tool, requests with a missing order number. Without them it learns that every input deserves a yes. The most useful of these are **hard negatives**, which look right and are wrong for one clear reason. Read a sample of them yourself: a "negative" that is actually correct teaches the opposite of what you want.

<a id="synthetic-data-is-a-tool-with-a-contract"></a>
## Synthetic data is a tool with a contract

Many projects in this book train on data a script invented. That is good for learning, because you know the true rule and can see whether the model found it. It is also good for rare cases and for testing a pipeline.

It proves nothing about the world. A model can learn the generator's habits instead of the task, and a test set from the same generator will not notice. If a larger model writes your examples, yours inherits its mistakes and its style. Ten paraphrases of one source are one source, so they share one `group`.

Keep the generator, its settings and its version with the data. Have a person check a sample. Then judge the result on a small set of real cases that no generator touched. If the gain appears only on generated tests, say so in those words.

<a id="rights-privacy-and-consent-are-dataset-properties"></a>
## Rights, privacy and consent are dataset properties

For every source, record what allows you to use it. "It was on the internet" is not a permission. There are four separate questions: may you train on it, may you publish the data, may you publish the weights, may you sell the result? They can have four different answers. Read the terms of the exact dataset and model version you use. This book cannot decide a legal question for you.

Remove personal details the task does not need, before training. A model can memorize an unusual string, and deleting the file afterwards does not delete it from the weights. If something may have to be erased one day, keep it in a store you can edit and let the model look it up. For voices and faces, permission to record is not permission to train, and still less to imitate.

<a id="build-a-data-card-before-the-long-run"></a>
## Build a data card before the long run

A **data card** is one page that lets somebody else, or you in six months, know what the data is: what it is for, where it came from, how it was split and by which group, how many independent groups and rows it has, what is missing from it, and who checked the labels. The companion has a form in `templates/dataset-card.md`.

Put the hash of each split file on the card. A hash is a short code computed from the contents, and it changes when a single character does. "The same dataset" then becomes something you can check. {{Ch:run-records}} shows how.

Before the long run, print ten random records and the ten strangest, *after* all preparation, exactly as the model will receive them. Swapped labels, cut-off text and masks that no longer fit the picture are obvious to the eye and invisible in a loss curve.

<a id="exercises-3"></a>
## Try it

1. In `leaky_split.py`, readings from one machine differ by a noise of 0.3. Raise it to 1.0. Predict what happens to nearest neighbor's score under the random split, and to its score on new machines. Then run it.
2. You have 5,000 photographs of 200 plants, taken by 6 people, and want to recognize the species of plants in other people's gardens. Name the group. Which claim could you not support, whatever you choose?
3. For your own task, write one positive example, one easy negative, one hard negative and one case where the model should decline to answer. If you cannot find the last one, you have not found the edge of your task yet.
4. Think of one check on your labels in which you know the right answer without the labels.

<a id="checkpoint-data"></a>
## Checkpoint

You can name the thing that repeats in your data, say what your held-out score will promise and what it will not, and point to one test your labels have passed.
