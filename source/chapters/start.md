<a id="training-your-own-models-on-one-24-gb-gpu"></a>
# Training Your Own Models on One 24 GB GPU

Vibe Authored by Dr.Puma

<a id="a-project-first-handbook-for-practical-local-training-and-architecture"></a>
<a id="what-this-book-will-help-you-do"></a>
## What this book will help you do

You have one good graphics card and something you would like a computer to do. This book takes you from a model with three parameters, trained in a second, to language, vision, speech, sound, image and physics models trained on that card.

You need to be comfortable editing a text file and typing a command. You do not need to know what a neural network is. By the end you should be able to say what your model was given, what it was asked to predict, what changed during training, and why you believe it got better.

You will train small models from random weights and adapt larger ones that somebody else pretrained. The language models here have under a billion parameters, usually far under. You will also meet the cases where training is the wrong tool: when a formula, a search or a rule does the job, or when the answer is not in the input at all.

<a id="the-most-important-distinction"></a>
## Three questions, never one

> **Principle.** Whether a model fits, whether it trains in the time you have, and whether it can learn the job are three separate questions.
>
> **Use it when** someone says a model "runs on 24 GB", including you. **It misleads when** you stop after the first yes.

- **Fit.** Do the model and everything training keeps beside it fit in the card's memory?
- **Throughput.** Can the machine get through enough examples in the time, disk and electricity you have?
- **Signal.** Do those examples contain what the model needs to learn the behavior you will test?

Loading three billion compressed weights says little about training them. A finished run says little about whether the data held the answer. A falling loss says little about new cases. Most disappointing projects got a yes to one question and assumed the other two.

<a id="how-to-read-the-book"></a>
## How to read the book

Each chapter asks a question, states the principle that answers it, works a small example you can check by hand, and then runs a project. Read in order if you are new. The first part, *How learning works*, is what everything after it stands on.

After that you can choose:

| You want to | Read the first part, then |
|---|---|
| Sort, count or outline things in photos | {{ch:image-classifier}}, {{ch:spatial-outputs}} |
| Understand language models from the inside | {{ch:sequence-models}} to {{ch:memory-and-compute}} |
| Change how an existing language model behaves | {{ch:memory-and-compute}}, then {{ch:reading-a-model}} to {{ch:preferences-and-distillation}} |
| Search your own documents, or route decisions | {{ch:retrieval}}, {{ch:decisions}} |
| Work with speech, sound or pictures | {{ch:speech}} to {{ch:image-adapter}} |
| Predict how something moves or changes over time | {{ch:dynamics-and-rollouts}}, {{ch:fluid-solver}} |
| Teach a group for a day | {{ch:first-model}}, {{ch:parameters-and-networks}}, {{ch:task-design}}, {{ch:data}}, {{ch:evaluation}}, with the browser labs |

In the *Experimental Workshop*, start at {{ch:workshop-vision}}. Pause before each result. Would you change the data, the update or the decision rule? Keep your own answer next to the one we tried. The last project leaves the choice to you.

If you already run models at home, your instincts about memory come from using them, not training them. Read {{ch:memory-and-compute}} early.

Before each exercise, write down what you expect. Being wrong on paper is the fastest way to learn in this book.

<a id="evidence-and-execution-labels"></a>
## What the evidence means

A **Run receipt** records an experiment from this edition. Look for the command, hardware and results. Timing, peak memory, failure notes and learning curves appear where available. Follow the links to [Works cited](#works-cited) for outside claims.

{{Ch:verification}} lists all the runs, and the chapters that have none. The runs are small on purpose. They show that a method works and what to look for. They do not promise you the same speed or the same scores.

Names of current models and versions go out of date fastest, so they carry a date.

<a id="your-first-success-criterion"></a>
## Your first success

It will not be an impressive model. It will be a run you can explain: what went in, what was predicted, which numbers moved, what the loss meant, what you compared it with, and where the files are. Turn to {{ch:first-model}} and have it in ten minutes.

This is the second edition. The first edition, from October 2026, had many projects that had never been run. It stays available on the downloads page. This one reorders the book around its principles and runs what it teaches. Two sibling books go further where this one stops: [Dataset Production](https://mrscripty.github.io/dataset-production/book/) on making the data, and [Practical Data Analysis](https://mrscripty.github.io/practical-data-analysis/) on reading the numbers.

<a id="book-contents"></a>
## Book contents

{{contents}}
