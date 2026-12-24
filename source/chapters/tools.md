<a id="tools"></a>
# Pumas Library, Tuldok and Rheon as optional tools

Everything in this book runs with plain Python and PyTorch. You can finish it without installing anything on this page. These three projects come from this book's author, so read the praise with that in mind and check the limits.

Read this as of 24 December 2026. All three change quickly. The linked pages are the authority.

| Tool | One sentence | You might want it when |
|---|---|---|
| Pumas Library | Keeps your local models in one place and runs them | the same model is on your disk three times |
| Tuldok | Plans, runs and compares experiments | your run ledger has thirty rows and you have stopped trusting it |
| Rheon and its surrogate lab | A fluid simulator, and models trained to imitate it | you liked {{ch:fluid-solver}} |

<a id="tools-pumas-library"></a>
## Pumas Library

[Pumas Library](https://github.com/MrScripty/Pumas-Library) is a desktop app and a local server for models. It searches Hugging Face, resumes interrupted downloads, imports files you already have, and keeps each model's details beside its files. Other programs can then use the same copy. To run a model it installs one of several engines, such as llama.cpp, stable-diffusion.cpp or PyTorch, and offers the model to other programs through a local address. [Version 0.9.0](https://github.com/MrScripty/Pumas-Library/releases/tag/v0.9.0) was released on 24 December 2026, under the MIT licence. [H08](#source-h08)

**It does not train.** It is useful before training and after it.

| Where in the book | What it can do for you |
|---|---|
| {{Ch:workspace}} | Fetch a large model over a slow line and pick up again after an interruption |
| {{Ch:reading-a-model}} | Show a model's kind, format and size before you download it |
| {{Ch:speech}} | Run an untouched speech model, as the baseline to beat |
| {{Ch:image-adapter}} | Run an untouched image model on your prompts, for the same reason |
| {{Ch:shipping}} | Import a finished model file and serve it to your own program |

Know these limits before you plan around it:

- The PyTorch it installs is there to serve models. Keep the training environment from {{ch:workspace}} separate.
- Linux on an ordinary PC is the main platform. Windows and Apple-silicon versions exist, and several engines have never been run on a real graphics card there. The release notes list which.
- The installers are not signed, so Windows and macOS will warn you. Compare the file with the published checksums.
- The new vLLM and SGLang engines have been tested only against a stand-in and have not yet served a real model.
- For text from a PyTorch model, the reported token counts are placeholders. Measure with your own code.
- Support for running local models through Ollama ends in version 0.10.0. The same files run through llama.cpp.
- An optional feature shares your models with other people over a network. It is off until you turn it on.

We have not yet taken a model trained in one of this book's projects and served it through Pumas 0.9.0. If you do, run your evaluation again on the served model, as {{ch:shipping}} says for any export.

<a id="tools-tuldok"></a>
## Tuldok

[Tuldok](https://github.com/MrScripty/Tuldok) is a local workspace for experiments. You describe datasets, training recipes and benchmarks as small files in your Git repository, next to your own scripts. Tuldok works out which steps depend on which, runs those that are out of date, and shows the results side by side. [H07](#source-h07)

Its habits are the ones from {{ch:run-records}}:

- It runs steps from a **committed** copy of your code. A run from edited files is possible, and is marked as scratch.
- It records the content hash of what goes in and comes out, so that a changed file marks every result built on it as out of date.
- It shows the plan and its limits, and waits for your yes, before it spends anything.
- If your script writes one row per case, it can compare two models case by case, and check a saved comparison again later.
- It can check a plan for the next test in which the decision rule is already written down.

**What it costs you.** It needs Linux, or WSL2 on Windows, and a PostgreSQL database on your machine, which a script sets up. For five runs a ledger in a text file is the better tool. The [small example project](https://github.com/MrScripty/Tuldok/tree/main/examples/tiny-project) is the place to start: it trains a small network and compares it with "always predict zero".

**Its limits:**

- There is **no licence** in the repository yet and no released version. You can read it. Without a licence you have no general permission to copy, change or redistribute it, so ask first.
- **Split by group before you hand it your data.** In a project folder, the step called `freeze` divides single records among training, validation and test by a seeded shuffle. It has no setting for groups. If ten recordings come from one speaker, they will end up on different sides, which is the leak from {{ch:data}}. Make the split in your own script and give Tuldok the finished files.
- Its built-in training covers simple classifiers on a CPU. Everything else is your own script, which is the point.
- It runs the commands you give it. Look at a project from somebody else before you say yes.

<a id="tools-rheon"></a>
## Rheon and the surrogate lab

[Rheon](https://github.com/MrScripty/Rheon) is a 3D fluid simulator written in Rust, still in development. The [Rheon Surrogate Lab](https://github.com/MrScripty/rheon-surrogate-lab) trains models to imitate parts of it and measures them against ordinary numerical methods. A **surrogate** is a model that stands in for a slower calculation. Both are under the Apache 2.0 licence. [H05](#source-h05) [H09](#source-h09)

You need neither to follow this book. The fluid project in {{ch:fluid-solver}} brings its own pressure solver. The lab is here for another reason. It is a long and honest record of trying: more than two hundred trained models, each with a card, and many conclusions of the form "this did not work, and here is how we know". Some of this book's best lessons came from there.

| Lesson | Where |
|---|---|
| A model cannot recover an input it was not given | {{ch:task-design}} |
| New variants are not new kinds; test the labels first | {{ch:data}} |
| A plain method beat all 35 learned ones; switching the learning off changed little | {{ch:evaluation}} |
| A small error grows when a model feeds on its own output | {{ch:dynamics-and-rollouts}} |

To look around, start with the [model overview](https://github.com/MrScripty/rheon-surrogate-lab/blob/main/projects/surrogate-lab/notes/portfolio-overview.md), then open any card in [`notes/fits`](https://github.com/MrScripty/rheon-surrogate-lab/tree/main/projects/surrogate-lab/notes/fits) and read the paragraphs called "Observed outcome" and "Lesson".

**Its limits.** The large files, the trained weights and simulation data, are not in the repository, so a fresh copy shows the earlier results but cannot rebuild them. The comparisons cover small scenes, most of them sealed boxes. Treat the numbers as lessons about method and not as evidence that learned simulators do or do not work in general.

<a id="tools-how-they-fit"></a>
## How the three fit together

Rheon makes data. The lab trains on it. Tuldok compares the results. Pumas keeps and serves models. They work separately, and nothing breaks if you use one, or none.

If you add only one habit from this page, take the cheapest: save every prediction, one row per case, and commit your code before you run it. That needs no tool at all.
