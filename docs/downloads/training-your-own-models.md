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
| Sort, count or outline things in photos | [chapter 10](#project-classify-your-own-small-image-collection), [chapter 11](#project-locate-one-object-with-a-box) |
| Understand language models from the inside | [chapter 12](#how-a-language-model-becomes-a-prediction-machine) to [chapter 15](#the-real-memory-and-compute-budget) |
| Change how an existing language model behaves | [chapter 15](#the-real-memory-and-compute-budget), then [chapter 16](#choose-a-model-by-its-actual-structure-and-files) to [chapter 22](#add-preferences-and-distillation-only-after-supervised-learning-works) |
| Search your own documents, or route decisions | [chapter 19](#project-make-related-text-easy-to-retrieve), [chapter 21](#from-a-language-model-to-a-decision-model) |
| Work with speech, sound or pictures | [chapter 23](#speech-recognition-train-a-small-model-to-hear-your-domain) to [chapter 26](#project-teach-an-image-generator-a-small-visual-style) |
| Predict how something moves or changes over time | [chapter 27](#dynamics-and-rollouts), [chapter 28](#project-train-a-3d-fluid-pressure-solver) |
| Teach a group for a day | [chapter 1](#train-your-first-model-before-learning-the-whole-field), [chapter 2](#numbers-tensors-parameters-and-learning), [chapter 3](#task-design), [chapter 4](#build-a-dataset-that-teaches-the-job), [chapter 5](#decide-whether-the-model-actually-improved), with the browser labs |

In the *Experimental Workshop*, start at [chapter 37](#did-the-weights-do-it). Pause before each result. Would you change the data, the update or the decision rule? Keep your own answer next to the one we tried. The last project leaves the choice to you.

If you already run models at home, your instincts about memory come from using them, not training them. Read [chapter 15](#the-real-memory-and-compute-budget) early.

Before each exercise, write down what you expect. Being wrong on paper is the fastest way to learn in this book.

<a id="evidence-and-execution-labels"></a>
## What the evidence means

A **Run receipt** records an experiment from this edition. Look for the command, hardware and results. Timing, peak memory, failure notes and learning curves appear where available. Follow the links to [Works cited](#works-cited) for outside claims.

[Appendix D](#companion-guide-and-verification-record) lists all the runs, and the chapters that have none. The runs are small on purpose. They show that a method works and what to look for. They do not promise you the same speed or the same scores.

Names of current models and versions go out of date fastest, so they carry a date.

<a id="your-first-success-criterion"></a>
## Your first success

It will not be an impressive model. It will be a run you can explain: what went in, what was predicted, which numbers moved, what the loss meant, what you compared it with, and where the files are. Turn to [chapter 1](#train-your-first-model-before-learning-the-whole-field) and have it in ten minutes.

This is the second edition. The first edition, from October 2026, had many projects that had never been run. It stays available on the downloads page. This one reorders the book around its principles and runs what it teaches. Two sibling books go further where this one stops: [Dataset Production](https://mrscripty.github.io/dataset-production/book/) on making the data, and [Practical Data Analysis](https://mrscripty.github.io/practical-data-analysis/) on reading the numbers.

<a id="book-contents"></a>
## Book contents

**Start**

- [Training Your Own Models on One 24 GB GPU](#training-your-own-models-on-one-24-gb-gpu)
- [Set up a workspace you can trust](#your-computer-and-the-training-workspace)

**How learning works**

- [1  Train your first model before learning the whole field](#train-your-first-model-before-learning-the-whole-field)
- [2  Parameters, tensors, networks and learning](#numbers-tensors-parameters-and-learning)
- [3  Turn a wish into a prediction task](#task-design)
- [4  Build a dataset that teaches the job](#build-a-dataset-that-teaches-the-job)
- [5  Decide whether the model actually improved](#decide-whether-the-model-actually-improved)
- [6  Project: turn four sensor readings into a useful prediction](#project-turn-four-sensor-readings-into-a-useful-prediction)
- [7  Read and control the training loop](#read-and-control-the-training-loop)
- [8  Find the first wrong boundary](#diagnose-failures-before-making-the-model-larger)
- [9  Leave evidence you can check later](#make-a-run-reproducible-and-recoverable)

**Vision**

- [10  Project: classify your own small image collection](#project-classify-your-own-small-image-collection)
- [11  Predict boxes, masks and outlines](#project-locate-one-object-with-a-box)

**Language from scratch**

- [12  How a sequence model becomes a prediction machine](#how-a-language-model-becomes-a-prediction-machine)
- [13  Project: train a miniature language model from random weights](#train-a-miniature-language-model-from-random-weights)
- [14  Control what a sequence model learns from](#sequence-training)
- [15  The real memory and compute budget](#the-real-memory-and-compute-budget)

**Adapting pretrained models**

- [16  Choose a model by its actual structure and files](#choose-a-model-by-its-actual-structure-and-files)
- [17  Teach a small language model one useful behavior](#teach-a-small-language-model-one-useful-behavior)
- [18  Teach domain conventions without turning weights into a database](#teach-domain-conventions-without-turning-weights-into-a-database)
- [19  Project: make related text easy to retrieve](#project-make-related-text-easy-to-retrieve)
- [20  Teach a tool decision and a complete tool interaction](#teach-a-tool-decision-and-a-complete-tool-interaction)
- [21  Project: turn a language model into a decision model](#from-a-language-model-to-a-decision-model)
- [22  Learn from preferences and from other models](#add-preferences-and-distillation-only-after-supervised-learning-works)

**Sound and images**

- [23  Project: teach a small model to hear your domain](#speech-recognition-train-a-small-model-to-hear-your-domain)
- [24  Learn to turn noise into data](#diffusion-principles)
- [25  Project: build a tiny sound generator from random weights](#project-build-a-tiny-sound-generator-from-random-weights)
- [26  Project: teach an image generator a small visual style](#project-teach-an-image-generator-a-small-visual-style)

**Learning dynamics**

- [27  When a model must live with its own predictions](#dynamics-and-rollouts)
- [28  Project: train a 3D fluid pressure solver](#project-train-a-3d-fluid-pressure-solver)

**Scale, ship and continue**

- [29  Scale one question at a time](#scale-a-working-experiment-toward-one-billion-parameters)
- [30  Turn a checkpoint into a usable application](#turn-a-checkpoint-into-a-usable-application)
- [31  Understand larger models using the parts you already know](#understand-larger-models-using-the-parts-you-already-know)
- [32  Connect architecture to data, memory and deployment](#connect-architecture-to-data-memory-and-deployment)
- [33  Which model earned the job?](#which-router-earned-the-job)
- [34  Will your adapter recipe travel?](#the-same-job-in-three-languages)
- [35  Did the report follow the picture?](#which-washer-did-you-see)
- [36  What does the cheaper model cost?](#what-is-the-cheaper-model)

**Experimental Workshop**

- [37  What changed when the weights stayed still?](#did-the-weights-do-it)
- [38  Can one adapter keep two jobs?](#keep-the-first-form)
- [39  When should the desk stay blank?](#earn-the-suggestion)
- [40  What did the missing dash cost?](#read-the-ticket)
- [41  Did the teacher help, or did the labels?](#who-got-more-labels)
- [42  Which washers need a second look?](#a-second-look-at-a-pass)
- [43  Design your first independent model](#design-your-first-independent-model)

**Appendices**

- [Appendix A  Models and versions, checked on a date](#read-mimo-glm-and-other-architecture-families)
- [Appendix B  Learn from public training projects](#learn-from-public-training-projects-without-copying-their-assumptions)
- [Appendix C  Exercise checkpoints and worked answers](#exercise-checkpoints-and-worked-answers)
- [Appendix D  What was run, and what was not](#companion-guide-and-verification-record)
- [Appendix E  Pumas Library, Tuldok and Rheon as optional tools](#tools)

**Reference**

- [Glossary with links to explanations](#glossary)
- [Works cited](#works-cited)

<a id="your-computer-and-the-training-workspace"></a>
# Set up a workspace you can trust

[Chapter 1](#train-your-first-model-before-learning-the-whole-field) needs nothing but Python, so you can go there now and come back. Everything after it needs one environment, one folder layout, and a GPU that you have checked rather than assumed.

<a id="what-the-parts-of-the-computer-do"></a>
## GPU memory is not system memory

The GPU does the arithmetic, and it can only work on numbers that are in its own memory, called **VRAM**. A computer with 64 GB of RAM and a 24 GB card does not have 88 GB for a model. A library can move data back and forth between the two, which is called **offloading**, but the connection is slow and the run slows with it.

You will not get all 24 GB either. The screen, the browser and the driver take a share. Plan for the peak of a run, not the average, and leave a margin. [Chapter 15](#the-real-memory-and-compute-budget) does the sums.

Disk fills faster than people expect. One project can hold a downloaded model, a processed copy of the data, several checkpoints and an exported file at once. Check your free space before a long run, because a full disk can ruin the checkpoint it was meant to hold.

<a id="a-terminal-is-a-way-to-give-explicit-instructions"></a>
## Run commands from the companion folder

Download the companion from this book's site, unpack it, and open a terminal in its top folder. Commands in the book are written to run from there. Where a chapter works inside one project folder instead, its first command is a `cd`, and the commands after it stay in that folder:

```bash
python3 examples/first-model/train.py --help
```

A path such as `runs/first` is relative to the folder you are in. If a script cannot find a file, that is the first thing to check: `pwd` prints where you are, `ls` what is there. Put quotes round a path that contains spaces.

The commands were tested in Bash on Linux. On Windows, WSL2 can run them. For CUDA you also need a supported GPU and a compatible Windows driver. [U01](#source-u01)

Ctrl+C asks a running script to stop. What it leaves behind depends on the script, so try stopping a short run before you trust a long one.

<a id="python-files-and-environments"></a>
## One environment for the whole book

A **virtual environment** gives this project its own packages. The first lesson alone works on older Python versions. For the full set of pins, NumPy, SciPy and scikit-learn require at least Python 3.12. Use the tested Python 3.14 interpreter here.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The install is several gigabytes, mostly PyTorch and NVIDIA's libraries. `requirements.txt` lists the exact versions used for the runs in this book. If your driver or system needs a different build of PyTorch, get the install command from the PyTorch site first and then install the rest. [F15](#source-f15)

Run `source .venv/bin/activate` again in every new terminal. When a script says a module is missing though you know you installed it, you are almost always running a different Python from the one you installed into:

```bash
python -c "import sys; print(sys.executable)"
```

The path it prints should be inside `.venv`.

<a id="check-the-environment-before-the-model"></a>
## Check the GPU before the model

`nvidia-smi` shows the card, its driver, its memory, and which programs are using it. That tells you the card exists. It does not tell you that Python can reach it. Ask PyTorch, in the environment that will do the training:

```python
import torch

print("PyTorch", torch.__version__)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    card = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(card.name)
    print(f"{free / 2**30:.1f} GiB free of {total / 2**30:.1f}")
    print("BF16 in hardware:", torch.cuda.is_bf16_supported(including_emulation=False))
```

**BF16** is a 16-bit number format that most of the GPU projects use ([Read and control the training loop](#read-and-control-the-training-loop) explains it). The argument in the last line matters. Called without it, `is_bf16_supported()` also says yes for older cards that can only imitate BF16, which works and is slow. NVIDIA cards from the RTX 30 series on have it in hardware.

On the laptop used for this book, a card sold as 24 GB reports 23.4 GiB, with 20.8 GiB free before any training began. Other programs had the rest.

If `GPU available` is `False`, you probably have the CPU-only build of PyTorch, or an NVIDIA driver older than the build expects. Fix it now. A script that quietly falls back to the CPU looks as if it works and takes many times as long. The scripts in this book print the device they use.

<a id="a-workspace-that-you-can-reason-about"></a>
## Keep raw data apart from everything made from it

For your own projects, use a layout in which anything can be deleted and rebuilt except the first folder:

```text
my-project/
  data/raw/         what you collected; never edited by hand or by a script
  data/processed/   cleaned, resized or tokenized copies; rebuilt from raw
  data/splits/      which examples are for training, validation and test
  src/              the scripts
  runs/             one new folder per run: settings, log, results, checkpoint
```

Two habits make this work. A script that changes data reads from one folder and writes to another. And every run gets a new output folder. The companion scripts refuse to write into an old one, because the alternative is a folder holding half of Tuesday's run and half of Wednesday's.

Keep the code, the settings and the split lists in version control. Keep datasets, model files, passwords and access tokens out of it. [Chapter 9](#make-a-run-reproducible-and-recoverable) covers what else a run should leave behind.

<a id="exercises"></a>
## Checkpoint

Before [chapter 10](#project-classify-your-own-small-image-collection), the first that wants a GPU, write down your card, its free memory, your driver version, your Python and PyTorch versions, and your free disk space. If one is a guess, you are not ready yet.

<a id="train-your-first-model-before-learning-the-whole-field"></a>
# 1  Train your first model before learning the whole field

You want to see a computer learn something, and to understand every part of what happened. Starting from a large model hides the learning behind downloads, libraries and billions of numbers. So start with three numbers.

This chapter trains a model with three learned values on your CPU, in under a second, with nothing installed but Python. Then it gives the same model a job it cannot do, and lets you watch it fail.

> **Principle.** Learning is a loop: predict, measure how wrong the prediction is, move each adjustable value a little in the direction that makes it less wrong, repeat.
>
> **Use it when** you have examples of inputs with the right outputs, and the rule connecting them is hard to write down. **It misleads when** the loop runs perfectly but the model has no way to express the rule. More repetition does not fix that.

<a id="what-small-supervised-models-do"></a>
## What small supervised models do

A **supervised model** learns a mapping from examples of inputs and desired outputs. A small one can score rows in a table, sort photographs for review, or say where an object is. The application around it still checks the input, decides what a score means, and handles the cases the model gets wrong.

If you can write the rule yourself, write it. A learned model is for the relationships you can show but not state.

<a id="the-smallest-complete-experiment"></a>
## The smallest complete experiment

The task: two numbers go in, `x1` and `x2`, each between -1 and 1. A class comes out, 0 or 1. We made the examples ourselves with a hidden rule: class 1 on one side of a slanted line, class 0 on the other. The model sees the answers and never the rule.

The model computes a **score**:

```text
score = weight1 * x1 + weight2 * x2 + bias
```

A **sigmoid** squeezes the score into a probability between 0 and 1. A score of 0 gives 0.5, a large positive score gives nearly 1, a large negative score gives nearly 0. At 0.5 or above, the model answers class 1.

The two weights and the bias are the model's **parameters**: the values training is allowed to change. They all start at zero.

Do one round by hand. Take one example, `x1 = 0.8`, `x2 = -0.4`, correct class 1.

| Step | Calculation | Result |
|---|---|---|
| Score | 0 × 0.8 + 0 × (-0.4) + 0 | 0 |
| Probability | sigmoid(0) | 0.5 |
| Error | 0.5 - 1 | -0.5 |
| Correction for weight1 | -0.5 × 0.8 | -0.4 |
| Correction for weight2 | -0.5 × (-0.4) | 0.2 |
| Correction for bias | -0.5 | -0.5 |
| Subtract half of each | 0 + 0.2, 0 - 0.1, 0 + 0.25 | 0.2, -0.1, 0.25 |
| New score | 0.2 × 0.8 + (-0.1) × (-0.4) + 0.25 | 0.45 |
| New probability | sigmoid(0.45) | 0.61 |

The model went from "no idea" to "leaning toward class 1", which is correct. That is learning. Everything later in this book is a larger version of that table.

<a id="run-it"></a>
## Run it

You need Python 3.10 or newer. Download the companion, unpack it, and open a terminal in its top folder. Every command in this book starts from there. If your computer calls the program `python3`, use that name.

```bash
python examples/first-model/train.py --output runs/first
python examples/first-model/predict.py runs/first/model.json 0.8 -0.4
```

The first command trains and prints the loss as it goes. The second loads the saved file in a new process and predicts one input. It should say class 1, with a probability very close to 1.

Open `runs/first/model.json` in a text editor. There are your two weights and a bias, plus the order of the features and the threshold. That is the whole trained model. The training examples are not in it.

> **Run receipt: Three parameters, two classes.** Validation loss fell from 0.693 to 0.134, and 0.96 of the validation examples came out right.
>
> | Measured | Value | On |
> |---|---|---|
> | Loss before training | 0.693 | validation |
> | Loss after training | 0.134 | validation |
> | Accuracy after training | 0.96 | validation |
> | Accuracy, final test | 0.985 | test |
>
> Run 2026-12-24 · x86_64 · 0.139 s. Command: `python examples/first-model/train.py --output runs/first`
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. One training sample and one starting point. The test score comes from evaluate.py, run once afterwards.

![A slanted straight line separates circles from triangles, with a few points on the wrong side](assets/first-boundary.png)

The line the model learned, drawn over the validation examples. Shape and color show the correct class. The points near the line are the hard ones.

<a id="what-went-in-and-what-came-out"></a>
## What went in and what came out

An **example** is one input with its correct **label**. The script makes three separate sets of them:

| Set | Examples | Used for |
|---|---:|---|
| Training | 200 | Changing the parameters |
| Validation | 100 | Checking progress and choosing between experiments |
| Test | 200 | One final score, after all choices are made |

The three sets come from the same rule but share no examples. A model is judged on inputs it was not corrected on. [Chapter 5](#decide-whether-the-model-actually-improved) has more to say about that.

The test set has its own command. Run it when you have stopped changing things:

```bash
python examples/first-model/evaluate.py runs/first
```

It refuses to score the same model twice. If you use the test set to choose between ideas, you have quietly turned it into a second validation set and have nothing honest left to report.

<a id="the-loss-says-how-wrong-the-probabilities-are"></a>
## The loss says how wrong the probabilities are

**Accuracy** is the fraction of correct answers. It is easy to read and jumpy: raising a correct prediction from 0.51 to 0.95 leaves accuracy exactly where it was, though the model has improved.

Training needs a measure that notices small improvements. That is the **loss**. Here it is **binary cross-entropy**: the negative natural logarithm of the probability given to the correct class. Probability 0.5 costs 0.693. Probability 0.61 costs 0.49. Probability 0.99 costs 0.01, and a confident mistake costs a great deal.

Remember 0.693, or ln 2. Giving each side half the probability costs that much. Other predictions can have the same average loss. Inspect a few probabilities and compare with always predicting the training class frequencies.

The loss compares the model with the labels. It knows nothing about the world. Reverse all the labels and the model will learn the reversed task, with an equally good loss.

<a id="the-update-is-a-small-correction"></a>
## The update is a small correction

For each example, the error is the predicted probability minus the label. Multiply it by a feature and you have the correction for that feature's weight, as in the table above. The script averages the corrections over all 200 training examples, multiplies by the **learning rate** (0.5 here), and subtracts. It does that 400 times.

This is **gradient descent**. The averaged correction is the **gradient**: for each parameter, how fast the loss would rise if you turned that parameter up. We go the other way. [Chapter 2](#numbers-tensors-parameters-and-learning) shows where the gradient comes from.

<a id="read-the-small-part-that-performs-learning"></a>
## Read the small part that performs learning

Open `examples/first-model/train.py` and find the function `train`. Without the loops over features, it does this:

```python
error = sigmoid(score(x, weights, bias)) - y      # how wrong, and in which direction
weight_gradient += error * x                      # summed over all examples
weight -= learning_rate * weight_gradient / number_of_examples
```

Dividing by the number of examples matters. Without it, doubling the dataset would double the size of every step.

After training, the script saves the model, loads it again, and checks that the copy gives exactly the same validation result. A model that only works inside the process that trained it is not finished.

<a id="every-control-in-the-first-command"></a>
## Every control in the first command

| Option | Default | Effect |
|---|---:|---|
| `--steps` | 400 | Number of updates. More steps use the same 200 examples again; they add no information |
| `--learning-rate` | 0.5 | Size of each step. Right for this problem, far too large for most others |
| `--labels` | `line` | The rule that wrote the labels: `line` or `xor` |
| `--output` | `runs/first` | A new folder. The script will not write into one that has files in it |

The random seeds are fixed, so you should get the same numbers as the receipt. The 0.5 threshold is not learned. It is a decision, and [chapter 6](#project-turn-four-sensor-readings-into-a-useful-prediction) is about making it well.

<a id="xor-where-a-straight-line-fails"></a>
## XOR, where a straight line fails

Now change the rule. Class 1 when `x1` and `x2` have different signs, class 0 when they match. Programmers call this **XOR**. On paper it is four squares, colored like a chessboard. You could teach it to a child in a minute.

Guess what the validation loss will do, then run it:

```bash
python examples/first-model/train.py --labels xor --output runs/first-xor
```

> **Run receipt: The same model on XOR labels.** No. Training loss ended at 0.6930 and validation loss at 0.6951, slightly worse than before training.
>
> | Measured | Value | On |
> |---|---|---|
> | Loss before training | 0.6931 | validation |
> | Loss after training | 0.6951 | validation |
> | Training loss after training | 0.6930 | train |
> | Training loss after 4,000 steps instead | 0.6930 | train |
>
> Run 2026-12-24 · x86_64 · 0.136 s. Command: `python examples/first-model/train.py --labels xor --output runs/first-xor`
>
> **What went wrong.** This run is the failure. All three parameters stayed near zero, and ten times as many steps left the training loss at 0.6930. The loop had converged. The model could not express the rule.
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. One training sample. The first edition's script stopped with an error here, because it insisted that the loss must improve.

The loop did its job. Nothing crashed, and the training loss even went down in the fourth decimal place. The model ended with all three parameters close to zero: having tried every tilt, it found that the best straight line is almost no line at all. The validation loss sits at 0.695, the price of knowing nothing.

Ignore the accuracy, though it looks dramatic. Every probability is within about 0.02 of 0.5, so which side of the threshold an example lands on is close to an accident of the training sample. When the loss says "I know nothing", do not read tea leaves in the accuracy.

You might try more steps. Ten times as many leave the parameters unchanged to three decimals. For this model the loss surface is a single bowl, and the run is already at the bottom of it. The bottom is just high.

That separates two failures that look alike from outside:

- **The model has not got there yet.** More steps or a better learning rate will help.
- **The model cannot get there.** No setting will help. It needs a different form, or a better description of the input.

[Chapter 2](#numbers-tensors-parameters-and-learning) fixes this one in both of those last ways.

<a id="change-one-thing-and-predict-what-should-happen"></a>
## Try it

Write your prediction down before each run. Use validation results only.

1. Train on the `line` rule with `--steps 50`, then with 400 steps and `--learning-rate 0.05`. Which of the two ends with the lower validation loss, and why are they so close?
2. Run `predict.py` with `-0.4 0.8` instead of `0.8 -0.4`. The model file has not changed. What has, and which line in `model.json` is there to prevent the mistake?
3. In `make_data`, flip each training label with a probability of 0.2, leaving validation alone. Predict the training loss, the validation loss and the validation accuracy separately. Which moves least?
4. A different kind of data: a shop wants to flag messages that are "urgent". Your two features are the number of exclamation marks and the number of words. Describe a rule for urgency that this model could learn, and one that it could not.

<a id="the-first-project-checklist"></a>
## Checkpoint

You can say what the three parameters do, what 0.693 means, and how one update changes a weight. You can look at a loss that will not fall and name the two different reasons it might be stuck.

<a id="numbers-tensors-parameters-and-learning"></a>
# 2  Parameters, tensors, networks and learning

The first model learned a straight line and then could not learn a chessboard. You want to know what to change, and "make it bigger" is not an answer: a bigger version of the same straight line is still a straight line.

This chapter takes the learning loop apart. You will compute a gradient by hand, check it without calculus, and build the smallest network that solves the problem the first model failed.

> **Principle.** A network is a chain of simple steps with adjustable numbers in them. The chain rule passes the blame for the error backwards through the chain, so every number learns which way to move.
>
> **Use it when** you want to know why a model is or is not learning. Follow the blame and see where it stops. **It misleads when** you read a gradient as advice about the world. It only says how to lower this loss on these examples.

<a id="a-model-is-a-computation-with-adjustable-values"></a>
## A model is a computation with adjustable values

You want to estimate how long an order takes to pack from the number of items. A simple model:

```text
minutes = weight * items + bias
```

The weight is the time each extra item adds. The bias is the setup work that even a tiny order needs. With weight 0.7 and bias 2, ten items are predicted to take 9 minutes.

Weight and bias are **parameters**: training changes them. The form of the computation, multiply then add, is the **architecture**: training does not change it. Choices you make about the experiment, such as the learning rate or the number of layers, are **hyperparameters**.

The distinction is practical. Change the architecture and an old set of saved parameters may no longer fit. Change how the inputs are prepared and the same parameters still load, and give different answers without an error.

<a id="features-are-the-information-you-make-available"></a>
## Features are the information you make available

The item count is a **feature**: a number that describes something about the input. If packing time depends mostly on who is packing, and that is not in the input, no amount of training will find it.

A feature also has to exist at the moment you predict. The time the parcel left the building would predict packing delay very well. It is also not known until the packing is finished. [Chapter 3](#task-design) turns this into a habit.

Text, images and sound have to become numbers too. Text becomes a list of integer IDs, one per piece of text. An image becomes a grid of pixel values. Sound becomes a long row of amplitudes.

<a id="move-from-feature-columns-to-neural-representations"></a>
<a id="scalars-vectors-matrices-and-tensors"></a>
## Tensors and shapes

One number is a **scalar**. A row of numbers is a **vector**. A table is a **matrix**. A **tensor** is the general word for all of them and for grids with more dimensions. Its **shape** says how many entries it has along each dimension.

| Data | Shape | Read as |
|---|---|---|
| 32 orders, 4 features each | `[32, 4]` | batch, features |
| 32 single answers | `[32, 1]` | batch, outputs |
| 8 color images, 224 by 224 pixels | `[8, 3, 224, 224]` | batch, channels, height, width |
| 4 texts of 256 token IDs | `[4, 256]` | batch, position |
| The same texts, 128 numbers per token | `[4, 256, 128]` | batch, position, features |

The first dimension is nearly always the **batch**: the examples handled together.

A tensor also has a **dtype**, the kind of number it holds, and a **device**, the memory it lives in. IDs and class numbers are integers. Weights and features are floating-point numbers. Moving a model to the GPU does not move the data you feed it.

Shape errors that crash are the kind ones. The dangerous case is a tensor with the right shape and the wrong meaning, such as an image whose height and width were swapped. When you meet a new model, print the shapes at each stage and say aloud what each dimension means.

<a id="a-loss-turns-a-desired-output-into-a-training-signal"></a>
## A loss turns a desired output into a training signal

For a number, the simplest loss is **squared error**: subtract the right answer from the prediction and square it. Predict 9 when the answer is 11 and the loss is 4. Averaged over the examples it is called **mean squared error**. Squaring makes one large mistake cost more than several small ones.

For a choice between classes, the model produces one raw score per class. These scores are called **logits**. **Softmax** turns them into positive numbers that add up to 1. **Cross-entropy** is then the negative natural logarithm of the number given to the correct class. Give it 0.8 and the loss is 0.223. Give it 0.1 and the loss is 2.303. The binary cross-entropy in [chapter 1](#train-your-first-model-before-learning-the-whole-field) is the two-class version.

The loss is where you tell the model what you want. It will take you literally.

<a id="the-gradient-tells-you-how-a-small-change-affects-loss"></a>
## The gradient tells you how a small change affects the loss

Turn one parameter up by a tiny amount and the loss changes by a tiny amount. The ratio of the two is the **slope** of the loss for that parameter. The slopes for all the parameters together are the **gradient**.

If the slope is 24, turning the parameter up makes things worse, quickly. So turn it down. **Gradient descent** does this for every parameter at once:

```text
new value = old value - learning rate * slope
```

The slope is only true where you are standing. Take too long a step and you land somewhere it never described. You will see that happen in a moment.

<a id="some-models-can-be-solved-instead-of-trained"></a>
### Some models can be solved instead of trained

Gradient descent is one way to find good parameters. It is not what learning means.

Three orders with 1, 2 and 3 items took 3, 3 and 6 minutes to pack. For a straight line and squared error there is a formula, called **least squares**. The averages are 2 items and 4 minutes. The slope is

```text
((-1)(-1) + (0)(-1) + (1)(2)) / ((-1)² + 0² + 1²) = 3 / 2 = 1.5
```

and the intercept is 4 - 1.5 × 2 = 1. That is the best possible line. No learning rate, no steps, no wondering whether it has finished. Now compare:

```bash
python examples/foundations/closed_form.py
```

Gradient descent creeps toward the same two numbers: 1.60 and 0.78 after ten steps, 1.51 and 0.98 after a hundred, 1.5 and 1 after a thousand.

When a formula exists and the data fit in memory, use it. Descent earns its place when there is no formula, which is the case as soon as a nonlinear step sits between two layers of adjustable numbers.

<a id="a-neural-layer-is-a-learned-transformation"></a>
## A layer, and why it needs a bend

A **linear layer** takes a vector in and gives a vector out. Each output is its own weighted sum of all the inputs plus its own bias. With 10 inputs and 20 outputs, that is 10 × 20 weights and 20 biases: 220 parameters. In shapes, `[32, 10]` goes in and `[32, 20]` comes out.

Now stack two layers. First `h = 2x + 1`, then `y = 3h - 4`. Substitute and you get `y = 6x - 1`. Two layers have become one. This happens with any number of linear layers of any size: the stack is always equal to a single linear layer. It can only draw a straight boundary, whatever it cost you.

The cure is to put a bend between them. The most common one is **ReLU**: keep positive numbers, replace negative numbers with 0. Such a step is called a **nonlinearity** or **activation function**. It has no parameters.

With a bend, four numbers in the middle are enough for the chessboard, and you can choose the weights yourself:

```text
h1 = relu(x1 - x2)     h2 = relu(x2 - x1)
h3 = relu(x1 + x2)     h4 = relu(-x1 - x2)
score = h1 + h2 - h3 - h4
```

| x1 | x2 | h1 | h2 | h3 | h4 | Score | Answer |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.8 | -0.4 | 1.2 | 0 | 0.4 | 0 | 0.8 | 1, signs differ |
| 0.8 | 0.4 | 0.4 | 0 | 1.2 | 0 | -0.8 | 0, signs match |
| -0.5 | -0.1 | 0 | 0.4 | 0 | 0.6 | -0.2 | 0, signs match |

Try any other pair. The score is positive exactly when the signs differ. The numbers in the middle are called **hidden units**, because they are neither the input nor the answer.

So a small network *can* express the rule. Whether training *finds* those weights is another question, and it needs a gradient that reaches back through the bend.

<a id="one-backward-pass-by-hand"></a>
## One backward pass, by hand

Take the smallest network with a bend, one number wide:

```text
a = w1 * x      h = relu(a)      y = w2 * h      loss = (y - target)²
```

Set `w1 = 0.5`, `w2 = 3`, `x = 2`, and `target = 1`.

**Forward.** `a = 1`, `h = 1`, `y = 3`, `loss = 4`. The prediction is too high.

**Backward.** Start at the loss and walk back. At each step ask one question: if this number went up a little, how much would the next one move?

| Question | Local slope | Slope of the loss so far |
|---|---|---:|
| Loss, if `y` moves | 2 × (3 - 1) = 4 | 4 |
| `y`, if `w2` moves | `h` = 1 | 4 × 1 = **4** for `w2` |
| `y`, if `h` moves | `w2` = 3 | 4 × 3 = 12 |
| `h`, if `a` moves | 1, because `a` is positive | 12 × 1 = 12 |
| `a`, if `w1` moves | `x` = 2 | 12 × 2 = **24** for `w1` |

Multiplying the local slopes along the path is the **chain rule**. Doing it from the loss backwards, and reusing the running product, is **backpropagation**. When several paths reach a parameter, add their contributions. A network with a billion parameters does this same walk with bigger tables.

**Check it without calculus.** Move `w1` a hair each way and look at the loss. At 0.501 it is 4.024036. At 0.499 it is 3.976036. The difference divided by 0.002 is 24. This is a **finite-difference check**. It is far too slow to train with, and it is the best way to find out whether a gradient you wrote yourself is right.

**Update.** With a learning rate of 0.01, `w1` becomes 0.5 - 0.24 = 0.26 and `w2` becomes 3 - 0.04 = 2.96. The new prediction is 1.54 and the loss falls from 4 to 0.29.

Let the computer agree with you:

```bash
python examples/foundations/backward_by_hand.py
```

If PyTorch is installed the script also asks **autograd**, the part of PyTorch that records each operation on the way forward and does this walk for you. [F01](#source-f01)

Now run it with ten times the learning rate:

```bash
python examples/foundations/backward_by_hand.py --learning-rate 0.1
```

`w1` jumps from 0.5 to -1.9. Now `a` is negative, `h` is 0, the prediction is 0, and the loss is 1. That is lower than 4, so it looks like progress. But work out the next backward pass: the slope through ReLU is 0 when `a` is negative, so everything multiplied after it is 0, and `w2` has slope 0 because `h` is 0. For this example the network will never move again. This is called a **dead unit**, and one long step was enough to make it.

<a id="what-one-training-step-actually-means"></a>
## What one training step means

Every training loop in this book is these five lines with more around them:

```python
prediction = model(x)          # forward: keeps the middle values for later
loss = loss_fn(prediction, y)  # one number
optimizer.zero_grad()          # forget the previous slopes
loss.backward()                # the walk back: one slope per parameter
optimizer.step()               # move every parameter a little
```

![Inputs flow to predictions, are compared with targets, and an update flows back to the parameters](assets/learning-loop.png)

Training goes round the loop. Using the finished model, called **inference**, is the forward pass alone.

The middle values, such as `a` and `h`, are called **activations**. The walk back needs them, so they are stored until it is done. That is one reason training takes several times the memory of inference. [Chapter 15](#the-real-memory-and-compute-budget) counts it. [Chapter 7](#read-and-control-the-training-loop) is about controlling the loop.

<a id="a-small-network-solves-xor"></a>
## A small network solves XOR

Same 200 training examples as before, same loss, same plain gradient descent. The only changes are the network and PyTorch doing the backward pass.

```bash
python examples/foundations/xor_network.py --out runs/xor
```

The script trains nine models from 20 random starts each. Before you look, guess three things: whether eight hidden units without a bend beat the straight line, how many hidden units are enough, and what happens if every weight starts at the same value.

> **Run receipt: Nine models on the XOR labels.** The straight line stays at 0.360. With x1*x2 as a third input it reaches 0.990 from every start. Networks need a bend and a random start, and more units succeed more often: 8, 16 and 19 of 20 starts with 4, 8 and 16 units.
>
> | Measured | Value | On |
> |---|---|---|
> | Straight line, 3 parameters: median accuracy | 0.360 | validation |
> | Straight line given x1*x2 as a third input: median accuracy | 0.990 | validation |
> | Straight line given x1*x2 as a third input: starts reaching 95% | 20 of 20 | validation |
> | 8 hidden units, no nonlinearity: median accuracy | 0.360 | validation |
> | 8 hidden units, every weight starts at 0: median accuracy | 0.470 | validation |
> | 8 hidden units, every weight starts at 0.5: median accuracy | 0.640 | validation |
> | 2 hidden units, random start: median accuracy | 0.650 | validation |
> | 2 hidden units, random start: starts reaching 95% | 0 of 20 | validation |
> | 4 hidden units, random start: median accuracy | 0.810 | validation |
> | 4 hidden units, random start: starts reaching 95% | 8 of 20 | validation |
> | 8 hidden units, random start: median accuracy | 0.970 | validation |
> | 8 hidden units, random start: starts reaching 95% | 16 of 20 | validation |
> | 16 hidden units, random start: median accuracy | 0.970 | validation |
> | 16 hidden units, random start: starts reaching 95% | 19 of 20 | validation |
>
> Run 2026-12-24 · x86_64 · 4.0 min. Command: `python examples/foundations/xor_network.py --out runs/xor`
>
> **What went wrong.** Four hidden units can solve this exactly with weights chosen by hand. Training found such weights from only 8 of 20 starts, and from none with two units. That a network can express an answer does not mean training will find it.
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. 20 random starts, one training sample, one learning rate for every model. Another learning rate or optimizer would change how many starts succeed.

![Three square panels. The straight line cuts across the chessboard, while the line with the product and the network both mark the two correct quarters](assets/figures/xor-boundaries.svg)

The first random start of three of the nine models, drawn over the validation examples.

Start at the top of the receipt. Eight hidden units without a bend score exactly what the straight line scores, 0.360. They are the same model wearing a larger coat.

Next, the two networks whose weights all start equal. Starting at 0, no blame gets through: every hidden unit outputs 0 and every output weight is 0, so every slope except the last bias is 0. The network learns to give one answer to everybody. Starting at 0.5, there are slopes, but they are the same for all eight units. They move together for ever and behave like one unit. Random starting values are there to break this tie, and that is why every library uses them. Learning cannot tell the units apart unless you do.

The random starts bring a surprise. You saw above that four units *can* solve this exactly. Training found a solution from only 8 of 20 starts. With eight units it was 16 of 20, with sixteen 19 of 20. The extra units are not needed to express the answer. They are extra tickets in a draw: more units start in useful places, and fewer runs depend on a unit that died or points the wrong way.

Two things follow. A network larger than strictly necessary is often easier to train. And a single run that failed, or worked, tells you about one start.

<a id="a-good-representation-can-make-a-hard-problem-easy"></a>
## A good representation can make a hard problem easy

Look at the second line of the receipt again. Same straight-line model as in [chapter 1](#train-your-first-model-before-learning-the-whole-field), one extra input: `x1 * x2`. That product is negative exactly when the signs differ, so a single weight on it is enough. Four parameters do at least as well as the best networks, from every start. The loss for this model is a single bowl, so there is no lucky or unlucky start to worry about.

There are two ways to get a good representation. You can build it, when you know something about the problem, as we did with the product. Or a network can learn it: the hidden units are new features, and the last layer is a straight line drawn through them. Much of the rest of this book uses a third way, which is to borrow the representation from a model somebody else trained. [Chapter 10](#project-classify-your-own-small-image-collection) and [chapter 19](#project-make-related-text-easy-to-retrieve) both do that.

Before you add layers, ask whether you can describe the input better.

<a id="when-networks-get-deep"></a>
## When networks get deep

**Width** is the number of units in a layer. **Depth** is the number of layers in a row. More of either lets a network express more, including the noise and the mistakes in your labels.

Depth has a cost you can now work out. The slope that reaches the first layer is a product with one factor per layer. Twenty factors of 0.5 make about one millionth. Twenty factors of 2 make about a million. Two standard parts keep that under control:

- A **residual connection** adds a block's input to its output: `y = x + block(x)`. The local slope is then 1 plus the block's own, so the blame has a direct path home even when the block contributes little
- A **normalization layer** rescales the values inside the network to a steady size, so that no layer is handed numbers a thousand times larger than it was built for

Our two-layer networks need neither. You will meet both in [chapter 12](#how-a-language-model-becomes-a-prediction-machine), where a stack of transformer blocks would be hard to train without them. The paper that introduced residual connections shows plain networks getting worse as layers were added, even on their own training data. [G02](#source-g02)

<a id="learning-does-not-mean-storing-a-clean-database"></a>
## What the parameters do not hold

A trained network does not store its examples as records you can look up, correct or delete. What it learned is spread over all of its parameters. It may reproduce a sentence it saw many times and get another one wrong that it saw once. If your application needs a particular current fact, fetch the fact. [Chapter 18](#teach-domain-conventions-without-turning-weights-into-a-database) and [chapter 19](#project-make-related-text-easy-to-retrieve) are about that choice.

<a id="exercises-2"></a>
## Try it

1. Work the backward pass by hand for `x = -2`, all else unchanged. Predict both slopes before running `backward_by_hand.py --x -2`. What would this network need from the other examples in the batch in order to learn?
2. Add a bias to the first step, `a = w1 * x + b1`, with `b1 = 0`. What is the slope of the loss for `b1`? You can read it off the table without new arithmetic.
3. A batch holds 16 texts of 128 token IDs. Write its shape. Each ID is then replaced by a vector of 64 numbers. Write the new shape, and say which of the two tensors holds integers.
4. A different kind of data: a phone records its height above the ground 50 times a second. You want to detect falls. Give one input feature, computed from the raw heights, that would make the job nearly linear, and say what a network fed only single raw heights could never learn.

<a id="parameters-and-networks-checkpoint"></a>
## Checkpoint

You can work a backward pass through two steps and check it by nudging a weight. You can say why a stack of linear layers is one linear layer, and name two ways to make a chessboard easy.

<a id="task-design"></a>
# 3  Turn a wish into a prediction task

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

Those answers, written down, are the **prediction contract**. The companion has a form for it in `templates/prediction-contract.md`. It is a contract in a plain sense: the training code, the test and the program that uses the model must all agree with it, and a change to it is a change to the project. You will write one for your own idea in [chapter 43](#design-your-first-independent-model).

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

> **Run receipt: A model cannot recover an input it was not given.** Without the viscosity, any model is at least 88.1% wrong on one of two flows. With it, a two-exponent law gets the rate right in every test case and still misses the final speed in some.
>
> | Measured | Value | On |
> |---|---|---|
> | Unavoidable error on one of the two flows without the viscosity | 88.1% | both flows |
> | Worst end error of the fitted law without the viscosity | 613.3% | test |
> | Exponent found for viscosity (physics: 1) | 1.0006 | train |
> | Exponent found for waves (physics: 2) | 1.9804 | train |
> | Cases with the decay rate within 5% | 16 | test |
> | Cases with the end speed within 1% | 11 | test |
> | Rate error in the worst case | 2.58% | test |
> | End speed error in the same case | 8.49% | test |
>
> Run 2026-12-24 · x86_64 · 0.506 s. Command: `python examples/evidence/missing_input.py --out runs/missing-input`
>
> **What went wrong.** Every test case passed the 5% check on the rate. In the thickest liquid with the most waves, a rate error of 2.58% had grown to 8.49% of the remaining speed after two seconds. Test the quantity you need, at the time you need it.
>
> **Limits.** The data comes from a small simulator inside the script, and the error is measured against that simulator, not against a real liquid. One simple kind of motion with known boundaries. The fit has no random part, so there are no seeds.

The first two rows are about the model that was not told. The floor of 88.1% is the best any model could do on the hardest pair, even one that had memorized both answers. The fitted law did worse than the floor, as a real model will.

The rest is about the model that was told, and it contains a second lesson. All 16 test cases passed the check on the *rate*. Only 11 of 16 passed the check on the *speed after two seconds*. In the worst case a rate error of 2.58% became a speed error of 8.49%, because the small error was applied again at every moment. The lab saw the same: its largest miss turned a 2.03% rate error into 6.59% at the end, and 8 of its 32 cases failed the 1% target they had been set. [H01](#source-h01) A model can pass the check you thought of and fail at the thing you wanted. So test the thing you wanted. [Chapter 27](#dynamics-and-rollouts) is about this kind of growth.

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
- **The answer changes faster than you retrain.** Today's stock belongs in a database that you look up. [Chapter 18](#teach-domain-conventions-without-turning-weights-into-a-database) and [chapter 19](#project-make-related-text-easy-to-retrieve) cover the case where a model should read the answer instead of remembering it.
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

Notice that no row names an architecture. A neural network earns its place when useful features are hard to write by hand, when position or order matters, or when a pretrained model already knows something useful. For a modest table of numbers, fit a line and a set of decision trees first. [Chapter 6](#project-turn-four-sensor-readings-into-a-useful-prediction) does exactly that.

<a id="four-gates"></a>
## Four gates between here and a useful model

A project can fail in four separate places. Passing one gate says nothing about the next, so take them in order.

1. **Data.** The examples are valid, clearly labeled, allowed to be used, and split so that the test is fair. [Chapter 4](#build-a-dataset-that-teaches-the-job).
2. **Correctness.** A tiny run learns, and a saved model gives the same answers after loading. [Chapter 7](#read-and-control-the-training-loop) and [chapter 8](#diagnose-failures-before-making-the-model-larger).
3. **Feasibility.** The real run fits in memory, time and disk, measured and not guessed. [Chapter 15](#the-real-memory-and-compute-budget).
4. **Quality.** On held-out cases the model beats the baseline by enough to matter. [Chapter 5](#decide-whether-the-model-actually-improved).

They are ordered by cost. An unclear label found at gate 1 costs an afternoon. Found at gate 4, it costs everything in between. [Chapter 43](#design-your-first-independent-model) walks your own project through all four.

<a id="exercises-task-design"></a>
## Try it

1. Compare the two thinnest liquids by adding `--pair 0.00125 0.0025`. Before you run it, predict whether the floor rises or falls. Afterwards, check it by hand from the two speeds it prints.
2. Run it with `--train-cells 8`, which trains on a coarser simulator. Predict which of the two exponents will move further from physics.
3. A clinic wants to predict, at the moment of booking, whether a patient will miss the appointment. The table has these columns: age, days until the appointment, number of reminders sent, whether the patient confirmed by phone, past missed appointments. Which may the model use? What single question decides?
4. Take a wish of your own and fill in the seven answers. Then find two cases with the same input and different right answers. If you find them easily, say which missing input separates them.

<a id="checkpoint-task-design"></a>
## Checkpoint

You can describe your task without naming a model: what one example is, what is known at prediction time, what comes out, what each kind of mistake costs, and which simple rule you must beat. And you can say why more layers would not help a model whose input leaves out the answer.

<a id="build-a-dataset-that-teaches-the-job"></a>
# 4  Build a dataset that teaches the job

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

Twenty examples is also the size at which you still read every one. Keep them. They become the diagnostic set in [chapter 8](#diagnose-failures-before-making-the-model-larger), the rows whose answers you know by heart.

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

> **Run receipt: The same models under two splits.** The random split preferred nearest neighbor in 50 of 50 datasets. On new machines it was the better model in 0.
>
> | Measured | Value | On |
> |---|---|---|
> | Nearest neighbor, split by random rows | 0.905 | held out |
> | Straight line, split by random rows | 0.715 | held out |
> | Nearest neighbor, split by whole machines | 0.588 | held out |
> | Straight line, split by whole machines | 0.677 | held out |
> | Nearest neighbor trained by random rows, on fresh machines | 0.581 | 1,000 new machines |
> | Straight line trained by random rows, on fresh machines | 0.666 | 1,000 new machines |
> | Fresh wins for nearest neighbor trained by random rows | 0 | 1,000 new machines |
> | Nearest neighbor trained by whole machines, on fresh machines | 0.577 | 1,000 new machines |
> | Straight line trained by whole machines, on fresh machines | 0.661 | 1,000 new machines |
> | Fresh wins for nearest neighbor trained by whole machines | 0 | 1,000 new machines |
> | Random-row choices that lost on fresh machines | 50 | paired |
> | Whole-machine choices that lost on fresh machines | 8 | paired |
>
> Run 2026-12-26 · x86_64 · 3.41 s. Command: `python examples/evidence/leaky_split.py --out runs/leaky-split`
>
> **What went wrong.** Nearest neighbor looked excellent. The same random-row fits averaged 0.905 on held-out rows and 0.581 on fresh machines. A model that memorizes wins on a test that contains what it memorized.
>
> **Limits.** Invented data, built so that rows from one machine resemble each other. How large the gap is in real data depends on how alike the repeats are. 80 machines with 8 readings each. The scores are averages over 50 datasets.

With random rows, nearest neighbor scores 0.905. Take those same fits to new machines and the score drops to 0.581. The line scores 0.666 there. Recognizing the machine helped only while familiar machines kept turning up.

For each draw, choose the higher held-out score, taking the line on a tie. Count a mistake only if the other fit wins on fresh machines. Random rows chose wrongly in 50 of 50 draws. Whole machines chose wrongly in 8. Even a well designed split can be unlucky.

One warning sign needs no experiment. If a model that memorizes does best on your test, ask what it is recognizing.

<a id="three-quieter-leaks"></a>
### Three quieter leaks

**Duplicates.** The same item arrives from two sources, or twice with a different timestamp. Exact copies are found by comparing file hashes. Near copies need a comparison suited to the data and a person to look at the closest pairs. Do not clean away differences that matter, such as capital letters in part numbers.

**Preparation that looked ahead.** An average used to fill gaps, a list of useful columns, a vocabulary: each is learned from data. Learn it from training data only, then apply it unchanged to the rest. [F09](#source-f09)

**Columns from the future.** A field that is filled in after the outcome is known gives the answer away. [Chapter 3](#task-design) explains the question to ask of every column, and [chapter 8](#diagnose-failures-before-making-the-model-larger) shows what such a run looks like.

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

Put the hash of each split file on the card. A hash is a short code computed from the contents, and it changes when a single character does. "The same dataset" then becomes something you can check. [Chapter 9](#make-a-run-reproducible-and-recoverable) shows how.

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

<a id="decide-whether-the-model-actually-improved"></a>
# 5  Decide whether the model actually improved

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

The forecast "nothing changes" is called **persistence**. Whenever the output resembles the input, report it, and report your error as a share of the change. [Chapter 27](#dynamics-and-rollouts) builds on this.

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

Try it on the two models from [chapter 4](#build-a-dataset-that-teaches-the-job). The program needs one saved row per case, and it needs the smallest gain worth having, chosen before you look. Here that is five points, or 0.05.

```bash
python examples/evidence/bootstrap_compare.py compare runs/leaky-split/predictions.csv \
    --baseline nearest --candidate line --group machine --margin 0.05 --out runs/bootstrap
```

> **Run receipt: A comparison of two models by independent machine.** The line leads by 0.250 on 128 rows, but they come from 16 machines, and the outcome of the rule is: inconclusive.
>
> | Measured | Value | On |
> |---|---|---|
> | Test cases | 128 | test |
> | Independent groups | 16 | test |
> | Accuracy, nearest | 0.531 | test |
> | Accuracy, line | 0.781 | test |
> | Only the candidate right | 50 | test |
> | Only the baseline right | 18 | test |
> | Paired difference | 0.250 | test |
> | 95% interval by group, low end | -0.008 | test |
> | 95% interval by group, high end | 0.484 | test |
> | Interval if rows were independent, low end | 0.133 | test |
> | Interval if rows were independent, high end | 0.367 | test |
> | Decision | inconclusive | test |
>
> Run 2026-12-24 · x86_64 · 0.093 s. Command: `python examples/evidence/bootstrap_compare.py compare runs/leaky-split/predictions.csv --baseline nearest --candidate line --group machine --margin 0.05 --out runs/bootstrap`
>
> **What went wrong.** Resampling rows instead of machines gave a much narrower interval. It ran from 0.133 to 0.367 and would have led to adopting the candidate. Resample whatever is independent.
>
> **Limits.** One dataset, the one saved by leaky_split.py with seed 0. With so few machines, even the interval by machine is probably somewhat too narrow.

The straight line leads by 0.250, a huge margin, on 128 rows, which sounds like plenty. But those rows are 16 machines. Resampled by machine, the interval runs from -0.008 to 0.484. The honest verdict is *inconclusive*. Treat the rows as independent and the interval shrinks to 0.133 to 0.367, and you announce a victory.

On a thousand fresh machines the estimated gap for this same pair is 0.098. The line still wins, by less than half the first estimate. Even a thousand machines are a sample.

Can the interval itself be trusted? That can be tested too: invent many test sets where the true difference is known, and count how often the interval contains it.

```bash
python examples/evidence/bootstrap_compare.py coverage --out runs/bootstrap-coverage
```

> **Run receipt: How often a 95% interval contains the truth.** Resampling groups contained the true difference in 94.5% of trials with 50 groups. Resampling rows managed 74.6%.
>
> | Measured | Value | On |
> |---|---|---|
> | 5 groups of 8, resampling groups | 84.3% | simulated |
> | 5 groups of 8, resampling rows | 70.3% | simulated |
> | 16 groups of 8, resampling groups | 92.2% | simulated |
> | 16 groups of 8, resampling rows | 74.5% | simulated |
> | 50 groups of 8, resampling groups | 94.5% | simulated |
> | 50 groups of 8, resampling rows | 74.6% | simulated |
>
> Run 2026-12-24 · x86_64 · 29.8 s. Command: `python examples/evidence/bootstrap_compare.py coverage --out runs/bootstrap-coverage`
>
> **What went wrong.** Resampling groups also fell short when there were few of them. With five groups it contained the truth in 84.3% of trials. A handful of groups cannot tell you how uncertain you are.
>
> **Limits.** Simulated differences with one chosen amount of similarity inside each group. With other data the shortfall will differ. 2,000 trials for each row of the table. In each trial the interval used 1,000 draws.

It should be 95%. Resampling rows falls far short, and more groups do not cure it. Resampling groups comes close when there are many groups, and drops to 84.3% when there are five. With few groups the interval is too narrow even when done properly, a known weakness. [H11](#source-h11) So with a handful of groups, your real doubt is larger than the interval shows.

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

A model that says 0.9 should be right nine times out of ten when it says so. If it is, it is **calibrated**. Do not assume it. Gather all the cases it scored near 0.9 and count. [Chapter 21](#from-a-language-model-to-a-decision-model) shows how to correct it, on data set aside for that purpose.

A trustworthy confidence lets the model pass difficult cases to a person. Then two numbers belong together: the accuracy on the cases it answered, and **coverage**, the share it answered. Either alone is easy to fake. A model that answers only its easiest case can be right every time.

<a id="loss-and-task-quality-can-disagree"></a>
## Loss and task quality can disagree

The loss is what training pushes down. It stands in for what you want, and the two can part company. A language model lowers its loss by getting the punctuation right while it still picks the wrong tool. A classifier can become more confident about cases it already had right, so the loss falls and no answer changes.

Watch both. Run the task's own test at a few saved points during training, and choose the version by that test and the guardrails, on validation data. If the loss improves and the task gets worse, look at the labels and at what the loss rewards before you change the model.

<a id="open-the-test-set-once"></a>
### Open the test set once

Freeze the metric, decision rule, baseline and candidate before scoring both systems on the same untouched cases. [U02](#source-u02) Every choice you make by looking at a score teaches *you* something about those cases. After fifty choices, the validation score is flattering, because you kept what suited it. That is what the test set is for. It stays closed until you have stopped choosing, and then it is opened once.

If the test reveals a problem, by all means fix it. But that test has now been used. The next honest claim needs new cases. [Chapter 9](#make-a-run-reproducible-and-recoverable) suggests keeping a log of every opening.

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

<a id="project-turn-four-sensor-readings-into-a-useful-prediction"></a>
# 6  Project: turn four sensor readings into a useful prediction

A machine reports temperature, vibration, load and age. You want a warning before it fails. That sounds like one question and is really three: how likely is a fault, how sure are we of that number, and when is it worth sending somebody to look?

This is the first complete project: a task you could write down, data split the way [chapter 4](#build-a-dataset-that-teaches-the-job) asks, baselines, a decision, and a test. The rows are small enough to read. The models are not neural networks, because on a table like this they are the ones to beat.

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

The five rows from one machine share its wear, so they resemble each other. If some land in training and some in validation, the model can score well by recognizing the machine. All five go to the same side. [Chapter 3](#task-design) and [chapter 4](#build-a-dataset-that-teaches-the-job) explain the reasoning; here it is one function, `split_machines`.

A tiny example of the last row of the table, by hand. Three machines get calibrated fault probabilities of 0.10, 0.35 and 0.60. A visit costs 1. A missed fault costs 4. Visiting pays when probability × 4 is more than 1, so from 0.25 up. Visit the second and third. Nothing about the model decided that. The costs did.

<a id="start-with-a-baseline-you-can-beat"></a>
## Start with a baseline you can beat

The script trains three candidates:

- **Constant.** Gives every row the fault rate of the training set. This is what you can do without looking at the readings
- **Logistic regression.** One weight per input and a sigmoid. It is the model of [chapter 1](#train-your-first-model-before-learning-the-whole-field) with four inputs and a better solver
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

> **Run receipt: Fault alerts from four readings.** Boosting was chosen on 40 validation machines and scored an average precision of 0.683 on 60 test machines, where guessing scores 0.300.
>
> | Measured | Value | On |
> |---|---|---|
> | Constant: average precision | 0.240 | validation |
> | Logistic: average precision | 0.681 | validation |
> | Boosting: average precision | 0.701 | validation |
> | Alert threshold | 0.34 | validation |
> | Average precision, final test | 0.683 | test |
> | Fault rate, which guessing would score | 0.300 | test |
> | Precision at the threshold | 0.663 | test |
> | Recall at the threshold | 0.611 | test |
>
> Run 2026-12-24 · x86_64 · 2.58 s. Command: `python examples/tiny-ml/train_tabular.py --out runs/classification`
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. One seed and one split. The test machines were also scored for the first edition, so this is not their first use. The gap between boosting and logistic regression is within the noise; see the next receipt.

<a id="read-the-first-result-before-tuning"></a>
## Read the first result before tuning

**Average precision** weights precision at each score threshold by the gain in recall. Rank three cases fault, healthy, fault with distinct scores. Each fault adds half the recall, so the score is (1 + 2/3)/2 = 5/6. A constant score gives the fault rate, here 0.300. A random ordering can differ. Compare 0.683 with that reference. [U03](#source-u03)

At the chosen threshold the test set gives this table of counts:

| | Alert | No alert |
|---|---:|---:|
| **Fault** | 55 | 35 |
| **No fault** | 28 | 182 |

The chosen threshold is 0.34. **Precision** is the share of alerts that were real: 55 out of 83, or 0.663. **Recall** is the share of faults that were caught: 55 out of 90, or 0.611. Whether that is good depends on the cost of a visit and the cost of a missed fault.

The script picks the threshold with the best validation **F1**, a compromise between precision and recall. That is a classroom default. In a real project use the costs, as in the three-machine example, or the number of visits your crew can make in a day.

<a id="is-boosting-really-better"></a>
## Is boosting really better?

Boosting won on validation, 0.701 to 0.681. The script saved it. Would you bet on it?

That gap rests on 40 machines. There are two cheap ways to find out how solid it is. The first is the grouped bootstrap from [chapter 5](#decide-whether-the-model-actually-improved): draw 40 machines from the 40, with replacement, so that some appear twice and some not at all. Compute the gap again. Do that 2,000 times and look at the spread. Draw machines, not rows, because machines are what you have independent evidence about.

The second is to repeat the whole project from different seeds. And because these machines are fictional, there is a third, which real life does not offer: make 2,000 more and look.

```bash
python examples/foundations/compare_tabular.py --out runs/compare
```

> **Run receipt: Boosting against logistic regression, asked three ways.** The first run's gap of 0.021 has a 95% interval from -0.050 to 0.087. On 2,000 fresh machines boosting won only 1 of 20 repeats.
>
> | Measured | Value | On |
> |---|---|---|
> | First run: boosting minus logistic, 40 machines | 0.021 | validation |
> | First run: 95% interval, low end | -0.050 | validation |
> | First run: 95% interval, high end | 0.087 | validation |
> | First run: the same gap on 2,000 fresh machines | -0.006 | fresh |
> | Repeats boosting won on 40 machines | 12 of 20 | validation |
> | Smallest gap across repeats | -0.083 | validation |
> | Largest gap across repeats | 0.079 | validation |
> | Repeats boosting won on 2,000 machines | 1 of 20 | fresh |
> | Mean gap on 2,000 machines | -0.006 | fresh |
> | Scoring with the true probabilities | 0.683 | fresh |
>
> Run 2026-12-24 · x86_64 · 1.9 min. Command: `python examples/foundations/compare_tabular.py --out runs/compare`
>
> **What went wrong.** The first edition reported boosting's 0.703 against 0.681 as its result. On 40 validation machines the winner is close to a coin toss: boosting won 12 of 20 repeats. Put an interval on a difference before you act on it.
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. Each repeat uses 240 training machines. With 480 or more, boosting is the better model. On real data you cannot make 2,000 more machines to check.

The interval from the bootstrap runs from -0.050 to 0.087. Zero sits comfortably inside it. The 40 machines cannot tell the two models apart, and an honest report of the first run says exactly that.

The repeats show the same thing from outside. On 40 validation machines boosting won 12 of 20, with gaps from -0.083 to 0.079. On the same 2,000 fresh machines reused throughout the comparison, it won 1 of 20. The first edition of this book reported boosting's 0.703 against 0.681 as a result. It was luck. At this amount of data, logistic regression is slightly the better model.

The difference is also tiny: -0.006 on average. Either model would do. What would not do is a decision, a new system to maintain, or a paragraph in a book, built on a gap that small from 40 machines.

<a id="how-the-architecture-changes-the-data-you-need"></a>
### How much data does the better model need?

The same script trains both models on more and more machines and scores them on the 2,000 fresh ones.

| Training machines | Logistic regression | Boosting |
|---:|---:|---:|
| 60 | 0.622 | 0.576 |
| 120 | 0.638 | 0.613 |
| 240 | 0.645 | 0.638 |
| 480 | 0.647 | 0.652 |
| 960 | 0.648 | 0.663 |
| 1,920 | 0.648 | 0.668 |
| 3,840 | 0.649 | 0.671 |

Logistic regression is nearly finished learning at 240 machines. It has nine numbers to find (four readings, four "was missing" flags and a bias), and more data does not give it a way to express the jump at load 0.8. Boosting starts well behind, because it has to discover the shape of everything from examples. It catches up somewhere between 240 and 480 machines and then pulls ahead.

Plot a learning curve for your own project with a quarter, half and all of your independent units. A rising curve makes another collection round worth testing. A flat section is evidence only over the range you tried. Check the inputs and model too.

Look at the last line of the receipt. Ranking by the probabilities that generated the faults scores 0.683. That gives us a reference for how much outcomes vary even with the risks in hand. A lucky ranking can still beat it on a finite sample.

<a id="a-probability-is-a-claim-that-needs-checking"></a>
## A probability is a claim that needs checking

If the model says 0.8 for a hundred rows, about eighty of them should have faults. Checking that is **calibration**. The script fits a small correction on the calibration machines, which the model has not seen, and then compares claims with reality on the test machines: [M02](#source-m02)

| Test rows, sorted into fifths | Average claim | Faults observed |
|---|---:|---:|
| Lowest | 0.07 | 0.12 |
| Second | 0.12 | 0.13 |
| Third | 0.19 | 0.18 |
| Fourth | 0.32 | 0.33 |
| Highest | 0.67 | 0.73 |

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

> **Run receipt: Hours remaining from the same readings.** On the test machines the chosen model was 15.5 hours off on average.
>
> | Measured | Value | On |
> |---|---|---|
> | Constant: mean absolute error, hours | 43.33 | validation |
> | Ridge: mean absolute error, hours | 17.57 | validation |
> | Boosting: mean absolute error, hours | 17.76 | validation |
> | Mean absolute error, final test | 15.5 hours | test |
> | Root mean squared error | 20.2 hours | test |
> | R² | 0.870 | test |
>
> Run 2026-12-24 · x86_64 · 1.73 s. Command: `python examples/tiny-ml/train_tabular.py --task regression --out runs/regression`
>
> **What went wrong.** The same script, data and seed picked a different winner under scikit-learn 1.7.2. There boosting reached 17.49 validation hours against 17.57 for ridge. Under the version used here it reached 17.76. A gap that a library update can reverse is not a result.
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. One seed and one split. The scikit-learn 1.7.2 values come from a second run in another environment.

The constant now predicts the average, and logistic regression is replaced by **ridge regression**, a least-squares line with its weights held back a little. There is no threshold and no calibration.

**Mean absolute error** is the average miss, in hours. **Root mean squared error** charges more for large misses. **R²** compares your squared error with that of always answering the average: 1 is perfect, 0 is no better, and below 0 is worse.

Ridge won, by 17.57 hours to 17.76 on the validation machines. You know by now what to think of that gap. The same script, data and seed under an older version of scikit-learn chose boosting instead, because the trees come out slightly differently there. When a software update can change the winner, there was no winner. The rule behind the hours is close to a straight line plus a random 20 hours or so, and there is little for the trees to find.

If you predict several numbers at once, watch their units. A squared error in millimeters and one in dollars do not add up to anything sensible, and the larger one takes over. Scale each target by its training spread first, and convert back before you report.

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

<a id="read-and-control-the-training-loop"></a>
# 7  Read and control the training loop

You have a dataset, a loss and a network. You start training and get a column of numbers. Are they good? If they are not, there are thirty settings you could change, and most of them are not the problem.

This chapter gives you an order to work in: prove the loop can learn at all, find a learning rate, and only then tune anything else. It uses a toy problem that trains in under a second on a CPU, so that you can make every mistake quickly.

> **Principle.** Check the machinery before you tune it. A loop that cannot memorize 32 examples has a bug, and no setting will repair it.
>
> **Use it when** you start any new network, dataset or loss. **It misleads when** you stop there. Memorizing a batch shows that the gradient flows. It says nothing about whether the labels are right or the model works on new data.

<a id="inspect-one-update-before-tuning-a-hundred-settings"></a>
## Inspect one update

The toy problem is three spiral arms on a plane. Two numbers in, one of three classes out, and no straight line will separate them. The network has two hidden layers of 64 units. Open `examples/foundations/spirals.py` and find these five lines in `fit`:

```python
logits = model(x[rows])                  # forward: [batch, 3]
loss = F.cross_entropy(logits, y[rows])  # one number, averaged over the batch
opt.zero_grad()
loss.backward()                          # a gradient for every parameter
opt.step()                               # the update
```

Before you train any network for longer than a minute, print these once and check them against what you expect:

- The shape and dtype of the input, the output and the target
- One decoded example: the actual input, beside the actual label
- The first loss. Before training, a classifier with K classes should cost about ln K: 0.693 for two, 1.099 for three, 2.303 for ten. Far above that means it starts out confidently wrong. Far below means the answer is leaking in
- The number of parameters that will be trained, and that each of them has a gradient which is finite and not all zeros

<a id="what-is-the-average-over"></a>
### What is the average over?

The loss you see is a mean, so ask what it is a mean of. Take two batches. The first has 2 examples with a mean loss of 3.0. The second has 8 examples with a mean loss of 1.0. The mean of the two means is 2.0. The mean over the ten examples is (2 × 3.0 + 8 × 1.0) / 10 = 1.4.

Neither is wrong, but they are different numbers and they train different models. In the first, each example in the small batch counts four times as much as one in the large batch. This happens in practice with the last, short batch of a validation set, which is why the scripts here add up losses and divide by the count at the end. With text, where examples have different lengths, it matters all the time. [Chapter 14](#sequence-training) deals with that.

<a id="overfit-one-batch-first"></a>
## Overfit one batch first

Take 32 examples and train on the same 32 again and again. A healthy network of any reasonable size should drive the loss to almost zero. It is allowed to memorize: that is the test.

Now break the loop on purpose, four ways:

```bash
python examples/foundations/one_batch_check.py --out runs/one-batch
```

- **Softmax twice.** The network's scores go through softmax before a loss that applies softmax itself. A very common bug, because both halves look right on their own
- **Gradients never cleared.** Each update uses the sum of all gradients so far
- **Last layer only.** The optimizer was handed one layer's parameters instead of the whole model's
- **Labels shuffled.** Inputs and labels were sorted differently somewhere, and no longer belong together

Which of the four will the one-batch check catch? Decide before you look.

> **Run receipt: One healthy loop and four broken ones.** Three of the four. The healthy loop reached 0.0001. Shuffled labels reached 0.0048 and passed the check, then scored 0.397 on validation.
>
> | Measured | Value | On |
> |---|---|---|
> | Nothing wrong: loss on one repeated batch | 0.0001 | train |
> | Nothing wrong: accuracy after normal training | 0.990 | validation |
> | Softmax applied before a loss that applies it again: loss on one repeated batch | 0.5998 | train |
> | Softmax applied before a loss that applies it again: accuracy after normal training | 0.988 | validation |
> | Gradients never cleared between updates: loss on one repeated batch | 0.9610 | train |
> | Gradients never cleared between updates: accuracy after normal training | 0.554 | validation |
> | Optimizer given only the last layer: loss on one repeated batch | 0.2776 | train |
> | Optimizer given only the last layer: accuracy after normal training | 0.745 | validation |
> | Labels paired with the wrong inputs: loss on one repeated batch | 0.0048 | train |
> | Labels paired with the wrong inputs: accuracy after normal training | 0.397 | validation |
>
> Run 2026-12-24 · x86_64 · 41.4 s. Command: `python examples/foundations/one_batch_check.py --out runs/one-batch`
>
> **What went wrong.** Softmax applied twice left validation accuracy at 0.988, as good as the healthy loop. Only the loss showed it, by stopping at 0.5998. It cannot go below 0.551. Watch the loss as well as the accuracy, and know what its floor should be.
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. Ten random starts on one easy three-class problem. On a harder one the same bugs do more or less damage. The bugs were planted on purpose.

The healthy loop ends at 0.0001. Three of the bugs are caught: their loss stops well above zero, and you know something is wrong after a second of training.

**Softmax twice** deserves a closer look, because the loss curve gives it away exactly. The loss's own softmax now receives numbers between 0 and 1. The best it can be handed is 1 for the right class and 0 for the other two, and that gives a probability of e / (e + 2) = 0.58. So the loss can never go below ln(1 + 2/e) = 0.551, however long you train. Most of the ten runs stick a little higher, near 0.61, with two of the 32 examples on the wrong side. Once the network is sure of a wrong answer, its softmax is almost flat there, and hardly any gradient is left to bring it back. A loss that settles on a floor you can compute is a clue. Work out what the floor would be for the mistake you suspect.

Now look at that bug's accuracy after normal training: 0.988, as good as the healthy loop. On this easy problem the picked classes come out right. Only the loss tells you, and if you had watched accuracy alone you would have shipped it, with probabilities that mean nothing.

**Shuffled labels** pass the check. The network memorizes 32 wrong labels as happily as 32 right ones. Then it scores 0.397 on validation, where guessing gets about 0.33. The one-batch check cannot see this. Reading ten decoded examples with their labels can, which is why that is on the list above.

<a id="what-the-loss-curve-tells-you"></a>
## What the loss curve tells you

| You see | Suspect first |
|---|---|
| Flat at ln K from the start | No gradient is reaching the parameters, the learning rate is far too small, or the inputs do not contain the answer |
| Falls, then flat well above zero on one repeated batch | A wrong loss, frozen layers, or a model that cannot express the answer |
| Jumps up and does not come back, or becomes `nan` | Learning rate too high, or a broken example |
| Training falls, validation falls with it | Keep going |
| Training falls, validation turns and rises | Overfitting: stop there, then look at the data |
| Validation far better than training | Regularization that is only active in training, or examples shared between the sets |
| Repeating saw-tooth | Data that is not shuffled, or one odd group of examples |

A batch loss is noisy because each batch is different. Plot an average over the last few dozen updates, and use the validation loss for decisions. [Chapter 8](#diagnose-failures-before-making-the-model-larger) takes over when the table does not settle it.

<a id="learning-rate-and-schedule"></a>
## Learning rate and schedule

The learning rate is the first setting to tune and often the only one that needs it. Too low and the run is over before the model has learned much. Too high and each step lands somewhere the gradient never described.

Try a wide range, spaced by multiplying: 0.0001, 0.001, 0.01. Stepping by adding wastes most of the trials at one end.

```bash
python examples/foundations/learning_rate_sweep.py --out runs/lr-sweep
```

Guess first: across how many powers of ten will this network train well?

> **Run receipt: A learning-rate sweep with AdamW.** A constant rate worked from 0.001 (0.964) to 0.1 (0.991). At 0.00001 it reached 0.440 and at 1 it reached 0.703.
>
> | Measured | Value | On |
> |---|---|---|
> | Rate 1e-05, constant: mean accuracy | 0.440 | validation |
> | Rate 0.0001, constant: mean accuracy | 0.589 | validation |
> | Rate 0.001, constant: mean accuracy | 0.964 | validation |
> | Rate 0.01, constant: mean accuracy | 0.988 | validation |
> | Rate 0.1, constant: mean accuracy | 0.991 | validation |
> | Rate 0.3, constant: mean accuracy | 0.937 | validation |
> | Rate 1, constant: mean accuracy | 0.703 | validation |
> | Rate 0.001, cosine: mean accuracy | 0.846 | validation |
> | Rate 0.03, cosine: mean accuracy | 0.998 | validation |
> | Rate 0.3, cosine: mean accuracy | 0.997 | validation |
> | Rate 1, cosine: mean accuracy | 0.408 | validation |
>
> Run 2026-12-24 · x86_64 · 1.9 min. Command: `python examples/foundations/learning_rate_sweep.py --out runs/lr-sweep`
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. Five random starts per rate, 500 updates each, batch of 64. The useful range moves with every one of those choices.

![Accuracy is low at both ends of the range and flat and high in the middle, with wide spread between random starts at the high end](assets/figures/learning-rate-sweep.svg)

With a constant rate, everything from 0.001 to 0.1 works: two powers of ten. That is typical of a small, easy problem, and it is why a coarse sweep is enough. Do not spend trials choosing between 0.01 and 0.012.

The two ends fail differently. **Too low**, the loss falls smoothly and is simply unfinished. At 0.00001 the network has hardly left its starting point. **Too high**, the loss jumps about and the results are a lottery: at a rate of 1, the worst of five starts got 0.517 and the best 0.973. Anyone who tried only the lucky start would call that rate fine. When repeating a run changes the answer a lot, try a lower rate. And if your best rate is the lowest or highest one you tried, you have not found the best rate. Widen the range.

A **schedule** changes the rate during the run. The common shape has two parts. **Warm-up** climbs from near zero over the first few percent of the updates, while the optimizer's running averages are still based on very few batches. **Decay** then lowers the rate, often along a cosine curve, so that the last updates are small enough to settle.

In the sweep the scheduled runs reached 0.998 at their best against 0.992 for a constant rate, and they still worked at 0.3, where the constant rate was slipping. They did worse at 0.001, because a decaying rate covers only about half the distance. So sweep again after you add a schedule. None of this is free of the toy: the direction is common, the size is this problem's.

A schedule is defined over a number of updates. If you extend a finished cosine run from 1,000 to 2,000 updates, the rate at update 900 is no longer what it was. That is a new experiment, not a continuation.

<a id="optimizer-parameters"></a>
## The optimizer

Plain gradient descent uses one learning rate for everything. **AdamW** keeps two running averages per parameter, one of recent gradients and one of their squares, and divides the first by the square root of the second. Parameters with small gradients and parameters with large ones then move at a similar pace. It is a good default, and most of the projects here use it. [F02](#source-f02)

Its settings, in the order you are likely to touch them:

- **Weight decay** pulls every parameter slightly toward zero at each update. 0.01 is PyTorch's default. Many recipes leave biases and normalization layers out of it
- **beta1 and beta2** set how long the two averages remember. The defaults are 0.9 and 0.999. Leave them alone at first
- **epsilon** keeps the division from blowing up when the second average is near zero

A learning rate only means something together with its optimizer. Run the same sweep with plain gradient descent, here called SGD, and the good range moves up: 0.3 is the best constant rate, and 0.001, which was fine for AdamW, learns almost nothing. The receipt for that sweep is below.

> **Run receipt: The same sweep with plain gradient descent.** The best constant rate was 0.3 (0.908). At 0.001 it reached only 0.413.
>
> | Measured | Value | On |
> |---|---|---|
> | Rate 0.001, constant: mean accuracy | 0.413 | validation |
> | Rate 0.01, constant: mean accuracy | 0.568 | validation |
> | Rate 0.1, constant: mean accuracy | 0.737 | validation |
> | Rate 0.3, constant: mean accuracy | 0.908 | validation |
> | Rate 1, constant: mean accuracy | 0.856 | validation |
> | Rate 3, constant: mean accuracy | 0.338 | validation |
>
> Run 2026-12-24 · x86_64 · 58 s. Command: `python examples/foundations/learning_rate_sweep.py --out runs/lr-sweep-sgd --optimizer sgd`
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. Five random starts per rate, 500 updates each, batch of 64. The useful range moves with every one of those choices.

So a recipe that says "learning rate 0.001" without naming the optimizer has told you very little.

**Gradient clipping** shortens the gradient when its total length passes a limit, keeping its direction. It protects a run from one bad batch. Log the length before clipping. Frequent clipping limits the gradient norm. Check the actual parameter changes too, since AdamW rescales each coordinate using its history.

<a id="batch-size-is-a-statistical-and-systems-choice"></a>
## Batch size

A batch is the group of examples behind one update. A larger one gives a steadier gradient and keeps the GPU busier. It also uses more memory and gives you fewer updates per pass through the data.

Start with the largest batch that fits with room to spare, then leave it. When you change it, the good learning rate moves too, so sweep the rate again before you conclude anything. If the batch you want does not fit, you can add up gradients over several smaller ones. That is **gradient accumulation**, and [chapter 14](#sequence-training) covers it.

<a id="epochs-steps-and-stopping"></a>
## Epochs, steps and stopping

A **step** is one update. An **epoch** is one pass through the training set. With 10,000 examples and a batch of 20, an epoch is 500 steps. Say which one you mean, and report steps when you compare runs with different batch sizes.

More steps improve the fit to the training set and can harm the fit to everything else. **Early stopping** keeps the checkpoint with the best validation score and gives up after a set number of checks without improvement. Decide that number, and the smallest improvement you would care about, before the run. With a small validation set the score wobbles, and a rule that reacts to every wobble picks a lucky moment, not a good model.

<a id="dropout-and-other-regularization"></a>
## Regularization

Anything that makes memorizing harder, so that the model has to find something more general, is **regularization**. In rough order of usefulness:

- **More independent examples.** Nothing below competes with this
- **Augmentation**: changed copies of the inputs whose label stays true. Mirroring a photo of a screw is fine. Mirroring a photo of the letter b is not. The test is always whether the label survives
- **Stopping early**, as above
- **Weight decay**
- **Dropout**: switch off a random fraction of the activations at each training update. It must be off when you evaluate, and `model.eval()` does that. Forgetting it gives different answers for the same input and a validation score that is worse than it should be

Add one when you see training and validation separate, and not before. None of them can repair wrong labels.

<a id="precision-policy-and-autocast"></a>
## Precision

Numbers can be stored in fewer bits to save memory and time. **FP32** uses 32 and is the safe choice. **BF16** uses 16, with the same range as FP32 and much coarser steps. **FP16** also uses 16, with finer steps and a much smaller range, so small gradients can vanish to zero.

**Autocast** selects a computation format for each eligible operation. The parameters stay in the format you supplied, here FP32.

```python
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = loss_fn(model(x), y)
loss.backward()
```

Use BF16 on a card that supports it in hardware, which [Set up a workspace you can trust](#your-computer-and-the-training-workspace) shows you how to check. FP16 also needs **loss scaling**: multiply the loss before the backward pass and divide the gradients after it, before clipping. PyTorch's examples give the exact order. [F12](#source-f12)

If the loss becomes `nan`, replay the same step in FP32 with the same inputs and starting state. A difference gives you a lead on a precision problem.

<a id="a-controlled-tuning-sequence"></a>
## A tuning sequence you can defend

1. Overfit one batch.
2. Run a short baseline with ordinary settings on all the data. Save its validation score.
3. Sweep the learning rate, a factor of three or ten apart, with short runs.
4. Run longer at the best rate, watching where training and validation separate.
5. Change one other thing, for a reason you wrote down first. Usually it is the data.
6. Run the finalist with several seeds, then score the test set once.

Keep the losing runs. A list of what did not help is worth as much as the winner.

<a id="spend-a-fixed-search-budget"></a>
### Spend a fixed search budget

Searching settings is an experiment too, and it has rules:

- **Fix the number of trials before you start.** Stopping when you see a number you like is a way of choosing your own answer
- **Give every method the same number.** A new idea with 50 trials against a baseline with 1 mostly measures patience
- **Prefer random settings to a grid.** Usually one or two settings matter and you do not know which. A 4 by 4 grid tries only four learning rates in sixteen runs. Sixteen random draws try sixteen. [G01](#source-g01)
- **Choose on validation data, and report how many trials you ran.** The best of many is partly the luckiest of many

The last two can be measured. This spends 16 trials on a grid and 16 at random over learning rate and weight decay, twenty times over, with a validation set of only 100 examples. Then it scores each winner on 5,000 fresh ones:

```bash
python examples/foundations/search_budget.py --out runs/search
```

> **Run receipt: Sixteen trials on a grid, sixteen at random.** Winners scored 0.954 (grid) and 0.949 (random) where they were chosen, and 0.928 and 0.932 on 5,000 fresh examples.
>
> | Measured | Value | On |
> |---|---|---|
> | Trials given to each method, each repeat | 16 |  |
> | Grid: winner's accuracy where it was chosen | 0.954 | validation |
> | Grid: the same winner on 5,000 fresh examples | 0.928 | fresh |
> | Grid: least lucky repeat | 0.879 | fresh |
> | Random: winner's accuracy where it was chosen | 0.949 | validation |
> | Random: the same winner on 5,000 fresh examples | 0.932 | fresh |
> | Random: least lucky repeat | 0.903 | fresh |
> | Repeats where random search found the better model | 10 of 20 | fresh |
>
> Run 2026-12-24 · x86_64 · 4.5 min. Command: `python examples/foundations/search_budget.py --out runs/search`
>
> **What went wrong.** A first version kept the range fixed and used an easier problem. Every winner scored about 1.0, and the grid looked good because one of its four columns happened to sit on a good rate. A comparison of search methods can be decided by where you happened to put the grid.
>
> **Limits.** Synthetic data made by a rule we wrote. It says nothing about performance on a real problem. Two settings, one of which hardly matters. A search over many settings could come out differently. 100 validation examples, few on purpose, to make the selection effect visible. Each repeat moves the range of learning rates, by an amount fixed by its seed.

Two results, one large and one small.

The large one: the winners scored 0.954 and 0.949 on the validation set that chose them, and 0.928 and 0.932 on fresh data. Nobody cheated. Picking the highest of sixteen noisy scores picks good settings and good luck together, and the luck does not come with you. That gap is why the test set stays shut until the choosing is over.

The small one: random search found the better model in 10 of 20 repeats, and on average the two are close. The least lucky grid did worse than the least lucky random search, 0.879 against 0.903, which is where a grid's weakness should show: when its few rates fall badly, all of its trials fall badly with them. With one setting that matters and a wide range of good values, almost any search works. The case for random search grows with the number of settings, which this test did not try.

<a id="exercises-7"></a>
## Try it

1. Run the sweep with `--optimizer sgd`. Predict whether the best rate will be higher or lower than AdamW's, and by how much.
2. In `one_batch_check.py`, add a variant that forgets `loss.backward()`. Predict the one-batch loss to two decimals before you run it.
3. Run the sweep with `--batch 8`, so that each update sees 8 examples instead of 64. Which end of the range of good rates moves?
4. A different kind of data: you train a model on 40,000 product reviews to predict 1 to 5 stars. Its loss sits at 1.61 for 2,000 steps. What does that number tell you, and what are the first three things you check?

<a id="training-loop-checkpoint"></a>
## Checkpoint

You can say what the first loss of a new classifier should be, and what it means to fail the one-batch check. Given a tuned result, your first question is how many trials it took.

<a id="diagnose-failures-before-making-the-model-larger"></a>
# 8  Find the first wrong boundary

The training finished without an error, and the model is bad. The tempting next step is to change the model: more layers, more steps, another learning rate. Each try takes an hour and may move the score a little, which feels like progress. If a label file was joined to the wrong rows, none of it will ever help.

> **Principle.** Data passes through a chain of steps on its way to a prediction. Find the earliest step where what is there differs from what should be there. Repair that one first, because everything after it is built on it.
>
> **Use it when** a result is worse, or better, than you can explain. **It misleads when** two faults sit on the same chain. Repair the first, then look again.

<a id="locate-the-first-wrong-boundary"></a>
## Locate the first wrong boundary

Here is the chain, with something you can look at after every step.

| After this step | Look at | Ask |
|---|---|---|
| Read the file | one raw record | Is this the record I meant? |
| Join the label | input and label side by side | Would I have given this label? |
| Prepare the input | the exact numbers or text the model gets | Is something cut off, swapped or scaled twice? |
| Make a batch | its shape, one item turned back into something readable | Do inputs and labels still line up? |
| Predict | the output's shape and range | Is it what the loss expects? |
| Compute the loss | the very first value | Is it what a model that knows nothing should get? |
| Compute the gradient | its size, layer by layer | Zero? Enormous? Not a number? |
| Update | how much each layer changed | Did the layers I meant to train move? |
| Save and load | predictions before and after | Are they the same? |
| Use | one known input, all the way through | Is it prepared the same way as in training? |

You need not go from top to bottom. Look in the middle. If the prepared input and its label are right, everything above them is right too, and you have halved the search.

It helps to have about ten inputs whose answers you know by heart: ordinary ones, an edge case, one with a missing value, one that should be declined. They come from the twenty you wrote by hand in [chapter 4](#build-a-dataset-that-teaches-the-job). Run them after every change to the data code, the libraries or the export.

<a id="six-quiet-mistakes"></a>
## Six quiet mistakes

`broken_runs.py` trains the same small network seven times: once correctly, and once with each of six mistakes. None of them crashes. The task has four classes, so guessing scores about 0.25.

```bash
python examples/evidence/broken_runs.py --out runs/broken-runs
```

"Reported" is the score the training program prints. "In use" is the score on fresh data in the finished program.

| Mistake | Reported | In use |
|---|---:|---:|
| None | 0.947 | 0.944 |
| Labels joined to the wrong rows | 0.244 | 0.244 |
| Loss summed over the batch, not averaged | 0.249 | 0.255 |
| Inputs scaled in training, not in use | 0.947 | 0.253 |
| A column written after the answer was known | 1.000 | 0.282 |
| A layer replaced after the optimizer was built | 0.742 | 0.750 |
| `loss.backward(loss)` for `loss.backward()` | 0.954 | 0.953 |

Look at the table before you read on, and ask which mistakes the training program would have told you about. Two of them score about as well as chance, so you would at least know that something is wrong. One looks like a mediocre model. Three look healthy, and one of those three looks *perfect*.

Now go through them with one test each. Every test has a healthy value you know in advance, without training anything.

<a id="labels-joined-to-the-wrong-rows"></a>
**Labels joined to the wrong rows.** *Symptom:* the training loss barely falls and validation stays at chance. *Test:* print forty rows with their labels and work out the answers yourself. Here the share that agreed was 0.29, about what guessing gives. *Repair:* join on the record's `id`, never on its position in the file.

<a id="a-loss-with-the-wrong-size"></a>
**A loss with the wrong size.** *Symptom:* the loss jumps about and the model stays at chance. *Test:* look at the first loss, before any learning. A model that knows nothing about four classes should get ln 4 = 1.386. This one started at 64.7 times that, close to the batch size, 64. The gradient was too large by the same factor, and every step overshot. *Repair:* average over the examples. The number ln K, for K classes, is worth remembering.

<a id="two-copies-of-the-preparation"></a>
**Two copies of the preparation.** *Symptom:* excellent in training, useless in the product. *Test:* send the same five records through the training code and through the prediction program, and compare the numbers that reach the model. Healthy is no difference at all. Here the largest was 1,526.1, on numbers that should lie between about -3 and 3. *Repair:* save the preparation with the model, and let both programs load that one copy.

<a id="a-column-from-the-future"></a>
**A column from the future.** *Symptom:* a score that is too good. *Test:* shuffle one column among the rows, so that it no longer belongs to its row, and see how much accuracy goes. With this column shuffled, accuracy fell by 0.64. Then ask when that column gets its value. A clerk filled it in after the case was closed. *Repair:* remove every column that does not exist at prediction time. The test finds what the model leans on. Only you can say whether it may.

<a id="a-layer-nobody-updates"></a>
**A layer nobody updates.** *Symptom:* the loss falls and then settles too high, like a model that is too small. *Test:* copy the weights before training, and compare afterwards. One layer had changed by exactly 0.0. Its gradients were fine. The optimizer had been given the old layer and knew nothing of the new one. *Repair:* build the optimizer last. A larger model might have raised the score and hidden the fault.

<a id="a-gradient-with-the-wrong-size"></a>
**A gradient with the wrong size.** *Symptom:* none. This run scored as well as the healthy one. *Test:* nudge one weight up and down a little and measure how the loss changes. [Chapter 2](#numbers-tensors-parameters-and-learning) explains this finite-difference check. The slope you measure should equal the gradient the code computed, and here the gradient was 1.42 times too large at the start. The extra `loss` in the brackets multiplies every gradient by the current loss. This mistake sits in a published teaching notebook. [T21](#source-t21) It is harmless here, by luck. On a task whose loss starts at 100, or falls to 0.001, it would not be. *Repair:* `loss.backward()`. Use the check whenever you write your own loss or your own layer.

> **Run receipt: Six quiet mistakes and the test that finds each.** No run crashed. The leaked column reported 1.000 and scored 0.282 in use. Each test rang for its own mistake only, on every seed.
>
> | Measured | Value | On |
> |---|---|---|
> | Nothing wrong: accuracy in use | 0.944 | fresh data |
> | Labels joined to the wrong rows: accuracy in use | 0.244 | fresh data |
> | Loss summed over the batch, not averaged: accuracy in use | 0.255 | fresh data |
> | Inputs scaled in training, not at prediction: accuracy in use | 0.253 | fresh data |
> | A column written after the answer was known: accuracy in use | 0.282 | fresh data |
> | Layer replaced after the optimizer was built: accuracy in use | 0.750 | fresh data |
> | Loss.backward(loss) instead of loss.backward(): accuracy in use | 0.953 | fresh data |
>
> Run 2026-12-24 · x86_64 · 23.8 s. Command: `python examples/evidence/broken_runs.py --out runs/broken-runs`
>
> **What went wrong.** The run with loss.backward(loss) reported 0.954. The healthy run reported 0.947, so the score gave no hint of the wrong gradient. A score cannot prove that the training code is right.
>
> **Limits.** A small network on invented data with four classes, averaged over five seeds. How much a mistake costs depends on the task. The runs use plain gradient descent with momentum. With AdamW the summed loss does little visible harm.

Each test rang for its own mistake and stayed silent for the five others, on every seed. That is what makes a test useful. "The loss looks strange" fits all of them, while "the first loss is 64.7 times too large" fits one.

<a id="give-it-something-it-must-not-see"></a>
### One more test: change what it must not see

Test forbidden inputs by changing just one. For a causal language model, edit a later token ID, keep the length fixed and disable dropout in evaluation mode. Repeat the unchanged input first to measure numerical variation. An earlier prediction moving beyond that tolerance warrants investigation. A bidirectional encoder can legitimately see both sides. See [chapter 12](#how-a-language-model-becomes-a-prediction-machine) and [chapter 13](#train-a-miniature-language-model-from-random-weights).

<a id="when-loss-does-not-fall"></a>
## When the loss does not fall

Take one small batch and train on it over and over. A healthy model learns it by heart. [Chapter 7](#read-and-control-the-training-loop) shows how. If it cannot, the chain is broken between the batch and the update. Check in this order:

1. The first loss against ln K.
2. That input and label belong together *inside the batch*.
3. That the output is what the loss expects. PyTorch's cross-entropy wants raw scores, and a softmax before it is a common mistake.
4. That gradients are neither zero nor infinite, and are cleared between steps.
5. That every layer you want to train changes.

Only then touch the learning rate, and the size of the model last of all. If the model does learn the batch by heart, the machinery works. Shuffled labels pass this check, by the way. A model can memorize nonsense.

<a id="when-training-improves-and-validation-worsens"></a>
## When training improves and validation worsens

The model is learning things that are true only of the training data. This is **overfitting**, and the name is not yet a diagnosis. Ask what it could be memorizing. Is there an ID among the inputs? Are there many copies of few sources? Do the labels contradict each other, so that memorizing is the only way to be right? Is validation prepared by different code?

Then choose the cure that fits: more independent sources, fewer steps, fewer trainable weights, cleaner labels. If validation comes from another place or another month than the training data, stopping earlier will not help much. That is a gap in the data.

Read the errors one at a time. Twenty wrong answers sorted into piles say more than the curve does.

<a id="when-the-gpu-runs-out-of-memory"></a>
## When the GPU runs out of memory

Note *when* it happens, because each phase fills memory with something else.

| It fails while | Memory is taken by | Try |
|---|---|---|
| loading | the weights, sometimes in two copies | a smaller model, a more compact number format |
| predicting | values kept for the backward pass | a smaller batch, shorter inputs |
| computing gradients | those values and the gradients | recomputing instead of keeping (checkpointing) |
| the first update | the optimizer's own numbers, two per weight for Adam | training fewer weights |
| evaluating | a larger batch, or outputs collected in a list | smaller evaluation batches, no gradients |
| saving or merging | a temporary second copy | doing it on the CPU |

If memory grows with every step, something is being kept. The usual culprit is a list of losses that still hold on to their whole computation. Store `loss.item()`. [Chapter 15](#the-real-memory-and-compute-budget) does the arithmetic.

Other programs use the same card. Look at who owns the memory before you stop anything.

<a id="when-the-gpu-is-mostly-idle"></a>
## When the GPU is mostly idle

The GPU is waiting for something: reading files, decoding pictures, preparing text. Time one step of each. Do slow preparation once and store the result. Load with a few worker processes, not forty.

A very small model may leave the card idle for another reason: starting each little operation costs more than doing it. A larger batch helps, or the CPU.

Compare speeds only with their units. Pictures per second at 256 pixels and at 1,024 pixels are different work. Tokens per second may or may not count padding. Say which.

<a id="when-outputs-look-memorized-or-repetitive"></a>
## When outputs look memorized or repetitive

Look for copies in the training data, too many passes over a small set, and settings of the generator that always pick the likeliest next piece. Then ask for a combination the data never contained: your style on a new topic, your object in another room. If the old room comes back with the object, the two were always shown together, and only more varied examples will separate them. Trying seeds until one looks good repairs nothing.

<a id="when-the-exported-model-differs"></a>
## When the exported model differs

Send the same inputs through every version you have made: the training checkpoint, the merged model, the compressed one, the running service. The first pair that disagrees names the step at fault. The usual causes are a different tokenizer or text template, different preparation, and a model left in training mode, where dropout still removes values at random.

Compressing a model changes its numbers, so some difference is expected. Run your evaluation again on the version you ship. That it loads proves little. [Chapter 30](#turn-a-checkpoint-into-a-usable-application) goes through this.

<a id="a-debugging-notebook-that-compounds-in-value"></a>
## A debugging notebook that compounds in value

Seven short lines for each failure: what you saw, the smallest way to make it happen, what you expected, what you found, the cause, the change, and how you know it worked. Mark clearly whether the cause is *confirmed* or a guess. It is confirmed when you can switch the failure on and off.

Such notes pay you back, because faults return. They also keep you honest. The model that improved last week may owe it to a corrected label file and not to the clever new layer you added the same day.

<a id="exercises-11"></a>
## Try it

1. In `broken_runs.py`, the summed loss ruins a run that uses plain gradient descent. Replace `torch.optim.SGD(...)` with `torch.optim.AdamW(model.parameters(), lr=0.01)`. Predict whether the score recovers, and whether the test still rings.
2. Two faults at once: put `leaked_column` and `raw_inputs_at_use` in one run. In which order would the chain find them, and what would you see after repairing only the first?
3. A model for chest X-rays does very well at the hospital where it was trained and poorly at every other. Name three boundaries where the cause could sit, and one test for each.
4. Take one of your own saved models. Load it in a fresh program, send in a training example, and compare the prediction with the one from training. Then change one preparation setting on purpose and see whether anything warns you.

<a id="checkpoint-diagnosis"></a>
## Checkpoint

When a run disappoints, you can say which boundary you checked last, what you found there, and what value you expected. You do not enlarge a model before the first loss, the labels and the updates have been checked.

<a id="make-a-run-reproducible-and-recoverable"></a>
# 9  Leave evidence you can check later

In three months you will find a folder called `final_v2_good` with a weight file in it. You will want to know what data it saw, which code made it, and whether the 91% in your notes belongs to it. The weights cannot tell you.

> **Principle.** A result is worth what you can check about it later. Save enough to run it again, and enough to recompute its score without running it again.
>
> **Use it when** a run takes longer than a coffee, or when somebody will rely on its number. **It misleads when** record-keeping replaces thinking. A perfect record of a bad comparison is still a bad comparison.

This chapter needs no special tool. A folder, Git and a few lines of Python do the job. [Appendix E](#tools) describes a program that automates much of it, once you know what you are automating.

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

**Write the decision rule.** [Chapter 5](#decide-whether-the-model-actually-improved) explains it: what you compare, by which number, and what you will do for each of the three outcomes. Put it in the experiment plan and commit the file. Git dates can be set by the author. For proof of timing, lodge the plan with an independent timestamping service before the run. [U05](#source-u05)

**Do a preflight.** Spend one minute trying to make the run fail before it spends eight hours. Read all the input files and check their hashes. Run two updates at the largest input size. Save, load and evaluate once. Check the free disk space against the size of all the checkpoints you plan to keep. Most long runs that die do so at the first save or the first evaluation, on something this would have found.

<a id="randomness-has-several-sources"></a>
## Randomness has several sources

Starting weights, the order of the examples, dropout, augmentation and sampling all use random numbers. Set the seed of each generator you use: Python's, NumPy's, PyTorch's, and those in the data-loading processes.

Set a seed and test replay on the same machine with the same software. It does not promise the same numbers on another card or in another version, and some GPU operations vary by themselves. PyTorch says so plainly. [F14](#source-f14)

A seed also hides something. If model A beats model B with seed 7, seeds 8 and 9 may disagree. Before you believe a small difference, run both with several seeds and look at the spread. If the difference disappears in the spread, report that.

<a id="checkpoints-serve-different-purposes"></a>
## Checkpoints serve different purposes

A checkpoint for *using* the model needs the weights and the preparation. A checkpoint for *continuing* the training needs more: the optimizer's memory of past gradients, the step number, which sets the learning rate, and the state of every random generator, including the one that decides which examples come next.

An adapter ([chapter 17](#teach-a-small-language-model-one-useful-behavior)) is smaller still. It holds only the changes to a base model, and it is useless, or quietly wrong, on any other base. Store the exact base revision with it.

Save to a temporary name first, and rename the file when it is complete. If the power fails halfway, the previous checkpoint is still whole. Never delete the last good one before the new one has been loaded once. How often to save? As often as the work you are willing to lose.

<a id="practice-interruption-on-a-tiny-run"></a>
## Resuming is not the same as continuing

"The run resumed without an error" and "the run went on as if nothing had happened" are two claims. Try them on something small.

`resume_drill.py` trains one small model without a break. It then stops copies of the same run halfway and lets a fresh Python process pick each of them up, from checkpoints that leave something out.

```bash
python examples/evidence/resume_drill.py --out runs/resume-drill
```

> **Run receipt: Four ways to resume one run.** With everything saved, the weights were identical. With anything left out, the run resumed without an error and ended somewhere else.
>
> | Measured | Value | On |
> |---|---|---|
> | Never interrupted: loss | 0.2953 | validation |
> | Left out nothing: loss | 0.2953 | validation |
> | Left out random state: loss | 0.2990 | validation |
> | Left out optimizer: loss | 0.2977 | validation |
> | Left out everything but the weights: loss | 0.2121 | validation |
> | Left out nothing: largest weight difference | 0.0000 | against the uninterrupted run |
> | Left out random state: largest weight difference | 0.0352 | against the uninterrupted run |
> | Left out optimizer: largest weight difference | 0.0569 | against the uninterrupted run |
> | Left out everything but the weights: largest weight difference | 0.1775 | against the uninterrupted run |
>
> Run 2026-12-24 · x86_64 · 43.5 s. Command: `python examples/evidence/resume_drill.py --out runs/resume-drill`
>
> **What went wrong.** The checkpoint that held only the weights gave the lowest loss. It had forgotten the step number, started again from zero, and trained for 600 updates instead of 400. A broken resume can look like an improvement.
>
> **Limits.** One seed, one small model, on the CPU of one computer. On a GPU even a complete checkpoint may not repeat bit for bit.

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

<a id="project-classify-your-own-small-image-collection"></a>
# 10  Project: classify your own small image collection

You have photographs of a metal part and three folders to sort them into: acceptable, scratched, bent. To you the difference is obvious. To the computer each photograph is tens of thousands of numbers, and a scratch that moves by one centimeter changes a completely different set of them.

So the first question comes before any training: what must a network already believe about pictures, so that a few hundred of them can teach it something?

> **Principle.** An architecture is an assumption about the data, made before the first example is seen. A convolution assumes that a small pattern means the same thing wherever it appears.
>
> **Use it when** that is true of your data. The network then learns at one position what it needs at all of them. **It misleads when** the pattern is larger than the window the network looks through, or when neighbors in your data are not really neighbors.

<a id="one-filter-many-positions"></a>
## One filter, many positions

Take a row of seven pixels and a filter of two weights, [−1, 1]. Slide the filter along the row. At each step, multiply and add:

| Row | Output |
|---|---|
| 0 0 9 9 0 0 0 | 0, 9, 0, −9, 0, 0 |
| 0 0 0 0 9 9 0 | 0, 0, 0, 9, 0, −9 |

The filter says 9 where the row steps up and −9 where it steps down. Move the bright patch, and the same answers move with it. Two weights have found the edge in both places. That is a **convolution**. In a color image the filter covers a small square, here 3 × 3 pixels in all three colors, and a layer has many filters side by side.

Now keep only the largest answer of each row: 9 and 9. The position is gone, and "there is a step up somewhere" is left. Taking the average works too. Summarizing a region like this is called **pooling**.

The alternative is a **dense** layer, where every output has its own weight for every pixel. It would need one set of weights for an edge at position 2 and another for an edge at position 4, and it learns each set only from examples that have an edge there.

<a id="watch-the-assumption-work"></a>
## Watch the assumption work, and fail

We can test that. The pictures are 32 × 32 pixels with one circle, square or triangle. During training the shape is always somewhere in the left half. Then we ask about shapes in the right half.

```bash
python examples/tiny-ml/cnn_vs_dense.py --out runs/cnn-vs-dense
```

A dense network gets about as many parameters as the convolutional one, and a second one gets far more. Two further questions probe the assumption from the other side. What if all the pixels are shuffled, in the same way for every picture? And can a network that averages over positions tell left from right? Write down your guesses first.

> **Run receipt: Four networks, one assumption.** Trained on shapes in the left half, the convolutional network recognizes them just as well in the right half and the dense networks fall to guessing. After a fixed shuffle of the pixels the order is reversed.
>
> | Measured | Value | On |
> |---|---|---|
> | Convolutional: seen | 1.000 | test |
> | Convolutional: moved | 1.000 | test |
> | Convolutional: everywhere | 1.000 | test |
> | Convolutional: scrambled | 0.657 | test |
> | Convolutional: side | 1.000 | test |
> | Dense, same size: seen | 0.803 | test |
> | Dense, same size: moved | 0.367 | test |
> | Dense, same size: everywhere | 0.746 | test |
> | Dense, same size: scrambled | 0.737 | test |
> | Dense, same size: side | 1.000 | test |
> | Dense, large: seen | 0.916 | test |
> | Dense, large: moved | 0.325 | test |
> | Dense, large: everywhere | 0.834 | test |
> | Dense, large: scrambled | 0.834 | test |
> | Dense, large: side | 1.000 | test |
> | Convolutional, ring: seen | 1.000 | test |
> | Convolutional, ring: moved | 1.000 | test |
> | Convolutional, ring: everywhere | 1.000 | test |
> | Convolutional, ring: scrambled | 0.651 | test |
> | Convolutional, ring: side | 0.498 | test |
> | Convolutional: parameters | 24,003 |  |
> | Dense, same size: parameters | 24,627 |  |
> | Dense, large: parameters | 1,575,939 |  |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 8.5 min · peak 82 MiB of GPU memory allocated. Command: `python examples/tiny-ml/cnn_vs_dense.py --out runs/cnn-vs-dense`
>
> **What went wrong.** We expected a network that averages over positions to be unable to tell left from right. It was right every time. The zeros beyond the edge of the image tell its filters where the border is. With the image wrapped into a ring it fell to guessing. Test the assumption in the code, not the one in the textbook.
>
> **Limits.** Drawn shapes of 32 x 32 pixels, 1,500 training images, five seeds. The dense networks were given one learning rate and no augmentation. Moving the training shapes about at random would help them. The graphics card and the processor were shared with other programs, so times are not benchmarks.

**Moved.** The convolutional network does not notice. The dense ones fall to 0.367 and 0.325, and guessing gives 0.333. They learned "a triangle in the left half", which is another thing entirely. The large one has 64 times as many parameters, and that bought nothing here. What it needed was examples from the right half.

**Everywhere.** Given those examples, the dense networks still trail. They have to learn each position separately, and 1,500 pictures do not cover them all.

**Scrambled.** Now neighboring pixels are no longer neighbors. The information is all still there, moved about by a fixed rule. The dense networks do about as well as before, because they never knew which pixels were neighbors. The convolutional network drops from 1.000 to 0.657, behind both of them. Its belief is now false. It still beats guessing, since a square of a given width covers more pixels than a triangle, and counting survives the shuffle.

**Side** went against us. A network that averages over positions should not be able to tell left from right. We expected a coin toss, and it scored 1.000. The leak is the border. Filters that hang over the edge of the picture see zeros there, so the edge itself is a pattern, and a shape close to the left edge looks different from one close to the right. Wrap the picture into a ring, so that no filter ever meets an edge, and the same network scores 0.498. The assumption written on the box and the assumption in the code were not the same. It took a test to find out.

<a id="sort-the-metal-parts"></a>
## Sort the metal parts

Now the project. You will want to use your own photographs, and at the end you will. First run everything on pictures this script draws, so that when something goes wrong later you know it is the photographs.

```bash
python examples/tiny-ml/make_classification_data.py --kind parts --out data/parts --train 200 --val 60 --test 100
```

Open a few. A metal bar with two holes lies on a desk, turned any way. In a third of the pictures it is **bent**, in a third it carries a **scratch**. The desk has scratches of its own, and they do not count. The labeling rule is in the script: up to 0.12 radians of bend is within tolerance, 0.5 and more is bent, and nothing is drawn in between. On real parts, that sentence is the first thing to write, and the cases in between are the ones people argue about.

The folders are the labels:

```text
data/parts/
  train/acceptable/  train/bent/  train/scratched/
  val/...            test/...
```

<a id="convolutions-features-and-the-output-head"></a>
### The network

`TinyCNN` has five stages. Each slides 3 × 3 filters over what the stage before produced and keeps the positive answers. Between stages the width and height are halved, by keeping the largest of every 2 × 2 values. The number of filters grows from 16 to 64. A last average over all positions leaves 64 numbers, and one dense layer turns those into three scores, one per class. In total it has 98,115 parameters.

Stacking makes small filters see far. After the first stage an output has looked at 3 × 3 pixels of the picture. Halving doubles the reach of everything that follows: after three stages it has looked at 18 × 18, after five at 78 × 78. This window is the **receptive field**. Remember the two numbers.

The scores go straight into cross-entropy, which does its own softmax. [Chapter 7](#read-and-control-the-training-loop) shows what happens if you apply it twice.

<a id="batch-normalisation"></a>
### Batch normalization, and its two modes

Between filter and activation sits a layer we have not met: **batch normalization**. For each filter it takes the answers of the whole batch, subtracts their mean and divides by their spread. The next stage then always receives numbers of a familiar size, which usually makes training faster and steadier.

There is a catch. In training, an image's result depends on the other images in its batch. When you use the model there may be only one image, so the layer also keeps running averages of the means and spreads, and uses those instead. `model.train()` and `model.eval()` switch between the two. Forget `model.eval()` and the same photograph gets a different answer depending on its company. If the averages lag behind, validation looks terrible while training looks fine. You will see that in the first epochs of the next command.

<a id="step-one-eight-pictures"></a>
### Step one: eight pictures

```bash
python examples/tiny-ml/train_image_classifier.py --data data/parts --out runs/parts-eight --overfit 8 --epochs 100
```

This trains on eight pictures and scores the same eight. The loss should fall below 0.05 and the accuracy reach 1.0, in seconds. If your version cannot do that, look for swapped labels, a frozen output layer, or pictures that are all black. A good result says that the machinery works, and nothing about new pictures.

<a id="step-two-all-of-them"></a>
### Step two: all of them

```bash
python examples/tiny-ml/train_image_classifier.py --data data/parts --out runs/classifier
```

The script shows training and validation loss, keeps the epoch with the lowest validation loss, and prints its **confusion matrix**: one row per true class, one column per answer. It does not touch the test folder. That is a separate command, for when you have finished choosing:

```bash
python examples/tiny-ml/final_test.py runs/classifier --data data/parts
```

Five seeds of this and of four variants, all scored on 300 test pictures at the end:

```bash
python examples/tiny-ml/repeat.py --out runs/parts --seeds 0 1 2 3 4 --final-data data/parts \
  --variant scratch "" --variant short-window "--stages 3" --variant imagenet "--backbone mobilenet" \
  --variant half-size "--size 48" --variant augmented "--augment" -- train_image_classifier.py --data data/parts
```

> **Run receipt: Acceptable, bent or scratched.** From random weights the small network finds the scratches and guesses about the bends. A new output layer on a frozen ImageNet network gets nearly everything right.
>
> | Measured | Value | On |
> |---|---|---|
> | scratch: Accuracy | 0.677 | test |
> | scratch: Recall, acceptable | 0.456 | test |
> | scratch: Recall, bent | 0.616 | test |
> | scratch: Recall, scratched | 0.958 | test |
> | short-window: Accuracy | 0.423 | test |
> | imagenet: Accuracy | 0.991 | test |
> | imagenet: Recall, acceptable | 1.000 | test |
> | imagenet: Recall, bent | 1.000 | test |
> | imagenet: Recall, scratched | 0.972 | test |
> | scratch: Parameters | 98,115 |  |
> | imagenet: Parameters | 1,520,931 |  |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 15.4 min · peak 281 MiB of GPU memory allocated. Command: `python examples/tiny-ml/repeat.py --out runs/parts --seeds 0 1 2 3 4 --final-data data/parts --variant scratch "" --variant short-window "--stages 3" --variant imagenet "--backbone mobilenet" --variant half-size "--size 48" --variant augmented "--augment" -- train_image_classifier.py --data data/parts`
>
> **What went wrong.** The first edition of this book told readers to train a network with the three stages of the short-window rows, and said that nobody had run it. It is little better than guessing. It looks at 18 x 18 pixels at a time. Compare the reach of the network with the size of what it must see, and run a recipe before you publish it.
>
> **Limits.** Drawn pictures, not photographs: 200 training, 60 validation and 100 test pictures per class, five seeds. The rows for half-size and augmented are in the full record; the exercises use them. Checked on a CPU for one seed with 4 threads: scratch took about 2 minutes, and 10 epochs of the ImageNet version 23 seconds. The graphics card and the processor were shared with other programs, so times are not benchmarks.

Start with **scratch**, the command you just ran. It is right 0.677 of the time. That beats guessing, and nobody would put it on a workbench. The average hides what is going on. Here is the test confusion matrix of the first seed:

| Truth | Answered acceptable | Answered bent | Answered scratched |
|---|---:|---:|---:|
| acceptable | 49 | 48 | 3 |
| bent | 38 | 62 | 0 |
| scratched | 1 | 3 | 96 |

Scratches are nearly solved, even with the decoy scratches on the desk. Bent and acceptable are close to a coin toss. That makes sense. A scratch is a small local pattern, just what a convolution assumes. A bend is spread over the whole bar, and any small piece of a bent bar looks straight.

![Six test pictures with the network's answers. Top row: right answers. Bottom row: the most confident wrong answer for each class, including a gently bent bar called acceptable](assets/figures/classifier-predictions.png)

*Test pictures from the first seed. Above, the first right answer in each class. Below, the most confident wrong one. Look at the numbers in brackets: being sure and being right are separate things.*

**Short window** has three stages instead of five, so it sees 18 × 18 pixels at a time. The first edition of this book recommended those three stages, and said openly that nobody had run them. Now we have, with batch normalization and four times the epochs to help: 0.423, where guessing gets 0.333. Eighteen pixels are often too few to tell a scratch on the part from one on the desk. More epochs do not widen the window, and the loss curve alone would not have told you why. Before you add layers for their own sake, ask how large the thing is that you want to see, and how far your network can look.

<a id="transfer-learning-before-a-bigger-scratch-network"></a>
## Borrow the eyes

So how do we get the bends? We could collect more pictures. Or we could start with a network that has already seen a great many.

MobileNetV3-Small was trained on ImageNet, over a million photographs of dogs, teapots and trucks. Its first layers respond to edges and textures, the later ones to shapes. We keep all of it exactly as it is, take off the last layer, and train a new one for our three classes. This is **transfer learning** in its simplest form, a *frozen backbone* with a new *head*. [M06](#source-m06)

```bash
python examples/tiny-ml/train_image_classifier.py --data data/parts --out runs/borrowed --backbone mobilenet
```

The download is 10 MB. The result is the **imagenet** row above: 0.991. Every bend is found, in all five runs. Only 3,075 numbers were trained. The features for "gently curved bar" were lying ready in a network that was trained to name animals and household objects.

Two details decide whether this works:

- **Prepare the pictures its way.** The backbone expects 224 × 224 pixels, scaled with particular means and spreads. They come with the weights, and the script puts the scaling inside the model so that nobody can forget it
- **Freeze all of it.** The batch normalization layers have running averages that move whenever the model is in training mode, even when every weight is frozen. The script puts the backbone back into evaluation mode before each batch

<a id="is-it-always-better"></a>
### Is it always better?

No. Here is the same contest on real photographs: bean leaves, healthy or with one of two diseases, about 180 MB. [V01](#source-v01) This time the number of labeled pictures varies. A third method, **fine-tune**, lets the borrowed layers move as well, at a tenth of the speed of the new one.

```bash
python examples/tiny-ml/fetch_beans.py --out data/beans
python examples/tiny-ml/compare_transfer.py --data data/beans --out runs/transfer-beans \
  --methods scratch head fine-tune --seeds 0 1 2 3 --final-test
```

> **Run receipt: Real leaves, more and more labels.** Borrowed features save labels: frozen, they do as well with 20 pictures per class as the small network does with 80. With 320 per class the two are level.
>
> | Measured | Value | On |
> |---|---|---|
> | scratch, 5 images per class | 0.572 | test |
> | scratch, 20 images per class | 0.697 | test |
> | scratch, 80 images per class | 0.799 | test |
> | scratch, 320 images per class | 0.881 | test |
> | head, 5 images per class | 0.703 | test |
> | head, 20 images per class | 0.799 | test |
> | head, 80 images per class | 0.846 | test |
> | head, 320 images per class | 0.887 | test |
> | fine-tune, 5 images per class | 0.680 | test |
> | fine-tune, 20 images per class | 0.787 | test |
> | fine-tune, 80 images per class | 0.871 | test |
> | fine-tune, 320 images per class | 0.918 | test |
> | Always answering the largest class | 0.336 | test |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 15.0 min · peak 665 MiB of GPU memory allocated. Command: `python examples/tiny-ml/compare_transfer.py --data data/beans --out runs/transfer-beans --methods scratch head fine-tune --seeds 0 1 2 3 --final-test`
>
> **Limits.** Real photographs, 128 test pictures, so one picture is 0.008. Four seeds. A seed changes the starting weights and which training pictures are used. Methods share an update count within each size. Counts reconstructed from whole epochs and batches of 16 including partial batches. The publisher's split was used as it is. We do not know whether photographs of one plant are in more than one part. The graphics card and the processor were shared with other programs, so times are not benchmarks.

With five labeled leaves per class, borrowing is clearly ahead. With 20 per class, the frozen network does as well (0.799) as the small one with 80 (0.799). That is what transfer learning buys: labels you do not have to make. With 320 per class the two are level, 0.881 and 0.887, and a network a fifteenth of the size does the job. Fine-tuning has the best average there, and its four runs are spread so widely that one of them only matches the others.

Why does the small network cope with leaves and not with bends? Our guess is that a disease shows as spots and colors, which are small and local. We did not test it. But it is a good habit to ask, before you choose, whether the thing you look for is a detail or a shape.

And back at the metal parts, does the small network learn to see a bend if it gets more pictures?

```bash
python examples/tiny-ml/make_classification_data.py --kind parts --out data/parts-many --train 3200 --val 60 --test 200 --seed 3800
python examples/tiny-ml/compare_transfer.py --data data/parts-many --out runs/transfer-parts \
  --methods scratch head --per-class 50 400 3200 --updates 2000 --final-test
```

> **Run receipt: Metal parts, more and more labels.** Not in this sweep. The frozen ImageNet features are far ahead with 50 pictures per class of the small network with 3,200.
>
> | Measured | Value | On |
> |---|---|---|
> | scratch, 50 images per class | 0.361 | test |
> | scratch, 400 images per class | 0.658 | test |
> | scratch, 3200 images per class | 0.595 | test |
> | head, 50 images per class | 0.971 | test |
> | head, 400 images per class | 0.991 | test |
> | head, 3200 images per class | 0.993 | test |
> | Always answering the largest class | 0.333 | test |
>
> Run 2026-12-24 · x86_64 · 23.0 min. Command: `python examples/tiny-ml/compare_transfer.py --data data/parts-many --out runs/transfer-parts --methods scratch head --per-class 50 400 3200 --updates 2000 --final-test --device cpu`
>
> **Limits.** Drawn pictures, 600 test pictures, three seeds. Methods share an update count within each size. Counts reconstructed from whole epochs and batches of 16 including partial batches. The graphics card and the processor were shared with other programs, so times are not benchmarks.

The small network reaches 0.658 with 400 pictures per class and 0.595 with 3,200. Frozen features reach 0.971 with just 50. Methods at the same size share a budget. Across sizes the trainer rounds to whole epochs and updates even on the last partial batch. So 50, 400 and 3,200 pictures per class took 2,130, 2,025 and 1,800 updates respectively. The largest set got only three passes. Longer training might change the comparison. The leaf runs also varied, from 853 updates at five pictures per class to 780 at 320.

The license of torchvision's code does not cover the weights or the pictures they were trained on. If you sell something, read those terms separately. [M11](#source-m11)

<a id="small-image-datasets-fail-in-recognizable-ways"></a>
## The network that learned the desk

Here is the mistake that costs the most, because every number looks good. Suppose the acceptable parts were photographed on Monday on a blue desk, the bent ones on Tuesday on a green one, and the scratched ones on Wednesday on a red one.

```bash
python examples/tiny-ml/make_classification_data.py --kind parts --out data/parts-desk --train 200 --val 60 --test 100 \
  --seed 1800 --confound-desk
python examples/tiny-ml/repeat.py --out runs/desk --seeds 0 1 2 3 4 --final-data data/parts-desk data/parts \
  -- train_image_classifier.py --data data/parts-desk
```

> **Run receipt: Trained on three desks.** Nearly perfect on validation and test pictures from the same three desks. On other desks it guesses.
>
> | Measured | Value | On |
> |---|---|---|
> | Accuracy | 1.000 | val |
> | Accuracy, same three desks, mean of 5 seeds | 0.987 | test |
> | Accuracy, desks of any color | 0.352 | test |
> | Recall, acceptable, on parts | 0.250 | test |
> | Recall, bent, on parts | 0.384 | test |
> | Recall, scratched, on parts | 0.422 | test |
>
> Run 2026-12-24 · x86_64 · 14.5 min. Command: `python examples/tiny-ml/repeat.py --seeds 0 1 2 3 4 --out runs/desk --final-data data/parts-desk data/parts -- train_image_classifier.py --data data/parts-desk --device cpu`
>
> **What went wrong.** Each class had its own desk color in training, validation and test. The score on its own test set gave no warning at all. A test set that shares the shortcut cannot see it. Test on pictures from a session that was not used for training.
>
> **Limits.** Drawn pictures, 200 per class, five seeds. The confusion is total here. A partial one is harder to notice. The graphics card and the processor were shared with other programs, so times are not benchmarks.

Perfect validation, near-perfect test, and on desks of other colors it guesses. The color of the desk was the easiest thing that told the classes apart, so that is what it learned. It never needed to look at the part. Notice that this network has a *better* score on its own test set than the honest one had. The test pictures came from the same three days.

More pictures from the same days would not help, and neither would turning them about. Photographs of every class on every desk would. And keep one session out of training completely, so that you have something to be surprised by.

<a id="what-data-the-two-image-architectures-need"></a>
## Now your own photographs

Put them in the same three folders, with your own class names, and every command above works on them. Before you do:

- **Write the labeling rule.** How long is a scratch before it counts? What do you do with a part that is bent *and* scratched? If both can be true, you need two yes-or-no outputs and not three classes, as [chapter 3](#task-design) explains
- **Split by part, before copying.** Ten photographs of one bracket go to the same side. [Chapter 4](#build-a-dataset-that-teaches-the-job) shows how far the score lies otherwise
- **Mix the desks.** Every class, in every session, on every background, with every camera
- **Check what the resize destroys.** The small network squeezes a photograph to 96 × 96, and MobileNet cuts out the middle 224. Save one resized picture and look at it. If you cannot see the scratch, neither can the network
- **Add only honest variation.** `--augment` flips and turns the pictures at random. That is fine for a loose metal part and wrong for arrows, letters or left hands. Copies make the training set more varied and no larger: they are not new parts

If one class is rare, read its own recall and not the accuracy. The rest of that story is in [chapter 5](#decide-whether-the-model-actually-improved).

<a id="run-the-saved-image-classifier-on-an-unseen-photograph"></a>
### Use it on one photograph

```bash
python examples/tiny-ml/predict_image_classifier.py runs/classifier data/parts/fresh-scratched.png
```

The run folder remembers the class names, the image size and the scaling, so the photograph is prepared exactly as in training. Keep the folder together: `best.pt` by itself is a list of numbers. The answer always adds up to 1 over your three classes, also for a photograph of a cat. The network has no way to say "none of these" unless you teach it one.

<a id="two-views-one-washer"></a>
## Two photographs buy one object

A washer can look damaged when the light stops catching its rim. Photograph the same washer twice and you have two chances to learn that lighting trick. You still have only one washer. Hold out both views together.

The [companion](https://github.com/MrScripty/training-your-own-models-companion) at `d9abf76` supplies a second comparison in `projects/vision-transfer`. Open the crop sheet before you train.

![Training crops in rows of intact, chipped and scratched washers. All the rims fit inside the crop.](assets/figures/washer-crops.png)

The pictures are generated. A centered 224-pixel crop leaves 112 pixels on either side. A radius of 94 and a center shift of 12 still leave six pixels to spare. Repeat that calculation before you borrow the crop for a larger part.

Try four washers from each of three classes. With two views apiece you have 24 images. A batch of eight takes three updates to finish a pass. Give the learner 48 updates and it sees each picture 16 times. Increase the budget to 32 washers per class and the same 48 updates buy two passes. We are asking what more labels buy at a fixed training budget.

Compare MobileNetV3 [M06](#source-m06), DINOv2 [U35](#source-u35) and a supervised vision transformer, ViT [U36](#source-u36). Use the same objects and batch order within each seed. Fit a small classification head on frozen features, then let the backbone move too. Average the three class F1 scores, then average the two seeds. Count a defective view called intact separately.

From the book download run `python examples/studies/recheck.py vision`. Require an improvement of 0.05 in mean macro F1 with no more missed defects. Check validation before opening the test comparison.

> **Run receipt: Two views of each washer.** Only ViT with four objects per class cleared validation. Its gain shrank on test.
>
> | Measured | Value | On |
> |---|---|---|
> | ViT frozen macro F1 | 0.916 | validation |
> | ViT tuned macro F1 | 1.000 | validation |
> | ViT frozen macro F1 | 0.965 | test |
> | ViT tuned macro F1 | 0.993 | test |
>
> Run 2026-12-26 · NVIDIA GeForce RTX 5090 Laptop GPU. Command: `python examples/studies/recheck.py vision`
>
> **What went wrong.** Updating MobileNet on the larger set collapsed. Both fits passed every defective view as intact. Inspect errors by class before averaging.
>
> **Limits.** These are synthetic views. Two seeds share evaluation objects. All methods received the same number of updates.

| Frozen backbone | Four objects per class, test F1 | 32 objects per class, test F1 |
|---|---:|---:|
| MobileNetV3 | 0.859 | 0.807 |
| DINOv2 | 1.000 | 0.993 |
| ViT | 0.965 | 0.972 |

Keep the frozen ViT head under that rule. A high score for DINOv2 makes it worth trying on new parts. It cannot isolate the effect of how it was pretrained. Several things changed together, including the architecture and the original pictures. To see what happens when the answer must be a written inspection report, try [chapter 35](#which-washer-did-you-see).

To find out why the small network collapsed, change the two switches separately in [chapter 37](#did-the-weights-do-it).

<a id="exercises-image-classifier"></a>
## Try it

1. Train the small network with `--size 48`. Before you run it, say which class will suffer most, and why.
2. Train it with `--augment`. The flips and turns are harmless for this part. Do you expect better accuracy? Write down a number.
3. Three other datasets: recordings with a door knock somewhere in a minute of sound; the table of temperature, vibration, load and age from [chapter 6](#project-turn-four-sensor-readings-into-a-useful-prediction); a year of hourly power use, where the same peak means one thing at 3 in the morning and another at noon. For each, say whether the assumption of a convolution holds along the row, and what you would do where it does not.
4. Predict whether doubling the views per washer will double the number of updates per pass. Keep the batch size and the number of parts fixed.

<a id="checkpoint-image-classifier"></a>
## Checkpoint

You can say what your network assumes, how large a window it looks through, and how large the thing is that it must find. When it fails, you open the confusion matrix before you add layers. And when somebody shows you 99%, you ask on which day the test pictures were taken.

<a id="project-locate-one-object-with-a-box"></a>
# 11  Predict boxes, masks and outlines

"Is there a part in this picture?" is a question you can already answer. The next ones are harder. Where is it? Which pixels belong to it? Where exactly should the knife cut?

They look like three grades of the same question. They are three different outputs, and each one needs different labels, a different loss, and a network that has not thrown away what the answer depends on.

> **Principle.** Decide what the output must say, then check that the network still carries it at the last layer. The target you choose fixes the labels, the loss and the score.
>
> **Use it when** the answer has a place, a shape or an order. **It misleads when** one good number convinces you that a different output would be good too. A box, a mask and an outline can each be excellent while the next one is poor.

<a id="classification-detection-semantic-segmentation-and-instances"></a>
## Five outputs, five contracts

| Output | It says | It cannot say |
|---|---|---|
| Class | What kind of image this is | Where anything is |
| Box | A class and an enclosing rectangle per object | Which pixels inside it are object |
| Semantic mask | A class for every pixel | Where one object ends and its touching neighbor begins |
| Instance masks | A separate mask per object | Hidden parts, unless they were labeled |
| Outline | A closed curve you can measure or cut along | Anything the mask it came from got wrong |

![The same generated picture with three targets: one label, one box, and one mask](assets/vision-output-contracts.png)

*One picture, three targets. These are the labels, not predictions.*

A mask gives you an enclosing box, but several outlines can fit the same box. Give a segmentation model the image and a box prompt to propose a mask, then inspect its edges and correct it before training. See Segment Anything and SAM 3. To count touching parts, consider labeled centers or detections. Choose instance masks when you need each outline. [U23](#source-u23) [U24](#source-u24)

<a id="what-detection-adds-to-classification"></a>
<a id="intersection-over-union"></a>
## How to score a place

A predicted box is almost never exactly right, so "correct" needs a number. **Intersection over union**, or **IoU**, is the area that both boxes cover, divided by the area that at least one of them covers. It is 1 for a perfect match and 0 for no overlap.

By hand: two squares of 2 × 2, the second moved one unit to the right. They share an area of 1 × 2 = 2. Together they cover 4 + 4 − 2 = 6. The IoU is 2/6 = 0.33. Half of each box is right, and the score is a third. IoU is strict, and it is stricter on small objects, where one pixel is a larger share.

To call an object *found*, detection work usually sets a bar such as IoU 0.5. That is a different threshold from the one on the probability. One asks whether the box is good enough, the other whether to report a box at all. A confident box in the wrong place counts twice against you: a false report, and a missed object.

<a id="make-boxes-from-masks-without-changing-the-meaning"></a>
## Turn masks into boxes

The first project finds at most one object, or says that there is none. We draw the pictures ourselves, so every mask is exact:

```bash
python examples/tiny-ml/make_shapes.py --out data/one-object --max-objects 1 \
  --empty-probability 0.2 --train 512 --val 128 --test 256 --seed 51
```

Each picture has a mask of the same size, 255 on the object and 0 elsewhere. The box comes from the first and last object pixel in each direction. For columns 4 to 13 and rows 2 to 5 in an image 20 wide and 10 high, that is:

```text
x: 4 / 20 = 0.2   to  (13 + 1) / 20 = 0.7
y: 2 / 10 = 0.2   to  ( 5 + 1) / 10 = 0.6
```

The `+ 1` matters. The box ends at the far edge of the last pixel, one past its index. This is an **exclusive** maximum, and it makes the width come out as 10 pixels, which is what it is. Dividing by the image size gives fractions that survive a resize.

Not every tool counts this way. Point labels often use pixel centers divided by W − 1, so that the last pixel is exactly 1. Both are sensible. Mixing them shifts your labels by up to a pixel, which no error message will report. The first exercise puts a price on it.

About a fifth of the pictures are empty, with nothing to find. They teach the network to say so. Their box is a row of zeros that the loss must ignore. If you feed the script a mask with several objects, you get one box around all of them. That is a legal rectangle and a different task, so the trainer refuses data whose manifest does not say `"max_objects": 1`.

<a id="why-the-network-retains-a-spatial-grid"></a>
## What the network must keep

The classifier in [chapter 10](#project-classify-your-own-small-image-collection) ended by averaging each feature over the whole image. That was the point: the answer should not depend on the position. Now the position *is* the answer.

So this network keeps a grid. After three stages of filters it pools the feature maps to 4 × 4 cells instead of 1 × 1, and the output layer has separate weights for each cell. It can learn that a strong response in the top left cell means small x and small y. `--grid 1` brings the average back, `--grid 8` keeps more. Everything else stays the same.

The output layer gives five numbers. One says whether an object is there. The other four are squeezed between 0 and 1 and sorted into a lower and an upper corner, so a box can never have a negative width. It can still be in the wrong place.

<a id="two-losses-teach-two-outputs"></a>
## The target chooses the loss

*Is it there?* is a yes or no, so it gets binary cross-entropy, on every picture.

*Where is it?* is four distances, so it gets a loss on distances. **Smooth L1** charges for the size of an error: in proportion to it when the error is large, and by its square when it is small. Large errors, which may be bad labels, then do not dominate, and small ones settle gently instead of jumping about zero. The place where the two parts meet is a setting, and it has to suit your units. Our coordinates run from 0 to 1, and the script switches at 0.1, a tenth of the image. PyTorch's default is 1, which coordinates like these never reach, and then the loss is simply half the squared error.

The box loss counts only on pictures that contain an object. There is no right place for a thing that is not there.

The two are added, with the box part multiplied by 5. That number is a choice, made so that neither part drowns out the other. If yours finds objects and places them badly, raise it. [Chapter 3](#task-design) has the general table from outputs to losses.

<a id="train-save-and-evaluate"></a>
## Train it, and take the grid away

As always, eight images first. If this does not reach an IoU near 1, something is broken, and [chapter 7](#read-and-control-the-training-loop) tells you where to look:

```bash
python examples/tiny-ml/train_detector.py --data data/one-object --out runs/box-eight --overfit 8 --epochs 300
python examples/tiny-ml/train_detector.py --data data/one-object --out runs/box --grid 8
```

Then the comparison, five seeds for each grid, scored once on test pictures at the end:

```bash
python examples/tiny-ml/repeat.py --out runs/one-object --seeds 0 1 2 3 4 --final-data data/one-object \
  --variant grid-1 "--grid 1" --variant grid-4 "--grid 4" --variant grid-8 "--grid 8" \
  -- train_detector.py --data data/one-object
```

> **Run receipt: One object, one box.** Averaged over the whole image, the features still say that there is an object and no longer where. Each finer grid gives better boxes.
>
> | Measured | Value | On |
> |---|---|---|
> | grid-1: Mean box IoU, images with an object | 0.129 | test |
> | grid-1: Recall at IoU 0.5 | 0.053 | test |
> | grid-1: Empty images with a false alarm | 0.008 | test |
> | grid-4: Mean box IoU, images with an object | 0.654 | test |
> | grid-4: Recall at IoU 0.5 | 0.852 | test |
> | grid-4: Empty images with a false alarm | 0.000 | test |
> | grid-8: Mean box IoU, images with an object | 0.707 | test |
> | grid-8: Recall at IoU 0.5 | 0.923 | test |
> | grid-8: Empty images with a false alarm | 0.000 | test |
> | grid-1: Parameters | 23,909 |  |
> | grid-4: Parameters | 28,709 |  |
> | grid-8: Parameters | 44,069 |  |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 13.2 min · peak 97 MiB of GPU memory allocated. Command: `python examples/tiny-ml/repeat.py --out runs/one-object --seeds 0 1 2 3 4 --final-data data/one-object --variant grid-1 "--grid 1" --variant grid-2 "--grid 2" --variant grid-4 "--grid 4" --variant grid-8 "--grid 8" -- train_detector.py --data data/one-object`
>
> **What went wrong.** The network with a grid of 1 trained normally. Its loss fell and it hardly ever raised a false alarm on an empty picture, but almost none of its boxes were in the right place. Look at each part of a combined loss separately. One half can be solved while the other half is impossible.
>
> **Limits.** Drawn blobs with an easy color, one per picture, 512 training pictures, five seeds. A finer grid also means more parameters in the output layer. The two effects were not separated. Checked on a CPU for one seed: the grid-8 training took 75 seconds with 4 threads. The graphics card and the processor were shared with other programs, so times are not benchmarks.

**Grid 1** knows that there is an object and has no idea where. Its false alarms are rare. Its boxes overlap the truth by 0.129 on average, and the same box in the middle of every picture would score 0.153. Nothing is wrong with the filters, the data or the loss. The average threw the answer away in the last step, and no longer training will bring it back.

**Grid 4** finds 0.852 of the objects and **grid 8** finds 0.923. A finer grid costs more weights in the output layer: 44,069 parameters in all, against 23,909. The boxes are still loose. An IoU around 0.7 is easy to spot by eye, as the pictures below show.

<a id="load-on-cpu-and-gpu-with-a-fresh-image"></a>
### Use the box

```bash
python examples/tiny-ml/predict_detector.py runs/box data/one-object/test/images/00001.png \
  --overlay runs/box/overlay.png
```

The network saw a picture shrunk to 96 × 96. The box goes back in the pixels of the picture you passed in, because the script multiplies the fractions by the original width and height. A correct answer in the wrong coordinates is a wrong answer.

<a id="project-predict-a-mask-then-extract-an-outline"></a>
## Which pixels?

<a id="a-tiny-encoder-decoder-with-skip-connections"></a>
### A network that goes down and comes back up

Now the output is as large as the input: one score per pixel. A grid of 8 × 8 will not do.

There is a conflict here. To know that a pixel belongs to an object, the network should look at a wide area, and it gets that by shrinking the image. To know where the object *ends*, it needs the full resolution. `TinyUNet` does both. It halves the picture twice, thinks, and doubles it twice. On the way up it is handed the full-size features from the way down. Those shortcuts are **skip connections**, and the design is a small relative of the U-Net from medical imaging. [M07](#source-m07)

<a id="choose-a-pixel-loss-that-does-not-reward-empty-predictions"></a>
### A loss for pixels

Each pixel is a yes or no, so binary cross-entropy works again. The usual worry is that most pixels are background. In our pictures, answering "background" everywhere is right for 0.873 of all test pixels and finds nothing. Pixel accuracy is therefore a poor score.

The script adds a second term that looks at the object as a whole. **Dice** is twice the overlap divided by the sum of the two areas, and the loss is 1 minus that, computed with probabilities:

```text
Dice = (2 × sum(probability × target) + 1) / (sum(probability) + sum(target) + 1)
```

The + 1 keeps an empty picture from dividing by zero. For a target of 4 pixels and a prediction that covers 3 of them with certainty and nothing else, Dice is (2 × 3 + 1) / (3 + 4 + 1) = 0.875. The thousands of background pixels do not appear in it. [M05](#source-m05)

<a id="keep-image-transformations-and-targets-aligned"></a>
### Move the mask with the picture

The objects have no right way up, so the trainer flips and turns the pictures to get more variety from them. Every such move must be applied to the mask too. We will leave that out on purpose in a moment, to see what the mistake looks like.

If you resize masks, use nearest-neighbor. Smooth interpolation invents labels between the classes, such as a pixel that is 40% part.

<a id="train-the-segmenter"></a>
### Train it, and break it three ways

```bash
python examples/tiny-ml/make_shapes.py --out data/shapes
python examples/tiny-ml/train_segmenter.py --data data/shapes --out runs/segmenter-eight --overfit 8 --epochs 100
python examples/tiny-ml/train_segmenter.py --data data/shapes --out runs/segmenter
```

These pictures hold up to four objects, some with holes. The comparison trains the standard version, one without skip connections, one without Dice, and one where the picture is flipped and the mask is not. Before you read on, order them from best to worst.

```bash
python examples/tiny-ml/repeat.py --out runs/masks --seeds 0 1 2 3 4 --final-data data/shapes \
  --variant standard "" --variant no-skips "--skips off" --variant bce-only "--loss bce" \
  --variant image-only "--augment image-only" -- train_segmenter.py --data data/shapes
```

> **Run receipt: Masks, and three ways to spoil them.** Removing the skip connections barely moves IoU and clearly blurs the exact edge. Turning the pictures without their masks does more damage and raises no error.
>
> | Measured | Value | On |
> |---|---|---|
> | standard: Mean mask IoU, images with an object | 0.989 | test |
> | standard: Boundary F1, exact pixel | 0.939 | test |
> | standard: Boundary F1, within 2 pixels | 1.000 | test |
> | no-skips: Mean mask IoU, images with an object | 0.966 | test |
> | no-skips: Boundary F1, exact pixel | 0.797 | test |
> | no-skips: Boundary F1, within 2 pixels | 0.997 | test |
> | bce-only: Mean mask IoU, images with an object | 0.985 | test |
> | bce-only: Boundary F1, exact pixel | 0.912 | test |
> | bce-only: Boundary F1, within 2 pixels | 1.000 | test |
> | image-only: Mean mask IoU, images with an object | 0.842 | test |
> | image-only: Boundary F1, exact pixel | 0.448 | test |
> | image-only: Boundary F1, within 2 pixels | 0.898 | test |
> | standard: Pixel accuracy | 0.999 | test |
> | standard: Pixel accuracy of answering background everywhere | 0.873 | test |
> | standard: Parameters | 118,273 |  |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 13.0 min · peak 189 MiB of GPU memory allocated. Command: `python examples/tiny-ml/repeat.py --out runs/masks --seeds 0 1 2 3 4 --final-data data/shapes --variant standard "" --variant no-skips "--skips off" --variant bce-only "--loss bce" --variant image-only "--augment image-only" -- train_segmenter.py --data data/shapes`
>
> **What went wrong.** In the image-only runs the random flips and turns were applied to the picture and not to its mask. Training finished without a complaint and the masks still looked roughly right. Draw the training pairs exactly as the network receives them. A broken pair shows in the picture and not in the log.
>
> **Limits.** Drawn blobs with an easy color, 256 training and 64 test pictures, five seeds. Checked on a CPU for one seed: the standard training took about 4 minutes with 4 threads. The graphics card and the processor were shared with other programs, so times are not benchmarks.

Did you put the unpaired one last? Most people do. Fewer expect how *good* it is. It never saw a correct pair unless the random move happened to do nothing, and it still overlaps the truth by 0.842. Blobs near the middle of a picture cover much of the same ground after a flip, and color does the rest. No error, no crash, a respectable score, and a bug that costs you every good edge. If your segmenter is stuck at "not bad", draw ten training pictures with their masks on top, exactly as the network receives them.

**Without skips**, IoU drops from 0.989 to 0.966. You might call that a tie. The exact boundary score drops from 0.939 to 0.797. The network still knows where the object is, and no longer where it ends, which is what the skips were for. Both versions have the same number of parameters.

**Without Dice**, little changes. IoU is 0.985. The exact boundary score is a little lower on average, but the worst of the five standard runs (0.894) lost to the worst of these (0.905). The usual warning is that plain cross-entropy may learn to answer "background" everywhere. On these pictures it does not. The third exercise tries harder.

<a id="a-mask-contains-a-box"></a>
## A mask contains a box

Train the segmenter on the one-object pictures as well, and both models can be asked both questions:

```bash
python examples/tiny-ml/train_segmenter.py --data data/one-object --out runs/one-mask
python examples/tiny-ml/box_or_mask.py --detector runs/box --segmenter runs/one-mask \
  --data data/one-object --out runs/box-or-mask
```

> **Run receipt: A box from a mask, and a mask from a box.** A box drawn around the predicted mask is much better than the box detector's own. A perfect box filled in makes a poor mask.
>
> | Measured | Value | On |
> |---|---|---|
> | Box IoU: the same central box for every picture | 0.153 | test |
> | Box IoU: the detector's own box | 0.702 | test |
> | Box IoU: a box drawn around the segmenter's mask | 0.963 | test |
> | Mask IoU: the segmenter's own mask | 0.992 | test |
> | Mask IoU: the perfect box, filled in | 0.651 | test |
>
> Run 2026-12-24 · x86_64 · 14.3 s. Command: `python examples/tiny-ml/box_or_mask.py --detector runs/one-object/grid-8/seed-0 runs/one-object/grid-8/seed-1 runs/one-object/grid-8/seed-2 --segmenter runs/one-mask/seed-0 runs/one-mask/seed-1 runs/one-mask/seed-2 --data data/one-object --out runs/box-or-mask`
>
> **Limits.** Three trained detectors (grid 8) and three segmenters, scored on the same 207 test pictures that contain an object. The detector sees a picture shrunk to 96 x 96 and the segmenter the full 128 x 128, so the labels are not the only difference. The cost of drawing the labels was not measured. The graphics card and the processor were shared with other programs, so times are not benchmarks.

Draw a box around the predicted mask, and it is far better than the box from the network that was trained on boxes. The segmenter had 16,384 labeled pixels per picture to learn from, and the detector had five numbers. It also worked at full resolution. The other direction is hopeless: fill in the *perfect* box, and as a mask it scores 0.651, because a third of the box is desk.

So if drawing masks is cheap for you, draw masks. If a mask takes a person two minutes and a box five seconds, the comparison is another one: twenty-four boxes against one mask, for the same money. We have not tested that.

![Middle and worst test cases: predicted boxes and outlines in orange over the true ones in white](assets/figures/box-and-mask-predictions.png)

*Orange is the prediction, white is the truth. The rule picked these, not us: the middle and the worst test picture by IoU for the detector on the left and the segmenter on the right.*

<a id="high-iou-is-not-exact-outline-accuracy"></a>
## High IoU is not an exact outline

Take a perfect mask of a 96 × 96 square and move it one pixel to the right:

```bash
python examples/tiny-ml/mask_metrics.py
```

The two squares share 95 columns and cover 97, so the IoU is 95/97 = 0.979. Now look only at the outline, one pixel thick. The top and bottom edges still lie on top of each other, apart from their ends. The left and right edges miss completely. Exactly half of the outline pixels agree: an exact-pixel **boundary F1** of 0.50. Allow a tolerance of one pixel and it is 1.00 again.

Same prediction, three scores: 0.979, 0.50 and 1.00. None of them is wrong. Area grows with the square of an object's size and the outline only in proportion to it, so on large objects IoU hardly notices the edge. If you count fruit, that is fine. If a laser follows the line, it is not, and you need the error in the unit that matters, such as millimeters on the material.

Boundary F1 as computed here is the fraction of predicted outline pixels near the true outline, and the fraction of true outline pixels near the predicted one, combined as in [chapter 5](#decide-whether-the-model-actually-improved). *Near* means within a square of so many pixels. State the tolerance whenever you state the score. A related measure called Boundary IoU was proposed for the same reason and gives different numbers. [M08](#source-m08)

<a id="from-probability-map-to-polygon"></a>
## From a mask to an outline

The network gives a probability per pixel. An outline takes two more steps, and neither involves learning:

```bash
python examples/tiny-ml/predict_segmenter.py runs/segmenter data/shapes/test/images/00001.png --out runs/segmenter/one
python examples/tiny-ml/contours.py runs/segmenter/one/mask.png --out runs/segmenter/one/outline.json --epsilon-px 1
```

First a threshold turns probabilities into a mask. Then `contours.py` walks around the edge of each region and writes the corners, marking which curves are holes. With `--epsilon-px 0` it keeps every corner, and the enclosed area equals the pixel count exactly, which is a good check on any tool of this kind. A larger value drops corners that lie within that many pixels of a straight line. It makes the outline simpler, and it moves it.

The tempting extra steps here are the dangerous ones. "Fill all holes" is wrong for an object that has a hole. "Keep only the largest region" is wrong when there are two objects. The threshold, a minimum size and any clean-up are settings like the learning rate: choose them on validation pictures.

<a id="what-a-segmentation-architecture-needs-from-its-labels"></a>
<a id="your-own-pictures"></a>
## Your own pictures

Put them in the same layout and all the scripts here will read them: `train`, `val` and `test`, each with `images/` and `masks/` holding PNG files of the same name, and a `manifest.json` that says `{"max_objects": 1}` if you want boxes. Masks hold only 0 and 255.

The effort is in the labels, and before you draw the hundredth one, write down where the edge *is*. Does the outline include the shadow, the blurred rim, the part hidden behind a finger? Have two people label the same twenty pictures and score one against the other with `mask_metrics.py`. Use agreement as a reference. A model matching one annotator exactly would score 1 against that person. Resolve disputed labels together and report how often people disagreed.

- Split by scene or session, then cut into crops, never the other way round. [Chapter 4](#build-a-dataset-that-teaches-the-job) shows what the wrong order does
- Leave unlabeled pixels out of the loss. Calling them background teaches the network that they are
- Include pictures with nothing in them, and the sizes, holes and touching objects you will meet
- If thin parts get lost, try a higher resolution before a deeper network

<a id="when-a-detector-or-pretrained-segmenter-is-the-right-next-step"></a>
### When to stop building your own

Our detector finds one object. For several objects per picture, start from a pretrained detector or instance segmenter. The torchvision tutorial fine-tunes one on a small dataset. [M10](#source-m10) Three habits from this chapter carry over: look up the box convention (torchvision's detectors take pixels as `[x0, y0, x1, y1]` and reserve label 0 for the background), give empty images a floating-point boxes tensor of shape `(0, 4)` and an empty integer labels tensor of shape `(0,)`, and check which score a published number uses. **Average precision** at IoU 0.5 and the average over stricter bars, which the COCO benchmark uses, are different numbers for the same model. The license of the code does not cover the weights. [M11](#source-m11)

A defect report can name a scratch without showing you where it is. In [chapter 35](#which-washer-did-you-see), swap the pictures to check whether the report used the pixels at all.

<a id="exercises-spatial-outputs"></a>
## Try it

1. An object fills columns 20 to 39 of a picture 128 pixels wide. Write its left and right edge as fractions, once with exclusive edges and once with pixel centers divided by W − 1. Your trainer expects the first and receives the second. How much of the object's width does the label still cover? Do it again for an object 4 pixels wide.
2. Train the detector with `--grid 2`. Before you run it, place its validation IoU between the results for grids 1 and 4 in the table above. Then say what a 32 × 32 grid would cost: the output layer needs 64 × cells × 5 weights.
3. Make a dataset of small objects with `make_shapes.py --scale 0.3 --max-objects 2 --out data/rare` and train the segmenter on it twice, with `--loss bce` and with the default. Which one do you expect to lose more objects?
4. A different kind of data. You have an hour of audio and want to know *when* a doorbell rings. Describe the three outputs that correspond to class, box and mask. For each, name the label a person would have to make, the loss, and what the network must not average away.

<a id="check-what-succeeded-and-what-remains-untested"></a>
<a id="understand-the-segmentation-controls-and-artifacts"></a>
<a id="checkpoint-spatial-outputs"></a>
## Checkpoint

Given a wish such as "find the scratches", you ask which output it needs, what labels that takes, and whether the last layer of the network still knows where things are. You can say why a mask with an IoU of 0.98 may be useless to somebody holding a knife.

<a id="how-a-language-model-becomes-a-prediction-machine"></a>
# 12  How a sequence model becomes a prediction machine

Your earlier models took inputs of a fixed shape: four sensor readings, one image. Text has no fixed shape. The word that settles the meaning of a sentence may sit one place back or a hundred. If you give every position its own weights, "lamp" learned at position 3 is unknown at position 4.

You want a model that accepts a sequence of any length up to a limit, uses the same learned rules at every position, and still knows what came before what. This chapter builds one, part by part, with numbers small enough to check on paper. [Chapter 13](#train-a-miniature-language-model-from-random-weights) trains it.

> **Principle.** A sequence model repeats two moves. Each position gathers information from the positions it is allowed to see, then works on what it gathered. The same weights do this at every position.
>
> **Use it when** the meaning of one item depends on other items: words, notes, sensor readings over time. **It misleads when** the answer lies outside what a position can see. No amount of training reaches evidence that is not in the input.

A few letters save space from here on. **B** is the number of sequences in a batch, **T** the number of positions in each, **D** the **width** (how many numbers describe one position) and **V** the size of the vocabulary. The model's working state is an array of shape `[B, T, D]`. With B = 2, T = 128 and D = 1024 it holds 262,144 numbers. These temporary numbers are **activations**. The parameters are the learned ones.

<a id="from-text-to-token-identifiers"></a>
<a id="1-tokenization-text-becomes-integer-ids"></a>
## Text becomes integer IDs

A model calculates with numbers, so text is first cut into pieces and each piece is replaced by a whole number. The pieces are **tokens**, the numbers are **token IDs**, and the program that converts between them is the **tokenizer**. A token can be a word, part of a word, punctuation, some whitespace, a single byte, or a special marker. The full set of tokens is the **vocabulary**.

If `parcel` has ID 12 and `lost` has ID 19, a short sentence might become `[5, 12, 8, 19]`. The IDs are labels. Token 19 is not "more" than token 12.

Three consequences matter in practice:

- **Token count is not word count.** Code, rare names and many languages use more tokens per word. Count with the tokenizer you will train with.
- **The tokenizer is part of the model.** Swap it, and every ID points at the wrong meaning. Save it with the weights.
- **The vocabulary has a price**, which you will see in a moment.

The next project uses the simplest tokenizer there is: the bytes of the text, IDs 0 to 255. You can read its input by eye. The price is length. A tokenizer that knows common word pieces packs the same text into far fewer positions.

<a id="the-embedding-table-turns-ids-into-vectors"></a>
<a id="2-embeddings-an-integer-becomes-a-vector"></a>
## An embedding table turns IDs into vectors

An **embedding table** has one row per token and D columns, all of them parameters. Token 34 fetches row 34. The rows start random. Training moves them until they are useful to the calculations that follow.

Single columns rarely have a meaning you could name. What a token "means" is spread over the row, and over what the later layers do with it.

A vocabulary of 32,000 tokens at width 512 needs 16,384,000 parameters before the model has done any thinking. In a small model, the table can be most of the weights. Many models therefore use the same table twice, once to read IDs in and once to score IDs at the output. That is **weight tying**. Qwen3-0.6B does it: V = 151,936 and D = 1024 give one shared table of 155,582,464 values. [J06](#source-j06)

<a id="order-must-be-represented-somehow"></a>
<a id="3-positions-order-must-enter-the-computation"></a>
## Order has to be put in

"The dog chased the cat" and "the cat chased the dog" fetch the same rows. Something has to say which came first.

The simple way is a second learned table with one row per position, added to the token rows. The next project does this. It has a hard limit: a table with 128 rows has nothing to say about position 129.

Many current models use **rotary position embeddings** (RoPE) instead. They turn pairs of numbers inside the attention calculation by an angle that grows with the position. Turning `[1, 0]` by 0 leaves `[1, 0]`; turning it by a quarter circle gives `[0, 1]`. When two turned vectors are compared, the difference between their angles counts, so the comparison depends on how far apart the two positions are. [J07](#source-j07)

A learned table runs out of rows at its indexing limit. With some relative position schemes you can extend context at inference time. Test retrieval at increasing distances before relying on it. [U06](#source-u06)

<a id="attention-lets-a-position-combine-information"></a>
<a id="4-attention-a-token-reads-other-tokens"></a>
## Attention lets a position read other positions

Take the word "it" in a sentence about a parcel. To work on "it", the model needs something from "parcel". **Attention** is how it gets there. Every position produces three vectors, each by multiplying its state by a learned matrix:

- a **query**: what this position is looking for
- a **key**: what this position offers to others that are looking
- a **value**: what it hands over when it is chosen

Those descriptions are a way to think, and nobody programs them in. The matrices are ordinary parameters, and training decides what they look for.

One attention step has four parts. Compare the reader's query with every key, using a dot product. Divide by the square root of the key width. Turn the scores into weights that add up to 1, with softmax. Add up the values, each multiplied by its weight.

<a id="an-attention-step-by-hand"></a>
### One step by hand

Three positions, width 2. Suppose the matrices have produced these vectors:

| Position | Query | Key | Value |
|---|---|---|---|
| 1 | [1, 0] | [1, 0] | [2, 0] |
| 2 | [0, 1] | [0, 1] | [0, 4] |
| 3 | [1, 1] | [1, 1] | [6, 6] |

Calculate the new state of position 2. It may read positions 1 and 2, not 3; the next section says why.

| Step | Source 1 | Source 2 |
|---|---:|---:|
| Query · key | 0×1 + 1×0 = 0 | 0×0 + 1×1 = 1 |
| Divide by √2 | 0 | 0.7071 |
| exp(score) | 1 | 2.0281 |
| Divide by their sum, 3.0281 | 0.3302 | 0.6698 |

The output is 0.3302 × [2, 0] + 0.6698 × [0, 4] = **[0.6605, 2.6790]**. Position 2 kept two thirds of its own value and took one third from position 1.

Check it, and see the other two rows:

```bash
python examples/tiny-transformer/attention_by_hand.py
```

The script does the same steps in numpy, one line each, then compares the result with PyTorch's own attention function. The two agree to about 15 digits.

**Why divide by the square root?** A dot product adds D products, so its typical size grows with √D. The last line of the script shows it: for random vectors of width 256, the dot products spread by about 16, which is √256. Softmax of numbers that far apart gives nearly all the weight to one source and nearly no gradient to the rest. Dividing by √256 brings the spread back to about 1. The original Transformer paper gives the same reason. [F03](#source-f03)

**Attention weights are mixing weights.** They are not the probability that an answer is right, and they do not fully explain why the model said something.

<a id="many-heads"></a>
### Many heads

One set of weights can answer one kind of question. So a layer splits its width into several **heads**, each with its own queries, keys and values, runs them side by side, and joins the results through one more matrix. In the next project, width 128 is split into 4 heads of 32.

Some models give several query heads one shared set of keys and values, which saves memory when generating. [J09](#source-j09) Do not guess head sizes from the width. Qwen3-0.6B has width 1024 and 16 query heads, yet each head is 128 wide, not 64: the queries expand to 2,048 numbers. [J10](#source-j10)

Every position compares itself with every earlier one, so the number of scores grows with T². Good implementations avoid storing them all. They still have to compute them.

<a id="5-masks-who-is-allowed-to-read-whom"></a>
## The mask decides who may read whom

A language model is trained to predict the next token. If a position could look ahead, it would copy the answer. The **causal mask** forbids that: position t reads positions up to and including t.

![A grid of six readers by six sources. Each row may read the present position and those before it; every later cell is blocked.](assets/causal-mask.png)

With four positions, rows as readers and columns as sources:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

A blocked score is set to minus infinity before softmax, so its weight is exactly 0. Functions differ in what they expect from you. Some want numbers to add, some want True for "allowed", some True for "blocked". Read the documentation of the one you call. [F11](#source-f11)

A wrong mask rarely crashes. It gives you a beautiful training loss and a model that cannot write. [Chapter 14](#sequence-training) makes that mistake on purpose and measures it.

Not every sequence model needs a causal mask. If the whole input exists before the model starts, as when you label a finished recording, positions may read in both directions. If you take a pretrained causal model and remove its mask, you have changed the function it learned, so evaluate it and expect to need adaptation. LLM2Vec gives a worked example. [U07](#source-u07)

<a id="6-mlp-transform-features-at-each-position"></a>
<a id="7-normalization-and-residual-connections"></a>
<a id="a-block-gathers-then-works"></a>
## A block gathers, then works

Attention only mixes. The work on the mixture is done by a small network of the kind you met in [chapter 2](#numbers-tensors-parameters-and-learning), usually called the **MLP** or feed-forward network. It widens each position's vector, applies a curve that is not a straight line, and narrows it again. It handles every position separately, with the same weights. Some models multiply two widened copies together so that one acts as a gate for the other. [J11](#source-j11)

Two supports make it possible to stack many blocks:

- **Normalization** rescales each position's vector so its size stays in a steady range. One kind, RMSNorm, divides by the root of the mean square: [3, 4] has √((9 + 16)/2) = 3.54, so it becomes [0.85, 1.13]. [J12](#source-j12)
- A **residual connection** adds a layer's output to its input. The layer learns a correction, and the original passes through untouched. Gradients get a short way back too.

A whole block is two lines:

```text
x = x + attention(normalize(x))
x = x + mlp(normalize(x))
```

A transformer is that block, repeated. The positions of one layer can be computed together. The layers have to wait for each other.

<a id="the-output-head-decides-what-is-predicted"></a>
<a id="8-the-output-head-decide-what-the-vector-means"></a>
<a id="revisit-the-backbone-before-changing-its-output"></a>
## The output head decides what is predicted

Everything so far, from IDs to the last block, is the **backbone**. It ends with one vector per position. The **head** gives those vectors a job.

For a language model, the head multiplies each vector by a D × V matrix and gets V scores, or **logits**: one for every token that could come next. Softmax makes them probabilities.

Another head makes another machine from the same backbone. One vector to three scores is a classifier. A few scores at every position is a tagger. [Chapter 21](#from-a-language-model-to-a-decision-model) builds a head that chooses between options you list at run time. What the model reads and what it predicts are two separate choices.

<a id="next-token-prediction-creates-many-examples"></a>
## One sequence gives many examples

Where do the right answers come from? From the text itself, moved by one place. If the text is `[12, 34, 56, 78]`:

| Position | May read | Must predict |
|---|---|---|
| 1 | 12 | 34 |
| 2 | 12, 34 | 56 |
| 3 | 12, 34, 56 | 78 |

One pass gives three predictions and three losses, and nobody labeled anything. The causal mask is what makes this honest: position 1 is in the same calculation as the token it must predict, and cannot see it.

The loss at a position is the negative logarithm of the probability given to the right token, the same cross-entropy you used for classes. Its unit here is **nats** per token. A model that spreads its guess evenly over 256 bytes scores ln 256 = 5.55. A perfect one scores 0, and text that contains real surprises never lets it get there.

This objective rewards likely continuations. It does not reward truth, or doing what you ask. Whether the model does your job has to be measured separately, as the next chapter does.

<a id="training-and-generation-use-different-controls"></a>
## Generating is a loop

In training, all the right tokens are known, so all positions are predicted at once. In use, only the beginning exists. The program predicts one token, appends it, and runs the model again. That loop is **autoregressive generation**.

The loop has controls of its own. None of them changes a weight.

- **Greedy decoding** takes the top score every time.
- **Temperature** divides the logits before softmax. Below 1, the favorites gain. Above 1, the long shots do.
- **Top-k** and **top-p** throw away the unlikely tail before drawing: keep k tokens, or keep the fewest tokens whose probabilities add up to p.

A **KV cache** saves earlier keys and values so a causal generator can reuse them. Full-history storage grows with length. Sliding and chunked layers can stop adding entries at their limits. Estimate training memory separately. [U08](#source-u08)

<a id="base-models-and-instruction-models"></a>
## Base models and instruction models

A model trained only to continue text is a **base model**. Ask it a question, and it may answer with more questions, because that is how lists of questions go on. An **instruction model** has had further training on examples of requests and replies.

Instruction models expect a format: markers for who is speaking and where a turn ends. That format is part of the model, like the tokenizer. A home-made layout that looks clear to you may be noise to it. [Chapter 17](#teach-a-small-language-model-one-useful-behavior) shows how to use the official one.

<a id="a-useful-architecture-reading-checklist"></a>
## Read a model with this list

You can now read most of a model's configuration file. Look for the vocabulary size, the width, the number of blocks, the number and size of the heads, the kind of positions, the longest context it was trained for, and the head. For each, ask what would change if it doubled. [Chapter 16](#choose-a-model-by-its-actual-structure-and-files) does this with a real model, and [chapter 15](#the-real-memory-and-compute-budget) turns the answers into bytes.

<a id="exercises-6"></a>
## Try it

1. In the worked example, change the query of position 3 to [0, 0]. Predict its attention weights and output before you edit `attention_by_hand.py` and run it. What does a query of zeros ask for?
2. A window holds the five tokens `the red lamp is on`, and the token after it is a full stop. Write down every prediction the model makes and what each may read. If position 2 could read position 3, what would happen to the loss, and what would happen when you generate?
3. Count the embedding parameters for 256 tokens at width 128, and for 50,000 tokens at the same width. Which model would you rather train on a hundred pages of text, and why?
4. You have hourly temperatures and want to predict the next hour. There is no vocabulary. What replaces the embedding table, the head and the loss? Which parts stay as they are? Now you want to fill a gap in the middle of an old recording instead. What changes?

<a id="sequence-models-checkpoint"></a>
## Checkpoint

You can follow one token from ID to vector, through a block, to a next-token score. You can calculate one attention output by hand, and say what the causal mask prevents.

<a id="train-a-miniature-language-model-from-random-weights"></a>
# 13  Project: train a miniature language model from random weights

You are going to train a transformer that starts with random numbers and ends up writing, and answering questions about, a small world of lamps, clocks and rooms.

The training will go well either way. The loss will fall from 5.6 to about 0.2, the text will look right, and in one of the versions the model will be guessing half of its answers. The loss will not tell you which version. This chapter is about finding out.

> **Principle.** A model can only use what is inside its input. Measure the distance from the evidence to the answer, and make the input longer than that, before you train.
>
> **Use it when** an answer depends on something earlier: a fact in a document, a reading an hour ago, an object at the edge of a crop. **It misleads when** you take it as a promise. Evidence inside the window *can* be used. Whether it *is* used, you find out by scoring answers.

<a id="what-this-category-does"></a>
## What a small generative model is good for

A generative language model continues a sequence. That suits jobs whose output varies in length and wording: drafting a message, filling in a structured record, proposing a call to a tool that another program checks. If the output is one label from a short list, train a classifier. It is smaller and easier to score.

The model here has about 850,000 parameters and will know nothing except its little world. That is its advantage. When it fails, you can find the reason.

<a id="first-generate-the-raw-material"></a>
## Generate the raw material

```bash
python examples/tiny-transformer/make_data.py --output data/tiny-text
```

Open `train.txt`. Every record looks like this, with values drawn at random:

```text
Record item0042: the blue lamp is in the office. Its switch is on.
Question: Where is item0042? Answer: the office.
Question: What color is item0042? Answer: blue.
```

There are 800 records for training, 200 for validation, 200 for testing. An item number never appears in two splits, so on validation the model cannot have memorized "item0042 is in the office". It has to read the record.

There are five colors, four objects, four rooms. That is tiny: 133,000 bytes of training text. It is enough to teach one relationship and to check it.

<a id="why-this-architecture-needs-this-kind-of-data"></a>
<a id="count-the-distance-first"></a>
## Count the distance first

The model reads bytes and predicts the next byte. It sees a fixed number of bytes back, its **context**. Here is that record with the distances marked, from the first letter of the evidence to the place where the model must write the answer.

![The three lines of one record drawn as a strip of bytes. From the color word to the color answer it is 137 bytes; from the room to the room answer 67. A window of 128 bytes ending at the color answer starts after the color word. A window of 192 bytes covers it.](assets/figures/context-window.svg)

Over all combinations of colors, objects and rooms:

| Question | Distance from evidence to answer |
|---|---:|
| Where is it? | 65 to 69 bytes |
| What color is it? | 131 to 142 bytes |

A context of 128 sounds generous. When this model has to name a color, its window begins after the color word. In the shortest records, the word's last letter is 129 bytes back. **It misses by one byte.**

The first edition of this book used 128, warned in general that a context can be too short, and did not notice that its own model could not answer half of its questions. Nobody saw it, because the loss looked fine.

<a id="why-the-loss-looks-fine"></a>
### Why the loss looks fine

Five equally likely colors cost ln 5 = 1.61 nats for the whole word. Blue and black share an initial, so the first letter costs about 1.33 nats and later letters settle the remaining 0.28. Reading the record could save that cost once in about 166 bytes. The average saving per byte is

```text
1.61 / 166 ≈ 0.01 nats per byte
```

A perfect reader and a uniform guesser differ only in the second decimal place of loss, yet the guesser gets just one color in five right on average.

So the project scores what you want: **whole answers, exactly right, about items it has never seen.**

<a id="install-only-the-small-project-environment"></a>
<a id="run-a-smoke-test-on-the-cpu"></a>
## Test the machinery on the CPU

The project needs PyTorch, installed as in [Set up a workspace you can trust](#your-computer-and-the-training-workspace), and downloads nothing. First the tests, then a run that is far too small to be useful:

```bash
python -m unittest discover -s examples/tiny-transformer

python examples/tiny-transformer/train.py \
  --data data/tiny-text --output runs/byte-smoke \
  --steps 20 --warmup 2 --eval-every 10 \
  --width 32 --layers 2 --context 32 --batch-size 2
```

The tests check, among other things, that later bytes cannot influence earlier scores, and that a run stopped halfway and resumed ends with exactly the same weights as one that was never stopped. From the small run, expect a finite loss and a `checkpoint.pt`. Do not expect sense.

<a id="understand-the-model-one-piece-at-a-time"></a>
## The model

`model.py` is the machine of [chapter 12](#how-a-language-model-becomes-a-prediction-machine) in under 100 lines. Match them up as you read:

- 256 byte values, each with a row of 128 numbers. The same table scores the output.
- One learned row for each position in the window. This is why the context is part of the model's shape, and why you cannot make it longer after training.
- Four blocks: causal attention with 4 heads, then an MLP four times as wide.
- Normalization, and 256 scores at every position.

It is a teaching model. Current large models differ in the tokenizer, positions, normalization and attention layout.

Training takes random windows from the text. A window may start in the middle of a record. For one continuous stream that is fine; [chapter 14](#sequence-training) deals with documents that must be kept apart.

<a id="move-the-same-pipeline-to-the-gpu"></a>
## Run the experiment

Across five contexts and three seeds each, we hold updates and target bytes per update (3,840) fixed. The number of windows, learned position table and validation reset points change too. For a closer loss comparison, score identical target positions with each context ending just before the target.

```bash
python examples/tiny-transformer/context_experiment.py \
  --output runs/context --device cuda
```

This trains 15 models. On a CPU, start with `--contexts 128 192 --seeds 1` and let it run while you do something else.

**Predict first.** From the distances above: at which of the lengths 48, 96, 128, 160 and 192 will the model learn rooms? At which will it learn colors? What does a pure guess score?

> **Run receipt: The same model at five context lengths.** Color answers stayed at guessing level for every context that could not reach the evidence, 128 bytes included, and were learned at 160 and 192; the loss gave no sign of the difference.
>
> | Measured | Value | On |
> |---|---|---|
> | Exact room answers, context 48 | 26.8% | validation |
> | Exact color answers, context 48 | 19.0% | validation |
> | Loss, context 48 | 0.279 nats per byte | validation |
> | Exact room answers, context 96 | 100.0% | validation |
> | Exact color answers, context 96 | 19.2% | validation |
> | Loss, context 96 | 0.209 nats per byte | validation |
> | Exact room answers, context 128 | 100.0% | validation |
> | Exact color answers, context 128 | 17.7% | validation |
> | Loss, context 128 | 0.183 nats per byte | validation |
> | Exact room answers, context 160 | 100.0% | validation |
> | Exact color answers, context 160 | 99.7% | validation |
> | Loss, context 160 | 0.164 nats per byte | validation |
> | Exact room answers, context 192 | 100.0% | validation |
> | Exact color answers, context 192 | 100.0% | validation |
> | Loss, context 192 | 0.149 nats per byte | validation |
> | Exact room answers, always the commonest | 22.7% | validation |
> | Exact color answers, always the commonest | 18.7% | validation |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 14.5 min · peak 504 MiB of GPU memory allocated. Command: `python examples/tiny-transformer/context_experiment.py --output runs/context --device cuda`
>
> **What went wrong.** The first settings used dropout 0.1 and half the learning rate. After the same 3,000 updates, context 160 still guessed colors in all three seeds (19% to 21%), and context 192 gave 63%, 81% and 100%. Evidence inside the window can be used; it is not used automatically. Score the answers before you decide that a run is finished.
>
> **Limits.** Three seeds per length, one synthetic text; validation split. Every run had 3,000 updates of 3,840 bytes. A longer context also means fewer, longer windows per update and a slightly larger position table. The learning rate and dropout were chosen on this same validation split, using contexts 160 and 192. Other programs were using the GPU and the CPU, so the time is not a benchmark.

![Exact answers against context length. Room answers are near one quarter at 48 bytes and at 100% from 96 bytes. Color answers stay near one fifth up to 128 bytes and jump at 160 and 192.](assets/figures/context-accuracy.svg)

**The pencil was right.** Rooms need 65 to 69 bytes: guessed at 48, learned at 96. Colors need up to 142 bytes: guessed at 128, learned at 160. With a context of 128 the model got 100.0% of the rooms and 17.7% of the colors. Same model, same training, same text.

**The loss never said so.** It improved more from 96 to 128 bytes than from 128 to 160: from 0.209 nats per byte to 0.183 nats per byte and then 0.164 nats per byte. The first step taught the model nothing about colors. The second took it from guessing to knowing. A longer window makes many bytes easier, probably the repeated item numbers most of all, and the colors disappear in that average.

**In reach is not the same as learned.** The box in the receipt tells of our first settings, which left all three models with context 160 guessing. In a window of 160 bytes, a color answer has its evidence in view only when it falls in the last 20 positions or so. Most windows teach nothing about colors. At 192 it is the last 50. Give the evidence some room, and look at the answers before you stop.

<a id="evaluate-the-behavior-you-actually-want"></a>
## Train one model and score it properly

```bash
python examples/tiny-transformer/train.py \
  --data data/tiny-text --output runs/byte --device cuda

python examples/tiny-transformer/score_answers.py runs/byte/checkpoint.pt
```

The defaults are the winning setting: context 192. The second command scores the validation split. Next to the model it prints baselines, because a number needs something to stand beside:

- **Counting.** Count next bytes given zero, one or four previous bytes, then predict from the counts.
- **The commonest answer.** Say the same color every time.

When you have finished making choices, and only then, score the test split once:

```bash
python examples/tiny-transformer/score_answers.py runs/byte/checkpoint.pt \
  --final-test --output runs/byte-test
```

> **Run receipt: Exact answers about unseen items.** The model answered nearly every question about unseen items exactly, far ahead of the baselines, and still ignored the item number when two records came in a row.
>
> | Measured | Value | On |
> |---|---|---|
> | Loss, this model | 0.152 nats per byte | test |
> | Loss, counting: byte frequencies | 3.192 nats per byte | test |
> | Loss, counting: previous byte | 1.479 nats per byte | test |
> | Loss, counting: previous four bytes | 0.570 nats per byte | test |
> | Exact room answers, this model | 100.0% | test |
> | Exact room answers, always the commonest | 24.7% | test |
> | Exact color answers, this model | 99.5% | test |
> | Exact color answers, always the commonest | 21.2% | test |
> | Two records, asked about the first: right | 30.8% | new format |
> | Two records, asked about the first: gave the second one's room | 69.2% | new format |
>
> Run 2026-12-24 · x86_64 · 1.6 min. Command: `python examples/tiny-transformer/score_answers.py runs/byte/checkpoint.pt --final-test --output runs/byte-test`
>
> **What went wrong.** In the training text, every question is about the record just before it. Asked about the older of two records, the model gave the newer one's room in about two thirds of the cases. A perfect score on the usual questions does not show which rule was learned. Test a case where the shortcut and the rule disagree.
>
> **Limits.** One seed, one synthetic text. A few lines of ordinary code would answer these questions perfectly. The two-record questions are a format the model never trained on. Test split, scored once. The time is for scoring on a CPU; training took under a minute on the GPU.

We skip the first two records for context. That leaves 396 questions per 200-record split, 198 of each kind. The model answered 100.0% of the room questions and 99.5% of the color questions about items it had never seen. The counting baselines show how much of the loss is mere spelling: four bytes of memory already bring it down to 0.570 nats per byte.

<a id="did-it-learn-the-rule-you-meant"></a>
### Did it learn the rule you meant?

Look at the last two rows. They come from a test the training text never contained: two records in a row, then a question about the *first* one. Of 200 draws, 156 had different rooms and entered this probe.

In 69.2% of the cases the model gave the room of the second. In training, the right record was always the nearest one. "Copy the nearest room" and "find the item, then copy its room" gave the same answers, and nothing told the model which one you meant.

This is a **shortcut**. It is not a bug in the training. The data allowed two rules, and the scores you had looked at could not tell them apart. To find a shortcut, write a few cases where it gives the wrong answer.

And keep the whole thing in proportion. Ten lines of ordinary code would answer these questions perfectly. The transformer is here so that you could watch it learn, not because the job needs one.

<a id="every-training-control-in-this-project"></a>
## The controls

`python examples/tiny-transformer/train.py --help` lists them all. The ones that shape this model:

| Option | What it sets |
|---|---|
| `--context` | Bytes the model can see. Also the size of its position table. |
| `--width`, `--layers`, `--heads` | Numbers per position, blocks, attention heads. Width must be divisible by heads. |
| `--batch-size`, `--accumulation` | Windows per microbatch, microbatches per update. |
| `--steps`, `--warmup`, `--learning-rate` | Updates, updates spent speeding up, top speed. After the warm-up the rate falls along a curve to a tenth. |
| `--dropout`, `--weight-decay` | Two ways to discourage memorizing. |
| `--bf16` | Calculate in BF16. The stored weights stay FP32. Worth trying on larger models. |

[Chapter 7](#read-and-control-the-training-loop) explains what the optimizer settings do. These values work for this model. They are not a recipe for fine-tuning a pretrained one.

Each evaluation adds one line to `metrics.jsonl`: `step`, `time`, both losses, the learning rate and a few more, all plain numbers. Any plotting tool can read it.

<a id="inference-on-the-cpu-and-gpu"></a>
## Let it write

```bash
python examples/tiny-transformer/use_model.py runs/byte/checkpoint.pt \
  --prompt "Record item9999: the red lamp is in the hall."
```

The same file works with `--device cuda`. Add `--temperature 0.8` for variety. The two devices round differently in the last digits, so with a temperature the same seed can give different text on each.

This program calculates the whole window again for every byte. That is simple and slow. Real servers use a KV cache.

<a id="checkpoint-recovery-and-limits"></a>
## Stop and resume

`checkpoint.pt` holds more than weights: the optimizer state, the update number, and the state of the random number generators. All of them are needed to continue as if nothing had happened. To resume, repeat the original command and add `--resume runs/byte/checkpoint.pt`. The script refuses if the data or a setting that matters has changed.

"More updates" is not a resume. The learning rate follows a curve over the planned number of updates, so a longer plan is a new run. Exact continuation also needs the same PyTorch version and hardware. [Chapter 9](#make-a-run-reproducible-and-recoverable) has more on this, and on loading only files you trust.

<a id="exercises-5"></a>
## Try it

1. In `make_data.py`, swap the two questions, so that the color is asked first. Work out both distances. Then predict which answers a context of 128 gets right, and train it to check.
2. Two training runs show each model the same number of bytes. The first uses twice the width. The second uses the normal width and half the batch size, and so makes twice as many updates. Predict which one learns colors sooner, and compare exact answers, time and memory.
3. You predict tomorrow's river level from the last 48 hourly readings. Rain in the mountains takes three days to arrive. What will your loss look like, what will the model get wrong, and what would you change: the model, the training time, or the input?
4. In `make_data.py`, put two records before each room question. Ask about either item equally often in the same format. Work out the distance and choose a context. Predict the two-record probe score and test both distances separately.

After that, try a small collection of text you wrote or may use. Split it by document. Before you train, write down one question that a reader of the text could answer, and the distance from its evidence to its answer.

<a id="mini-language-model-checkpoint"></a>
## Checkpoint

You have trained a language model from nothing. You can say how far back its evidence lies and whether its window reaches it, and you can name the number that proves it answers rather than guesses.

<a id="sequence-training"></a>
# 14  Control what a sequence model learns from

Your model trains on windows of plain text, all the same length, and learns from every byte. Real training data is less tidy. Examples have different lengths. Some of the text is a question you want read but not imitated. Short documents are packed together to save time, and long ones are cut.

Each of those steps can go wrong without an error message. The loss still falls. This chapter makes five such mistakes on purpose, so that you can recognize them by their numbers.

> **Principle.** For every token, two questions have separate answers: *who may read it*, and *is the model graded on predicting it*. The attention mask answers the first. The loss mask answers the second. The loss you see is an average, and it means nothing until you know what was counted.
>
> **Use it when** you prepare sequences for training: chats, documents, event logs, music. **It misleads when** you check the masks by looking at the loss. The worst of these mistakes make the loss better.

<a id="attention-masks-and-loss-masks-solve-different-problems"></a>
## Two masks, two jobs

Here is a tiny training example. Each column is one position. The model reads the top row, and is trained to predict the row under it.

| | | | | | |
|---|---|---|---|---|---|
| Input | `Color?` | `Answer:` | `blue` | `END` | `PAD` |
| Next token | `Answer:` | `blue` | `END` | | |
| May be read by later positions | yes | yes | yes | yes | no |
| Graded | no | **yes** | **yes** | no | no |

An **attention mask** controls reading. The causal mask blocks later positions. A padding mask blocks positions that exist only to make the batch rectangular.

A **loss mask** controls grading. The question "Color?" must be readable, or the model cannot answer it. You do not want to train the model to invent questions, so predicting it earns no loss. Libraries mark ungraded targets with a special value, usually `-100`, which the loss function skips. [F13](#source-f13) It goes in the targets only. It is not a token and must never reach the input.

The two are independent. A batch can have a perfect attention mask while its loss mask grades the user's questions and ignores the replies.

Look at the last graded cell: after `blue`, predict `END`. That is how a model learns to stop.

<a id="run-the-masking-checks"></a>
## Make the mistakes

```bash
python examples/tiny-transformer/masking_checks.py --output runs/masking
```

It uses the text from [chapter 13](#train-a-miniature-language-model-from-random-weights), trains two very small models on your CPU, and prints one line per check. This is what our run gave:

> **Run receipt: Five masking and counting mistakes, made on purpose.** The model that could see the future had the lower logged loss and was far worse at real prediction; each of the other mistakes also ran without an error.
>
> | Measured | Value | On |
> |---|---|---|
> | causal: change in earlier scores after editing later bytes | 0.000 |  |
> | causal: logged loss | 0.256 nats per byte | validation |
> | causal: loss when the future does not exist yet | 0.254 nats per byte | validation |
> | leaky: change in earlier scores after editing later bytes | 11.079 |  |
> | leaky: logged loss | 0.115 nats per byte | validation |
> | leaky: loss when the future does not exist yet | 1.998 nats per byte | validation |
> | gradient error, averaging two microbatch means | 29.1% |  |
> | gradient error, dividing by the shared token count | 0.0% |  |
> | packed document, causal mask only: largest score change | 14.261 |  |
> | packed document, document mask: largest score change | 7.284 |  |
> | packed document, document mask and positions: largest score change | 0.000 |  |
> | end tokens still supervised, mask by equality | 0 |  |
> | end tokens still supervised, mask by length | 3 |  |
> | loss of a batch with no supervised target | nan |  |
> | records cut to 128 bytes, cut the end: color answer kept | 0.0% | train |
> | records cut to 128 bytes, cut the end: color evidence kept | 100.0% | train |
> | records cut to 128 bytes, cut the start: color answer kept | 100.0% | train |
> | records cut to 128 bytes, cut the start: color evidence kept | 0.0% | train |
>
> Run 2026-12-24 · x86_64 · 62.6 s. Command: `python examples/tiny-transformer/masking_checks.py --output runs/masking`
>
> **What went wrong.** In a first version the two small models trained for 400 updates instead of 800. At that point the leaky model's logged loss was still the higher one, 0.39 against 0.26, so the logs gave no hint of a leak. Do not wait for a suspiciously good loss. Edit a late token and see whether earlier scores move: that works before any training.
>
> **Limits.** One seed, two very small models, one kind of text. The sizes of the score changes belong to these models; zero or not zero is the point. No model was trained on wrongly packed or wrongly averaged batches, so the damage to a finished model was not measured.

Each section below explains some of those rows.

<a id="a-leaked-future-token"></a>
## A leaked future token

The script trains the same model twice. The second time, its attention mask allows everything, so each position except the last can see the token it is asked to predict.

The logged loss of the leaky model is 0.115 nats per byte. The honest one has 0.256 nats per byte. If you choose by that number, you choose the broken model.

Then the script asks both to predict the next byte at every eighth prefix length when the text really ends there, as it does in use. The honest model scores 0.254 nats per byte, about what it did before. The leaky one falls to 1.998 nats per byte. A blind guess among 256 bytes scores 5.55.

The result fits copying from the right. Logged loss averages all positions. To isolate the effect of hiding the suffix, compare both scores at the same sampled positions.

Change later token IDs and compare earlier scores. With the causal mask the change was 0.000, without it 11.079. For a causal regression test disable dropout, including functional attention dropout. In evaluation mode repeat the unchanged input first. Set and record a tolerance for that backend and precision before editing. [U10](#source-u10)

The same leak appears wherever a sequence has a direction: a forecast with a feature computed from the whole day, a heart signal smoothed over future samples.

<a id="the-count-behind-the-average"></a>
## The count behind the average

The training loss is an average over graded tokens. So the denominator is the number of *graded tokens*, and as soon as lengths differ, the number of examples is no substitute.

Two microbatches, accumulated into one update:

| | Graded tokens | Mean loss | Summed loss |
|---|---:|---:|---:|
| First | 100 | 2.0 | 200 |
| Second | 1,000 | 1.0 | 1,000 |
| **Average of the two means** | | **1.50** | |
| **Total loss / total tokens** | 1,100 | **1.09** | 1,200 |

Averaging the means gives each microbatch the same say, so a token in the short one counts ten times as much as a token in the long one. Often the short batch holds the short answers, and the model is quietly trained to care most about those.

The fix is to divide every summed loss by the count of the *whole* update:

```python
total = sum(count_graded(batch) for batch in microbatches)
if total == 0:
    raise ValueError("no graded tokens")
for batch in microbatches:
    (summed_loss(batch) / total).backward()
optimizer.step()
```

The script compares both with a single big batch of the same 1,100 bytes. Averaging the means gave a gradient that was off by 29.1% of its length. With the shared count, the error was 0.0%.

You may want equal weight per example rather than per token. That is a fair choice for some jobs. Make it on purpose, and write down which average your loss is. The trainer of [chapter 13](#train-a-miniature-language-model-from-random-weights) divides by the number of microbatches, and gets away with it because every window has the same number of targets.

Two more things the count tells you:

- **Zero is possible.** With all targets ignored the mean loss was `nan`. That scalar alone tells you neither the gradient nor the new weights. Skip both optimizer and schedule for an empty update. An empty microbatch can contribute zero summed loss to a valid update. [U11](#source-u11)
- **Speed needs a unit.** "Tokens per second" may count padding, questions, or only graded tokens. Log graded tokens and total positions separately.

<a id="padding-with-the-end-token"></a>
## Padding with the end token

Many tokenizers have no padding token, so people pad with the end token. Then this line looks reasonable:

```python
targets[targets == end_id] = -100      # wrong
```

It removes the padding from the loss. It also removes the one real end token after each answer. In a batch of three answers, 0 end tokens were still graded. With a mask built from the true lengths, there were 3.

Masking real stops removes their supervision. Check whether generation actually runs on. Build masks from lengths.

<a id="packing-and-truncation-are-modeling-decisions"></a>
## Packing

Padding wastes work. If answers are 30 tokens and the window is 512, most of the batch is empty. **Packing** puts several short examples into one window.

Now a token in the second document can look back into the first. You must decide whether that is acceptable. For the plain text stream of the last project it was: the model learns to continue a stream. For independent examples it is not, because it trains on neighbors that will not be there in use. They might even give away the answer.

Separate documents need two changes:

- **The attention mask becomes a row of triangles.** A position reads earlier positions *of its own document* only.
- **The positions start again at 0** for each document.

For a document of 3 tokens followed by one of 2:

```text
        may read            position
A1   1 0 0 | 0 0               0
A2   1 1 0 | 0 0               1
A3   1 1 1 | 0 0               2
     -------------
B1   0 0 0 | 1 0               0
B2   0 0 0 | 1 1               1
```

There is an exact test: a packed document must get the same scores as it does alone. The script packs two pieces of text and compares the second with itself unpacked. The largest change in any score:

| What was done | Largest change |
|---|---:|
| Causal mask only | 14.261 |
| Document mask, positions run on | 7.284 |
| Document mask, positions restart | 0.000 |

The middle row is the one people miss. The mask is right, and the model still sees a document that begins at position 64. The last row is rounding error.

On supported hardware, PyTorch variable-length attention accepts cumulative sequence boundaries. That can save building the square mask. Still test causality, positions and which targets are graded at each join. [U12](#source-u12)

With rotary positions the middle row would look better, because attention then depends on the distance between two positions, which stays the same. Test your own model and find out. Also check the join: the last token of one document must not be graded on predicting the first token of the next.

<a id="cutting-long-examples"></a>
## Cutting long examples

A length limit has to drop something. Which end you cut decides which mistake you make. The script cuts every record of the household text to 128 bytes and looks at the color question at its end:

| Keep | Color answer still there | Color in the record still there |
|---|---:|---:|
| The first 128 bytes | 0.0% | 100.0% |
| The last 128 bytes | 100.0% | 0.0% |

Cutting the end can remove every target. Cutting the start can leave the answer without its evidence. Check accuracy and confidence separately before drawing conclusions about guessing. See [chapter 13](#train-a-miniature-language-model-from-random-weights).

So count before you train. How many examples exceed the limit? How many graded tokens survive? In how many is the evidence gone? Then drop the examples, split them where it makes sense, or pay for a longer window with the arithmetic of [chapter 15](#the-real-memory-and-compute-budget).

<a id="inspect-one-batch"></a>
## Read one batch before every new run

Take one batch, after all the processing, and print for each position: the decoded token, its position number, its document number, and whether it is graded. Then check:

1. The graded text, decoded by itself, is what you want the model to produce, including the end token.
2. No row has zero graded tokens.
3. Changing a late token leaves earlier scores alone.
4. A packed document scores the same as it does alone.
5. The number you divide by is the number of graded tokens in the whole update.

It takes ten minutes, and it is the cheapest debugging in this book.

<a id="sequence-training-exercises"></a>
## Try it

1. Three microbatches have 10, 10 and 980 graded tokens and mean losses 4.0, 4.0 and 1.0. Calculate the average of the means and the average over tokens. Which one would worry you more on a loss curve, and which describes the batch?
2. In `packing_errors`, compare the leading document. Set `alone = model(first[None])[0]` and `tail = slice(0, len(first))`. Predict all three numbers first. Swapping arguments alone still tests the trailing document.
3. You train on weekly records from many machines: temperature every minute, with a repair marked now and then. You want to predict a failure in the next hour. What is a "document"? What is graded? Name one feature that would leak the future.
4. A trainer divides by the number of *positions* in the update, ungraded ones included. The gradient still points in the right direction. So what is different, and when would it matter?

<a id="sequence-training-checkpoint"></a>
## Checkpoint

For any position in your batch you can say who may read it, whether it is graded, and what the loss is divided by. You have one test that catches a leaked future, and one that catches a leaking neighbor.

<a id="the-real-memory-and-compute-budget"></a>
# 15  The real memory and compute budget

You have a model you can run, and you want to know whether you can train it. The size of the download will not tell you. A model that answers questions in 2 GB can need 16 GB before it trains on its first word, and then run out of memory because you made the sentences longer.

Estimate two parts of the update with a pencil. Then measure a complete step to find the peak.

> **Principle.** Count all stored weights, including frozen ones. Add gradients and optimizer state for trainable parameters. Activations follow the *shape of the batch*: how many examples, how long, how wide, how deep. Fix the pile that is too big; shrinking the other one does nothing.
>
> **Use it when** you choose a model, a batch or a context length, or when a run dies with "out of memory". **It misleads when** you forget the third pile: temporary buffers, which belong to the code you happen to be running. Count first, then measure.

<a id="begin-with-quantities-rather-than-model-names"></a>
## Begin with bytes

A parameter is one stored number. What it costs depends on the format:

| Format | Bytes per number | One billion parameters |
|---|---:|---:|
| FP32 | 4 | 4 GB |
| FP16 or BF16 | 2 | 2 GB |
| 8-bit | about 1 | about 1 GB |
| 4-bit | about 0.5 | about 0.5 GB |

The last two rows are "about" because quantized formats also store scales, and usually leave some layers in a larger format.

Two units look alike. 1 GB is 1,000,000,000 bytes. 1 GiB is 2³⁰ = 1,073,741,824 bytes. So 4 GB is 3.73 GiB. Tools mix the names. In this book GB, MB and GiB, MiB mean exactly what they say.

<a id="full-training-needs-more-than-weights"></a>
<a id="count-memory-before-you-spend-time"></a>
## What training stores for every parameter

Running a model needs its weights. Training it with AdamW needs, for each trainable parameter:

- the **weight** itself
- its **gradient**
- two running averages that AdamW keeps, the **optimizer state**

In FP32 that is 4 + 4 + 8 = **16 bytes per trainable parameter**. One billion parameters: 16 GB, four times the size of the weights.

| Trainable parameters | Weights, FP32 | Weights, gradients and Adam state |
|---|---:|---:|
| 10 million | 0.04 GB | 0.16 GB |
| 100 million | 0.4 GB | 1.6 GB |
| 500 million | 2 GB | 8 GB |
| 1 billion | 4 GB | 16 GB |
| 3 billion | 12 GB | 48 GB |

![Bars of weights, gradients and Adam state for models from 100 million to 3 billion parameters, with a dashed line at 24 GB. The 3 billion bar is far above the line.](assets/memory-states.png)

This table explains most of the choices in this book. Half a billion need 8 GB of state in this recipe and one billion need 16 GB. On a 24 GB card the batch and work buffers still have to fit. Three billion do not fit this way, and a shorter context cannot help: the 48 GB are there before the first token arrives.

"Mixed precision" is not one number. Three common arrangements:

| What is stored | Bytes per trainable parameter |
|---|---:|
| BF16 weights and gradients, FP32 Adam state | 2 + 2 + 8 = 12 |
| FP32 weights and gradients, FP32 Adam state; only the calculations use BF16 | 4 + 4 + 8 = 16 |
| BF16 weights, FP32 gradients, an FP32 master copy, FP32 Adam state | 2 + 4 + 4 + 8 = 18 |

The 18 is often quoted as if it held for all mixed-precision training. It describes one recipe. [F04](#source-f04) In PyTorch, autocast changes the format of calculations and leaves the stored weights alone, which is the 16-byte row. [L17](#source-l17) To know your own number, print the `dtype` of one weight, its gradient, and its optimizer state.

`memory_budget.py` does the sums:

```bash
python examples/shared/memory_budget.py --parameters 1000000000
```

<a id="what-changes-when-most-parameters-are-frozen"></a>
### Frozen weights cost less

A **frozen** weight is used and never changed. It needs no gradient and no optimizer state, only its own 4 bytes, or 2, or half a byte if it is quantized.

Take one billion frozen BF16 weights and ten million trainable FP32 ones: 2 GB + 0.16 GB. The state fell from 16 GB to about 2.2.

The other pile hardly noticed. The batch still runs through the whole model, and to reach a trainable weight in an early layer, gradients still pass through the frozen layers above it. So a run that trains very little can still run out of memory, because of a long batch. [Chapter 17](#teach-a-small-language-model-one-useful-behavior) builds a method on this.

If only the last layer trains, there is a bigger saving: run the frozen part once over your data, store its outputs, and train on those. That works for as long as the frozen part, and everything done to its input, stays exactly the same.

<a id="the-largest-memory-knobs-are-often-ordinary-ones"></a>
<a id="sequence-length-can-dominate-the-surprise"></a>
## What the batch stores

To calculate gradients, the backward pass needs many of the numbers the forward pass produced. PyTorch keeps them until they have been used. You can count them by reading the model's code.

Take the transformer block from [chapter 12](#how-a-language-model-becomes-a-prediction-machine). Count in units of "one number per position per unit of width":

| Kept for the backward pass | Units |
|---|---:|
| Inputs of the two normalizations | 2 |
| Inputs of the two layers that follow them | 2 |
| Queries, keys, values | 3 |
| Output of attention | 1 |
| Inside the MLP, four times wider: before and after its curve | 8 |
| **Total per block** | **16** |

With batch B, context T, width D and L blocks, the activations in FP32 take about

```text
4 bytes × B × T × (16 × D × L + a little for the input and the scores)
```

Try it on a model of width 512 with 8 blocks. One position costs 4 × 16 × 512 × 8 = 262,144 bytes. One example of 1,024 positions costs 0.27 GB. This model has 25.9 million parameters, so all its training state takes 0.41 GB. **Two examples outweigh the model.** That is the surprise people meet when they make the context longer.

The count follows the shape for every kind of data. Doubling the side of an image makes four times as many positions. Doubling the length of a sound clip doubles its samples.

Two parts can break the simple rule:

- **Attention scores.** A plain implementation stores B × heads × T² numbers per block. PyTorch's attention function avoids it on most hardware, and can fall back to the plain way when a mask or a format is not supported. [F11](#source-f11)
- **Scores over a large vocabulary.** The head produces B × T × V numbers. One sequence of 2,048 tokens with a vocabulary of 151,936 gives 311 million scores, 1.24 GB in FP32, for one tensor. A small model with a large vocabulary can spend more here than in its blocks. For training, try chunked linear cross-entropy to avoid holding all logits. Check for fallback and profile which attention kernel actually ran. [U10](#source-u10) [U13](#source-u13)

<a id="the-peak-is-a-maximum-of-two-moments"></a>
### Estimate two moments in the update

Start with a steady update after Adam has created its state and you have cleared gradients to `None`.

- **As the backward pass begins**, all activations are there and no gradients yet: 12 bytes per parameter plus activations.
- **At the optimizer step**, the activations are gone and the gradients are complete: 16 bytes per parameter.

The worksheet takes the larger endpoint. During backward a large output head can allocate its gradient while most saved tensors are still live. AdamW can also allocate temporary buffers for list operations. Either can put the peak above the estimate. [U14](#source-u14)

Call `optimizer.zero_grad(set_to_none=True)` between updates. A step alone leaves gradients in place. During accumulation, budget for existing gradients alongside the next microbatch. This restores effective batch size without guaranteeing throughput.

<a id="predict-then-measure"></a>
## Predict, then measure

```bash
python examples/shared/memory_budget.py --parameters 25859072 \
  --batch 8 --context 1024 --width 512 --layers 8 --vocab 256

python examples/tiny-transformer/measure_memory.py --output runs/memory
```

The first command predicts a peak of 2.336 GiB, which is 2,392 MiB. The second trains that model for a few updates at seven batch shapes and records the peak of each. It needs a CUDA card, and does everything twice: normally, and with **activation checkpointing**, which keeps only the input of each block and calculates the rest again during the backward pass.

> **Run receipt: Peak memory, predicted and measured.** Counting came close at every shape and was always a little low; recomputing activations cut the largest peak to about a quarter.
>
> | Measured | Value | On |
> |---|---|---|
> | Measured peak, batch 1, context 256 | 433 MiB |  |
> | Measured peak, batch 16, context 256 | 1,405 MiB |  |
> | Measured peak, batch 1, context 1024 | 607 MiB |  |
> | Measured peak, batch 16, context 1024 | 4,628 MiB |  |
> | Measured peak, batch 1, context 256, recomputing | 435 MiB |  |
> | Measured peak, batch 16, context 256, recomputing | 596 MiB |  |
> | Measured peak, batch 1, context 1024, recomputing | 469 MiB |  |
> | Measured peak, batch 16, context 1024, recomputing | 1,236 MiB |  |
> | Prediction too low by, best shape | 3.0% |  |
> | Prediction too low by, worst shape | 15.8% |  |
> | Parameters in the model | 25,859,072 |  |
> | Weights, gradients and Adam states | 395 MiB |  |
> | Measured peak, batch 1, context 256, default AdamW loop | 497 MiB |  |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 16.5 s · peak 4,628 MiB of GPU memory allocated. Command: `python examples/tiny-transformer/measure_memory.py --output runs/memory`
>
> **What went wrong.** The first version of the script had no warm-up and measured the smallest shape first. On an earlier PyTorch version it read 467 MiB. The same forward and backward pass later in that run peaked at 403 MiB, so 64 MiB came from being first and not from the shape. Throw away the first measurement, and repeat a shape before you explain its number.
>
> **Limits.** One architecture, FP32 throughout, no dropout, vocabulary of 256. A separate allocation trace of the smallest shape found one 32 MiB buffer, made by a library during the backward pass, in the part the prediction missed. The larger shapes were not traced. Allocated tensor memory only: the CUDA runtime and memory reserved but unused come on top. Other programs were using the GPU and the CPU, so the time is not a benchmark.

![Peak memory against positions in the batch, on log scales. Measured points lie just above the predicted lines. Without recomputing the line climbs steeply after 4,000 positions; with recomputing it stays low much longer.](assets/figures/memory-prediction.svg)

| Batch × context | Predicted | Measured | Measured, recomputing |
|---|---:|---:|---:|
| 1 × 256 | 395 MiB | 433 MiB | 435 MiB |
| 4 × 1,024 | 1,344 MiB | 1,399 MiB | 596 MiB |
| 8 × 1,024 | 2,392 MiB | 2,472 MiB | 784 MiB |
| 16 × 1,024 | 4,488 MiB | 4,628 MiB | 1,236 MiB |

Predictions fell short by 3.0% to 15.8% of measured allocated tensor memory. A fifth extra on the estimate barely covers the worst miss here. This was one FP32 architecture with 256 symbols and no dropout. Capture a CUDA memory snapshot and compare allocator totals with device memory if your estimate misses. Try checkpointing selected operations before recomputing whole blocks. [U15](#source-u15) [U16](#source-u16)

**Shape is what counts, not batch size.** Four examples of 256 positions and one example of 1,024 needed almost the same memory: 605 MiB and 607 MiB.

**The optimizer's code matters too.** At the smallest batch, PyTorch's default AdamW loop peaked at 497 MiB, against 433 MiB for its `fused` version. The default works on all parameters at once and needs temporary copies to do it, which PyTorch documents. [L16](#source-l16) At a large batch the difference disappears under the activations.

<a id="which-knob-moves-which-pile"></a>
## Which knob moves which pile

| Change | Stored state | Activations | What you pay |
|---|---|---|---|
| Smaller microbatch | same | less | slower, unless you accumulate |
| Shorter context, smaller image | same | less | the model sees less |
| Gradient accumulation | same | less per microbatch | gradients stay in memory between microbatches |
| Activation checkpointing | same | much less | more calculation |
| Freeze parameters | much less | almost the same | less can change |
| Smaller model | less | less | less capacity |
| 8-bit optimizer | less | same | a different update rule; test it |
| BF16 calculations | same | roughly half | less precise arithmetic |
| Lower learning rate | same | same | nothing here: it is not a memory setting |

**Gradient accumulation** adds up the gradients of several microbatches before one update. Two examples at a time, eight times, gives an update based on 16. It cannot help when a single example is already too large, and the adding has a trap of its own: [chapter 14](#sequence-training).

**Activation checkpointing** has nothing to do with saving a checkpoint file. In the run above it cut the largest shape from 4,628 MiB to 1,236 MiB. The price is roughly one extra forward pass. [F05](#source-f05) At the smallest shape it saved nothing, because there the state was the larger pile.

<a id="measure-the-full-update-and-the-worst-example"></a>
## Measure the full update and the worst example

A forward pass that fits proves little. The optimizer state does not exist until the first update. So test these, in this order: two full updates at the largest shape you allow, an evaluation, saving, loading, and the export you plan to use. A data set with short examples and one very long one runs for an hour and then dies on the long one.

PyTorch reports two numbers. **Allocated** is memory in use by tensors. **Reserved** is what PyTorch has taken from the card, including blocks it holds for later. [F06](#source-f06)

```python
torch.cuda.reset_peak_memory_stats()
# several complete updates here
torch.cuda.synchronize()
print(torch.cuda.max_memory_allocated() / 2**20, "MiB allocated at the peak")
print(torch.cuda.max_memory_reserved() / 2**20, "MiB reserved at the peak")
```

Your card has to hold the reserved memory, plus the CUDA runtime, plus your desktop and whatever else is open. `nvidia-smi` shows the total.

`empty_cache()` returns reserved blocks that are not in use. It cannot free a tensor your program still points at. [F07](#source-f07) A common culprit is a list of losses for a plot: each one keeps its whole calculation alive unless you store `loss.item()`.

<a id="compute-can-become-the-more-important-limit"></a>
## Then ask how long it takes

Fitting in memory is the first gate. Time is the second. Measure the speed of a short run, then multiply. At 2,000 tokens per second, 100 million tokens take 50,000 seconds, almost 14 hours, before any evaluation, saving, or restart.

Count **presentations**. Ten million tokens read three times are 30 million presentations. The clock charges for all of them. The model has still seen only ten million different tokens.

For a transformer, a common estimate of the training work is 6 × parameters × tokens, in floating-point operations. Use it to compare plans, not to predict minutes. How to divide a budget between a bigger model and more tokens is a research question with its own literature. [F08](#source-f08) [Chapter 29](#scale-a-working-experiment-toward-one-billion-parameters) returns to it.

<a id="speed-up-the-whole-not-the-part"></a>
### Speed up the whole, not the part

Suppose one update takes 100 ms: 60 ms preparing the batch, 40 ms in the model. You make the model twice as fast. The update now takes 60 + 20 = 80 ms, which is 1.25 times faster, not 2. With an infinitely fast model it would still take 60 ms.

In general, if a part takes a share *f* of the time and becomes *s* times faster, the whole becomes

```text
1 / ((1 − f) + f / s)     times faster
```

This is **Amdahl's law**. Its message: measure the share before you optimize the part.

A real case, from a laboratory that trains small models for fluid simulation. The step that moves a dissolved tracer had a learned version and a standard version, each written as a single GPU program. On its own, the learned one took 3.64 µs and the standard one 7.94 µs: more than twice as fast. The full simulation step took about 3.7 ms. In three repeats, the slow end of the step times (the 95th percentile) for the learned version was 99.2%, 97.1% and 102.0% of the standard one. [L61](#source-l61) [L62](#source-l62)

The formula says it had to be so. 7.94 µs is 0.2% of 3.7 ms. The best possible gain was 0.2%, and the repeats wobble by several percent. The other 99.8% was the place to look.

<a id="what-does-the-preparation-cost"></a>
### Does the preparation pay for itself?

Many speed-ups charge an entry fee: compiling the model, storing features in advance, calculating a clever starting point. You earn it back a little at every step. The **break-even** point is

```text
extra set-up time / time saved per step
```

The same laboratory trained a tiny network, 109 parameters, to help an equation solver. On one flow problem the learned solver needed 581.7 ms of set-up against 461.1 ms, and then 9.21 ms per step against 9.99 ms. Break-even: 120.6 / 0.78, about 155 steps.

They had measured 120 steps. The learned version lost, by 1.3%. In a separate run of 360 steps it won, by 4.8%. [L64](#source-l64) In an earlier test on other shapes, with only 12 steps, it lost in all four cases. [L63](#source-l63)

Same network, opposite verdicts. "Is it faster?" has no answer until you say how many steps you will run. Include the set-up in the time you report, and state the length of the run.

<a id="a-staged-budget-for-one-gpu"></a>
## Spend in stages

1. **Correctness.** A few dozen examples, tiny shapes, minutes. Do labels, gradients and saving work?
2. **Feasibility.** The real shapes, a few updates. What is the peak, and how fast is it?
3. **Quality.** A baseline and one trained candidate, scored in the same way.

Pay for a long run only after the third. Before it starts, write down a limit for time and disk space, and the result that would make you stop early. Another ten hours of a setting that is not improving is not a plan.

Electricity is average power in kilowatts × hours × your price. Measure the power at the socket if you can: the number on the card's box is a maximum for the card, and the rest of the computer draws power too.

For a measured comparison, follow the same work orders through full updates, LoRA and QLoRA in [chapter 36](#what-is-the-cheaper-model). Use a different process to measure the cost of answering.

<a id="exercises-9"></a>
## Try it

1. A model has 250 million trainable parameters in FP32. Predict its stored state. Then predict which moment is the peak for a batch whose activations take 0.5 GB, and for one that takes 6 GB.
2. In the measured model, predict the peak for batch 2, context 512, and for batch 2, context 512 with checkpointing. Use `memory_budget.py`, then add the shape to `SHAPES` and measure. Which one of the two is not worth the extra work?
3. An image model works on patches: each square of 16 × 16 pixels is one position. You go from 224 × 224 images to 448 × 448. What happens to the stored state, to the activations, and to the number of attention scores?
4. Compiling a model takes 90 seconds and saves 15 ms per update. You plan 2,000 updates. Is it worth it? And if you restart the program five times while debugging?

<a id="memory-and-compute-checkpoint"></a>
## Checkpoint

Given a parameter count and a batch shape, you can write down both piles, say which moment is the peak, and name the setting that shrinks the larger pile. You ask what share of the whole a faster part has before you build it.

<a id="choose-a-model-by-its-actual-structure-and-files"></a>
# 16  Choose a model by its actual structure and files

You want to start from a model somebody else trained. Its name ends in a size, "0.6B" or "1B", and it is tempting to plan your memory from that. The size in a name is a label chosen by a publisher. It can leave out half the stored numbers, count only the parts that are active at one time, or round 1.6 down to 1. The configuration file is less friendly and does not lie.

> **Principle.** Count what is instantiated, not what the name says. A configuration file is an engineering document: with multiplication and addition you can turn it into a parameter count, a memory plan and a list of parts you may train.
>
> **Use it when** you choose a starting model, or somebody tells you a model "fits". **It misleads when** you treat the count as quality. It tells you what the model costs, never what it can do.

<a id="read-a-configuration-as-an-engineering-document"></a>
## Read a configuration as an engineering document

Open `config.json` of `Qwen/Qwen3-0.6B`, the model used in the next chapters. These fields matter first:

| Field | Value | What it tells you |
|---|---:|---|
| `vocab_size` | 151,936 | Rows in the [embedding table](#the-embedding-table-turns-ids-into-vectors), and the width of every prediction |
| `hidden_size` | 1,024 | Numbers in the vector that represents one token |
| `num_hidden_layers` | 28 | How many times that vector is transformed |
| `intermediate_size` | 3,072 | Width of the feed-forward step inside each layer |
| `num_attention_heads`, `head_dim` | 16, 128 | Queries: 16 heads of 128 numbers |
| `num_key_value_heads` | 8 | Keys and values: only 8 heads |
| `tie_word_embeddings` | true | The table that reads tokens also predicts them |

[L34](#source-l34)

Two rules turn this into a count. A linear map has input width × output width weights, plus one bias per output if it uses biases. An embedding table has vocabulary × width.

One layer of this model holds:

- Queries, 1,024 → 16 × 128 = 2,048 numbers: 2,097,152 weights
- Keys, 1,024 → 8 × 128 = 1,024: 1,048,576. Values: the same again
- The attention output, 2,048 → 1,024: 2,097,152
- Three feed-forward maps between 1,024 and 3,072: 9,437,184
- Four small normalization vectors: 2,304

That is 15,730,944 per layer and 440,466,432 for 28 layers. The embedding table adds 151,936 × 1,024 = 155,582,464, and one last normalization adds 1,024. Total: 596,049,920. "0.6B" is an honest name this time.

The eight key and value heads are **grouped-query attention**, GQA: several query heads share one key head and one value head. That saves weights here and saves more in the [cache used while generating](#training-and-generation-use-different-controls). It does not shrink every activation you must keep during training.

<a id="count-the-model-you-will-actually-load"></a>
## Count the model you will actually load

The companion script does this arithmetic for you. It builds the model with shapes and no numbers, so it needs no GPU and downloads only small text files:

```bash
cd examples/llm
python inspect_model.py
```

> **Run receipt: What a name like 0.6B contains.** The model has 596,049,920 unique parameters; listing the tied embedding table twice gives the 751,632,384 entries its page reports.
>
> | Measured | Value | On |
> |---|---|---|
> | Embeddings and output head | 155,582,464 |  |
> | Attention | 176,167,936 |  |
> | Feed-forward | 264,241,152 |  |
> | Normalization | 58,368 |  |
> | Unique parameters | 596,049,920 |  |
> | Entries when every name is stored | 751,632,384 |  |
> | LoRA rank 8 parameters | 5,046,272 |  |
> | Share in embeddings | 26.1% |  |
>
> Run 2026-12-24 · x86_64 · 4.44 s. Command: `python examples/llm/inspect_model.py --out runs/inspect`
>
> **Limits.** This is arithmetic on a configuration file. No weights were loaded and nothing was measured on a GPU.

Now a puzzle you can solve by hand. The model's page reports 751,632,384 stored entries, not 596 million. [L03](#source-l03) Subtract the two numbers and you get 155,582,464: exactly one embedding table. The input table and the output head are **tied**, meaning one matrix does both jobs, but the file lists it under both names. An optimizer updates it once. Plan training memory from unique parameters, and download size from the stored entries.

The table answers a second question. 26.1% of this model is the embedding table. In a model with a similar vocabulary and smaller layers, the table can be the larger part: `gemma-3-270m` is published as about 170M of embeddings and 100M of transformer blocks. [L38](#source-l38) Two models of "the same size" can put their capacity in very different places.

The last lines of the script's output look ahead. **LoRA**, the method of [chapter 17](#teach-a-small-language-model-one-useful-behavior), trains a small correction beside frozen weights, and the script prints how many numbers that correction has. The full-training figure, sixteen bytes per parameter, is explained in [chapter 15](#the-real-memory-and-compute-budget).

<a id="total-active-and-effective-are-not-synonyms"></a>
## Total active and effective are not synonyms

A **dense model** uses nearly all of its weights for every token. A **mixture of experts**, or MoE, sends each token through a few of its many expert networks. That reduces the arithmetic per token. The unused experts still have to be stored.

`Qwen3-30B-A3B` shows both numbers in its name: 30.5B total, 3.3B active. [L50](#source-l50) Suppose you store all 30.5B in four bits, half a byte each. That is 15.25 GB before any other cost. Active count hints at arithmetic per token. Memory traffic and kernels also determine speed. It says nothing useful about whether the model fits.

Another label is "effective". The card of Gemma 4 E2B gives 2.3B effective parameters and 5.1B with embeddings. [L51](#source-l51) When you read a size, ask which question it answers:

| Number | Question it answers |
|---|---|
| Unique, total | What must be stored, and what could be trained? |
| Stored entries | How big is the download? |
| Active | How much arithmetic does one token need? |
| Effective | Whatever the publisher defined. Read the card |

<a id="structure-decides-what-your-code-must-know"></a>
## Structure decides what your code must know

Parameter count is only the first check. Before you point a training script at a new model, find the answers to these:

1. **Which layers?** Most small language models repeat attention and feed-forward layers. A **hybrid** replaces some attention with convolutions or a recurrent state. The usual memory formulas and the usual list of adapter targets then miss parts of it.
2. **Which tokenizer?** Count tokens on your own text, including your part numbers and your languages. A larger vocabulary enlarges the table and may shorten the sequence. Measure it. Never swap a pretrained tokenizer: row 812 of the table means whatever token 812 meant during training.
3. **Which chat template?** The markers that separate roles were learned. [Chapter 17](#teach-a-small-language-model-one-useful-behavior) shows how to print them.
4. **Which context length did you test?** `max_position_embeddings` is what the code accepts, not what fits your card or works on your data.
5. **Which license?** Read it for the exact checkpoint. Two sizes from one family can differ.
6. **Which file format?** Prefer original weights, usually `safetensors`. Transformers can dequantize supported GGUF checkpoints for training, but discarded detail is gone. [Chapter 30](#turn-a-checkpoint-into-a-usable-application) exports a digit classifier to ONNX. [U19](#source-u19)

The scripts in this part of the book were checked with Qwen3 text models only. Another family needs the same checks again: print a rendered example, print the target, print the names of the trainable parameters, then do a short run and reload it.

<a id="exercises-reading-a-model"></a>
## Try it

1. Change `num_key_value_heads` from 8 to 16 on paper. Predict how many parameters the model gains, then work it out.
2. A model card says "1B". Its configuration has `vocab_size` 256,000, `hidden_size` 2,048 and untied embeddings. How much is spent before the first layer? What does that leave for the layers?
3. Pick a model you would like to use. Predict its largest group of parameters, then run `inspect_model.py --model <name> --revision <commit>`. If the script fails, write down which assumption broke.
4. The same habit works outside language. An image classifier has one 3 × 3 convolution from 512 to 512 channels and one final linear layer from 25,088 to 4,096 features. Which is larger? Guess before you multiply.

**Checkpoint.** You can take a configuration file and say how many unique numbers the model has, where most of them are, and why its download size or its name may disagree.

<a id="models-as-of-october-2026"></a>
## As of October 2026

This list dates quickly, and no other chapter needs it. It records cards and configurations read on 2 October 2026. It does not say which model is newest or best.

<a id="a-short-list-with-the-size-traps-made-explicit"></a>
### A short list with the size traps made explicit

| Checkpoint | Published size and structure | What to notice |
|---|---|---|
| `Qwen/Qwen3-0.6B` | Dense, 28 layers, GQA, Apache-2.0 | Used in this book [L02](#source-l02) |
| `Qwen/Qwen3-1.7B` | Dense, 28 layers, GQA | Same template and code, larger [L35](#source-l35) |
| `Qwen/Qwen3.5-0.8B`, `Qwen3.5-2B` | Vision encoder plus a hybrid language model | Needs different loading and adapter targets; count every component [L36](#source-l36) [L37](#source-l37) |
| `google/gemma-3-270m-it` | 270M, about 170M of it embeddings | Small blocks, large vocabulary [L38](#source-l38) |
| `google/gemma-3-1b-it` | Text only, Gemma terms | Check the license and the exact count [L39](#source-l39) [L40](#source-l40) |
| `ibm-granite/granite-4.0-350m`, `-h-350m` | Dense and hybrid versions, Apache-2.0 | One letter in the name, different layers inside [L41](#source-l41) [L42](#source-l42) |
| `ibm-granite/granite-4.0-1b` | 1.6B in its own table | The name drops more than a third of it [L43](#source-l43) |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | Dense, with published training resources | A good second baseline [L46](#source-l46) |
| `meta-llama/Llama-3.2-1B-Instruct` | Dense, GQA, community license | "1B" is rounded; the license is not Apache [L47](#source-l47) |

Names ending in "3B" are rounded too. Count before you rely on a three-billion limit. [L48](#source-l48) [L49](#source-l49)

<a id="liquid-models-offer-a-small-hybrid-comparison"></a>
### Liquid models offer a small hybrid comparison

LiquidAI publishes exact counts for its LFM2 cards: 354,483,968 parameters for the 350M model and 742,489,344 for the 700M one. [L55](#source-l55) The successor `LiquidAI/LFM2.5-350M` has 16 layers: ten short convolutions with input-dependent gates and six grouped-query attention layers. [L56](#source-l56) A short convolution mixes a few neighboring tokens; the attention layers carry information across long distances. [L60](#source-l60)

Next-token training works on such a model without new labels. The code around it changes: the cache, the padding behavior, the adapter targets, and the tool-call format, which looks like Python by default instead of JSON. Never run text a model produced through `eval`. Parse a small, fixed call syntax and check it against a list of allowed tools. [L57](#source-l57) [L58](#source-l58) [L59](#source-l59) The models use Liquid's own license.

Two later reading exercises, checked December 26, 2026. Liquid’s October 27 LFM3 1.7B base combines 13 short convolutions, five windowed attention layers and six global attention layers. Which keep a fixed history and which grow with the prompt? For December’s Qwen4-35B-A3B, budget roughly 35 billion main parameters plus about 20.5 billion in the ten-million-entry n-gram table. Neither checkpoint was run here. [U20](#source-u20) [U21](#source-u21)

<a id="teach-a-small-language-model-one-useful-behavior"></a>
# 17  Teach a small language model one useful behavior

You have a language model that almost does your job. It writes good sentences, ignores half of your rules, and now and then promises something nobody said. Collecting examples and training it feels like the serious answer. Often a better prompt or a lookup is the right one, and when training is right, most of the result is decided by the examples, before the first update.

> **Principle.** Train to change how a model behaves, never to tell it something that will change. A model learns whatever its examples have in common, including what you did not notice they had in common.
>
> **Use it when** the behavior is repeatable, you can check an answer, and a good prompt still falls short. **It misleads when** you judge the result by reading a few fluent answers. Fluency was there before you started.

<a id="prompt-retrieve-or-train"></a>
## Prompt, retrieve or train

First decide what kind of system you are building. One small decoder can play any of these roles:

| Pattern | What the model does | What your program must do |
|---|---|---|
| Completion | Continue a document or code | Limit the output, keep the original |
| Chat assistant | Answer in a conversation | Keep roles and history in the model's format |
| Structured extractor | Produce fields from a text | Validate the fields and reject unsupported values |
| Tool selector | Propose a function and arguments | Check permission, run it, return the result |
| Retrieval assistant | Answer from supplied passages | Find the right passages, check the citations |
| Style rewriter | Say given facts in a chosen voice | Check that the facts survived |

Then choose the cheapest method that closes the gap you can measure:

- **Prompt** when the model can already do it and needs a clearer request or two examples.
- **Retrieve**, or call a tool, when the answer depends on facts that are exact, recent or private. [Chapter 18](#teach-domain-conventions-without-turning-weights-into-a-database) shows what happens if you train them in instead.
- **Train** when you want the same behavior every time, you have examples of it, and the prompt has become long without becoming reliable.

A validator can make an output well formed. It cannot make a wrong field true. Training does not remove the need for either check.

<a id="the-deliverable-and-the-baseline"></a>
## The deliverable and the baseline

The project turns messy workplace messages into status notes in a house style. Here is a generated message with the revised wording.

> right, for the kitchen order I make it 378 plates unpacked. thought it was 378 plates, recounted, 376. 7 turned out chipped. Ivo has agreed to return them but hasn't picked a day.

The note it should become:

> Kitchen order: partly done. 376 plates unpacked, 7 chipped. Next step: Ivo will return them, no date set.

Four things make this harder than it looks. Numbers get corrected in passing. Chatter contains other people's names, days and numbers. The status word is a judgment. And about a third of the messages contain no plan at all, so the honest note says `Next step: not agreed.` A model that likes to be helpful will fill that gap.

The original `correct` score means **passes five automatic checks** for format, status, numbers, result and plan. The number check compares sets, the result checks a phrase and the plan checks names, days and whether agreement is missing. `unsupported` flags extra numbers, names or days. Swap two numbers or replace an action and the note can still pass. The companion now checks each field against the record and reports exact wording separately.

Jobs are the source. Notes about the kitchen order appear only in the test set, together with names and phrasings that training never shows. The splits follow the rule from [chapter 4](#build-a-dataset-that-teaches-the-job): 16 jobs for training, 4 for validation, 6 for the final test.

Use validation jobs to decide whether training is worthwhile. Try the rules alone and then four examples. The receipt below is a retrospective look at the frozen test comparison. Save `--final-test` for after all choices are fixed.

```bash
cd examples/llm
python make_data.py
python compare_updates.py prompt --out runs/prompt
```

> **Run receipt: What prompting alone achieves.** With the rules alone no note was fully right. Four worked examples raised that to 21.5%, mostly by fixing the format.
>
> | Measured | Value | On |
> |---|---|---|
> | Five checks passed, rules only | 0.0% | test jobs |
> | Five checks passed, rules and 4 examples | 21.5% | test jobs |
> | Right format, rules only | 1.0% | test jobs |
> | Right format, rules and 4 examples | 80.0% | test jobs |
> | Number set matches after correction, 4 examples | 30.4% | test jobs |
> | Right status word, 4 examples | 53.5% | test jobs |
> | Contains an unsupported number, name or day, 4 examples | 45.0% | test jobs |
> | General questions right, untouched model | 86.7% | 60 questions |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 44.5 s · peak 3,449 MiB of GPU memory allocated. Command: `python examples/llm/compare_updates.py prompt --final-test --out runs/prompt-test`
>
> **What went wrong.** The zero in the first row is partly the prompt's fault. The rules describe the format with placeholders such as <Job>, and the model copied the angle brackets into its notes. Read the outputs before you quote a baseline. A few examples fixed the brackets; they did not fix the facts.
>
> **Limits.** Original five checks can miss changed actions and swapped fields. The archived test used wants to for an undated commitment. One prompt wording and one set of four examples. A better prompt may exist. 200 notes about 6 jobs, all from one generator. Greedy decoding, with the model's hidden reasoning switched off.

On the archived test, examples helped the format. The number set matched on 30.4% of corrected messages and 45.0% of notes added a detected number, name or day. The old test said “wants to” for an undated plan. That overstated commitment in the reference. New messages say “has agreed to”, so keep new runs separate.

<a id="make-one-record-you-can-read"></a>
## Make one record you can read

A training example pairs what the model will see with what it should write. In the JSONL file each record is one line; here it is spread out:

```json
{
  "source_id": "updates-shelf-count",
  "messages": [
    {"role": "system", "content": "Rewrite the message as a status note in house style. ..."},
    {"role": "user", "content": "quick one: Shelf count finished, that's 112 bins counted. 3 are unlabelled. no plan yet."},
    {"role": "assistant", "content": "Shelf count: partly done. 112 bins counted, 3 unlabelled. Next step: not agreed."}
  ]
}
```

`source_id` names the original situation. Everything derived from one situation, every paraphrase and every conversation turn, keeps the same `source_id` and stays in one split. The training script stops if a source appears on both sides.

The last message is the target. The rest is context. This is **supervised fine-tuning**, SFT: start from pretrained weights and train on examples of the wanted output.

<a id="why-the-template-is-part-of-the-model"></a>
## Why the template is part of the model

The model never sees that JSON. A **chat template** turns the messages into one string with role markers, and the model learned those markers in its earlier training. Use the template stored with the exact checkpoint. Another model's markers are ordinary, confusing text. [L01](#source-l01)

Look before you train. This prints one example as the model reads it, then the part the loss counts, and stops:

```bash
python train_small_lm.py --train data/updates_train.jsonl \
  --valid data/updates_valid.jsonl --out runs/look --inspect-only
```

The second block must hold the note and its end marker, and nothing from the message. Qwen3 can also write a hidden reasoning passage before its answer. These projects switch that off, which leaves an empty pair of thinking markers in the prompt. [L02](#source-l02)

The script renders the prompt alone and the whole conversation, then checks that one is an exact prefix of the other, in text and in tokens. Some templates rewrite earlier turns. A guessed boundary would quietly train the wrong tokens, so the script stops instead.

<a id="loss-masks-teach-the-desired-part"></a>
## Loss masks teach the desired part

The model reads every token. The loss counts only the ones you want it to learn to write:

| Token | `3` | `missing` | `<end>` | `<assistant>` | `3` | `missing` | `.` | `<end>` |
|---|---|---|---|---|---|---|---|---|
| Read by the model | yes | yes | yes | yes | yes | yes | yes | yes |
| Counted in the loss | no | no | no | no | yes | yes | yes | yes |

With mask `m[t]` equal to 1 for counted tokens and 0 elsewhere:

`loss = − Σ m[t] · log p(token t | everything before it) / Σ m[t]`

Read it as the average surprise over the answer. Masking does not hide the prompt. It says "use this, but nobody will grade you on having written it".

Two details cause most bugs. Ignored positions carry the label `-100`, a marker for the loss function. And padding must be masked by its position, never by its token value, because many models use the same token for padding and for "end of answer". Mask that value everywhere and the model never learns to stop.

<a id="lora-is-a-learned-correction-matrix"></a>
## LoRA is a learned correction matrix

A linear layer computes `y = W x`. **LoRA** freezes `W` and learns a correction made of two thin matrices: [L14](#source-l14)

`y = W x + (alpha / r) · B A x`

Take a layer with two inputs and two outputs, rank `r = 1`, `alpha = 1`, and:

`A = [1  2]`, `B = [0.5, −1]` written as a column.

Then `B A` is the full 2 × 2 table `[0.5  1; −1  −2]`. Four numbers of correction came from four stored numbers, so nothing was saved. Now make the layer 1,024 × 1,024. The full table has 1,048,576 entries. At rank 8, `A` and `B` together have 8 × (1,024 + 1,024) = 16,384. The price is in the small example too: the second row is always −2 times the first. A rank-1 correction can only push in one direction. Rank 8 has eight.

`B` starts at zero, so training begins exactly at the pretrained model. `alpha / r` sets the size of the correction. If you double the rank and leave alpha alone, you change capacity and scale together. The project keeps `alpha = 2r`, so that rank is the only thing that moves.

The frozen weights still do their full share of the forward and backward pass. LoRA saves gradients, optimizer state and disk space. It does not make training as cheap as its parameter count suggests; [chapter 15](#the-real-memory-and-compute-budget) shows where the memory goes.

<a id="run-the-smallest-adapter-experiment"></a>
## Run the smallest adapter experiment

```bash
python train_small_lm.py --train data/updates_train.jsonl \
  --valid data/updates_valid.jsonl --out runs/lora
```

| Setting | Value | Why |
|---|---:|---|
| Training rows | 400 | Small enough to read, large enough to learn from |
| Updates | 150, batches of 8 | Three passes over the data |
| Learning rate | `1e-4` | Chosen on the validation jobs, below |
| Rank, alpha | 8, 16 | A correction on every linear layer |
| Optimizer | AdamW, short warm-up, straight line to zero | From [chapter 7](#read-and-control-the-training-loop) |

[L15](#source-l15)

<a id="inspect-what-the-run-produced"></a>
### Inspect what the run produced

- `run.json`: model, exact revision, settings, hashes of the data files, validation curve
- `receipt.json`: time, memory, versions
- `final/`: the adapter and the tokenizer

`final/` is not a model. It is a correction, and it means nothing without the exact base it was trained on. That is why the commit is recorded.

<a id="use-the-saved-artifact-on-a-genuinely-new-input"></a>
### Use the saved artifact on a genuinely new input

```bash
python generate_eval.py --run runs/lora --output new.jsonl \
  --prompt "19 checks passed for the door test, one failed. no idea who looks at it."
```

`generate_eval.py` loads the base at the recorded commit, attaches the adapter and prints only the new text. Add `--device cpu` to run without a GPU: slower, in FP32, and worth re-scoring, because different arithmetic can change a close decision. This input is unlike the training data in one respect. Find it before you read the answer.

<a id="repeat-the-project-with-every-weight-trainable"></a>
## Repeat the project with every weight trainable

`--mode full` updates all 596 million parameters. Same data, same batches, same number of updates. Only the set of trainable numbers changes, and one thing that must change with it: the learning rate.

That exception is where most comparisons of this kind go wrong. A rate that suits a thin correction starting at zero is far too large for pretrained weights. Give both methods the same rate and you have tested the rate. So each method first gets its own small search on validation, then the winner of each runs with three seeds on the test jobs:

```bash
python compare_updates.py lr --out runs/lr
python compare_updates.py methods --out runs/methods --final-test
```

> **Run receipt: Each method needs its own learning rate.** LoRA did best at 0.0001 and full training at 3e-06. Full training at LoRA's rate lost every one of the general questions.
>
> | Measured | Value | On |
> |---|---|---|
> | Five checks passed, LoRA at 3e-05 | 59.0% | validation jobs |
> | Five checks passed, LoRA at 0.0001 | 87.5% | validation jobs |
> | Five checks passed, LoRA at 0.0005 | 79.5% | validation jobs |
> | Five checks passed, LoRA at 0.002 | 72.0% | validation jobs |
> | Five checks passed, every weight at 3e-06 | 87.0% | validation jobs |
> | Five checks passed, every weight at 1e-05 | 85.0% | validation jobs |
> | Five checks passed, every weight at 3e-05 | 74.0% | validation jobs |
> | Five checks passed, every weight at 0.0001 | 40.5% | validation jobs |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 4.8 min · peak 14,505 MiB of GPU memory allocated. Command: `python examples/llm/compare_updates.py lr --lora-lr 3e-5 --full-lr 3e-6 --out runs/lr-low`
>
> **Limits.** Original five checks can miss changed actions and swapped fields. The archived test used wants to for an undated commitment. One seed per rate, scored on validation jobs, used only to choose. The best rate for full training is the lowest one tried, so a lower one might do as well. The rates were run in two batches; the command shows the first batch.

> **Run receipt: LoRA against training every weight.** Full training wrote 84% notes passing five checks and LoRA 77%, and full training was ahead in all three seeds. It needed about twice the memory.
>
> | Measured | Value | On |
> |---|---|---|
> | Notes passing five checks; LoRA, rank 8 | 76.7% | test jobs |
> | Notes passing five checks; every weight | 83.7% | test jobs |
> | Extra detected number, name or day; LoRA, rank 8 | 12.8% | test jobs |
> | Extra detected number, name or day; every weight | 7.7% | test jobs |
> | General questions still right; LoRA, rank 8 | 88.9% | 60 general questions |
> | General questions still right; every weight | 90.0% | 60 general questions |
> | General questions right, untouched model | 86.7% | 60 general questions |
> | Peak memory while training; LoRA, rank 8 | 6.9 GiB |  |
> | Peak memory while training; every weight | 14.2 GiB |  |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 13.1 min · peak 14,502 MiB of GPU memory allocated. Command: `python examples/llm/compare_updates.py methods --final-test --out runs/methods-test`
>
> **Limits.** Original five checks can miss changed actions and swapped fields. The archived test used wants to for an undated commitment. Three seeds, one small model, one task. On the validation jobs, with one seed, the two were equal. Each method used the best learning rate from its own small search. One LoRA run repeated with the same seed gave a different score, initialization and arithmetic were not isolated. Sixty general questions can show large damage and no more than that. Other programs shared the GPU, so times are not benchmarks.

First compare with where we came from. The untouched model got no note fully right from the rules alone. Both kinds of training got most of them right, on jobs, names and phrasings they had never seen.

Full training led on the five checks in every test seed. On validation the two methods had tied. LoRA seed 0 scored 81.5% and 85.0% on repeat. The original code seeded training after constructing the adapter. One factor starts random, even though the product starts at zero. We cannot attribute the gap to GPU arithmetic. New trials seed before construction. Compare initial tensors before diagnosing a repeat. [U17](#source-u17)

The same 60 unrelated questions recur during rate selection and testing. Treat them as regression probes. The untouched model scored 86.7%, LoRA 88.9% and full training 90.0%. At LoRA’s rate, full training scored 0.0%.

Run `python audit_saved.py notes runs/methods/answers.json --out runs/note-audit` on saved predictions. Each method answered 200 messages across three seeds. The stricter check catches a job swapped with its blocker. It can also reject an accurate paraphrase.

> **Run receipt: Five checks and exact house wording.** Exact matches were fewer for both methods. Full training still led.
>
> | Measured | Value | On |
> |---|---|---|
> | lora five checks | 460 | 600 notes |
> | lora exact | 444 | 600 notes |
> | full five checks | 502 | 600 notes |
> | full exact | 487 | 600 notes |
>
> Run 2026-12-26 · x86_64 · 0.116 s. Command: `python examples/llm/audit_saved.py notes runs/methods-test/answers.json --out runs/note-audit`
>
> **Limits.** Original undated messages said wants to. An exact match can reject a sound paraphrase. CPU rescore of archived test outputs from three training seeds on the same cases. Timings exclude generation.

<a id="measure-the-run-you-actually-made"></a>
### Measure the run you actually made

LoRA trained 5,046,272 numbers and full training 596,049,920, more than a hundred times as many. Peak memory was 6.9 GiB against 14.2 GiB: about twice as much, and nowhere near a hundred times. The frozen weights and the activations are there in both cases.

On a 24 GB card and a model of this size, both fit. The memory argument for LoRA starts to matter with models several times larger. What LoRA gives you even here is a small file you can remove, and a choice of behaviors that share one base. What full training gives you is a few more correct notes and a second complete model to store.

Measure your own run the same way. `torch.cuda.max_memory_allocated()` after training, and the scores that made you start. The number of trainable parameters answers neither question.

<a id="when-qlora-earns-its-complexity"></a>
## When QLoRA earns its complexity

**QLoRA** stores the frozen base in four bits and trains a normal LoRA correction through it. [L18](#source-l18) [L19](#source-l19) The base shrinks to about half a byte per quantized parameter. Everything else stays: the adapter, its gradients and optimizer state, the activations, and any layer that is left unquantized, such as the embedding table.

The saving grows with the base. For a base of 0.6 billion parameters it is modest, and it was not free:

```bash
python compare_updates.py fourbit --out runs/fourbit --final-test
```

> **Run receipt: What four bits save on a small model, and what they cost.** QLoRA wrote notes about as well as LoRA (76% passing five checks) with 5.7 instead of 6.9 GiB of peak memory. General questions fell from 87% to 75% through four-bit storage alone, and to 59% after training.
>
> | Measured | Value | On |
> |---|---|---|
> | General questions right, untouched model | 86.7% | 60 general questions |
> | General questions right, untouched model in four bits | 75.0% | 60 general questions |
> | General questions right after QLoRA | 59.4% | 60 general questions |
> | Notes passing five checks after QLoRA | 76.2% | test jobs |
> | Peak memory while training with QLoRA | 5.7 GiB |  |
> | Peak memory while training with LoRA | 6.9 GiB |  |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 5.6 min · peak 5,802 MiB of GPU memory allocated. Command: `python examples/llm/compare_updates.py fourbit --final-test --out runs/fourbit`
>
> **What went wrong.** The task score hid the damage. The notes scored about the same as LoRA's while nearly a third of the general questions the model used to answer were lost. Quantize first and measure the untouched quantized model. It is the real starting point of a QLoRA run.
>
> **Limits.** Original five checks can miss changed actions and swapped fields. The archived test used wants to for an undated commitment. Three training seeds; the untouched four-bit model was measured once. QLoRA used LoRA's learning rate and got no search of its own. One model of 0.6B parameters and one four-bit format. Larger models were not tested. Other programs shared the GPU, so times are not benchmarks.

By the project's own score, QLoRA looks like a bargain: notes about as good as LoRA's, with less memory. The sixty unrelated questions tell another story. Storing the weights in four bits cost some of them before any training happened. Training on top of that cost more. LoRA on the full-precision base, with the same rate and the same data, lost none on average.

So QLoRA earns its place when the base does not fit otherwise. When it fits, use plain LoRA. And when you do quantize, measure the untouched *quantized* model first, because that is where your run really starts. A larger model may suffer less from four bits, or in other places. We did not test one, so test yours.

<a id="how-many-examples-and-how-much-rank"></a>
## How many examples, and how much rank

More data costs people's time, so it deserves the same kind of comparison. Below, the number of updates stays at 150, and only the number of *different* examples changes.

```bash
python compare_updates.py size --out runs/size --final-test
```

| Examples | Format | Missing plan check | Corrected number set | Five checks |
|---:|---:|---:|---:|---:|
| 25 | 96.5% | 78.4% | 59.4% | 59.7% |
| 100 | 96.8% | 87.3% | 75.4% | 75.2% |
| 400 | 97.0% | 93.6% | 79.0% | 77.8% |

> **Run receipt: The same number of updates on 25, 100 or 400 examples.** Notes passing five checks: 60% with 25 examples, 75% with 100 and 78% with 400, averaged over three seeds.
>
> | Measured | Value | On |
> |---|---|---|
> | Notes passing five checks, 25 examples | 59.7% | test jobs |
> | Notes passing five checks, 100 examples | 75.2% | test jobs |
> | Notes passing five checks, 400 examples | 77.8% | test jobs |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 10.7 min · peak 7,093 MiB of GPU memory allocated. Command: `python examples/llm/compare_updates.py size --sizes 25 100 --final-test --out runs/size-test2`
>
> **Limits.** Original five checks can miss changed actions and swapped fields. The archived test used wants to for an undated commitment. Three seeds per size. Every size got 150 updates, so the 25 examples were each repeated 48 times and the 400 three times. The 400-example rows come from the runs of the lopsided-data experiment, which used the same settings and test messages. All examples come from one generator. Real data varies more, and usually needs more of it.

Twenty-five examples taught the format. With more examples the number set matched more often and missing plans more often stayed missing. Most of that came with the first hundred. From 100 to 400 the average rises a little and the seeds overlap, so on this evidence you could not promise that the last 300 were worth writing.

This is a useful order to know. If your adapter gets the *look* wrong, check the data for contradictions before you collect more of it. If it gets decisions wrong, collect more of exactly those decisions.

Rank is the other dial. It sets how rich the correction can be. Rank 8 is where this chapter started, and the training messages never forced a change, so treat it as a starting point. The first exercise lets you measure what less would cost. If you change rank, look at the learning rate again too.

<a id="make-a-writing-style-reproducible-without-changing-the-facts"></a>
## Make a writing style reproducible without changing the facts

A style is easy to imitate and easy to teach by accident. The rest of this chapter is about the examples.

<a id="separate-voice-from-subject-matter"></a>
### Separate voice from subject matter

The model learns every regularity in the targets. If all your examples of a friendly voice are about software releases, "friendly" comes with release vocabulary. If your writers were always confident, brevity comes with confidence. You cannot see this in the training loss, because the loss is excellent.

Here is that mistake on purpose. Two training sets have 400 notes each, from the same jobs, in the same style, with nothing false in either. In the second set every message happens to contain a plan. Nobody lied. The person collecting examples just picked the complete ones.

```bash
python compare_updates.py shortcut --out runs/shortcut --final-test
```

> **Run receipt: A training set in which every message had a plan.** With no plan in the message, the adapter trained on complete examples said so 19% of the time, against 94% after training on all kinds of plan.
>
> | Measured | Value | On |
> |---|---|---|
> | Says so when there is no plan; trained on all kinds of plan | 93.6% | test jobs |
> | Names a person or day when there is no plan; trained on all kinds of plan | 5.4% | test jobs |
> | Known plan check; trained on all kinds of plan | 93.7% | test jobs |
> | Notes passing five checks; trained on all kinds of plan | 77.8% | test jobs |
> | Says so when there is no plan; trained on no unknown plans | 19.1% | test jobs |
> | Names a person or day when there is no plan; trained on no unknown plans | 38.7% | test jobs |
> | Known plan check; trained on no unknown plans | 96.5% | test jobs |
> | Notes passing five checks; trained on no unknown plans | 59.7% | test jobs |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 9.0 min · peak 6,976 MiB of GPU memory allocated. Command: `python examples/llm/compare_updates.py shortcut --final-test --out runs/shortcut-test`
>
> **Limits.** Original five checks can miss changed actions and swapped fields. The archived test used wants to for an undated commitment. Three seeds; the ranges are 1% to 7% and 35% to 43%. The count of named persons and days misses inventions such as 'the team will file on the next day', so it is a lower bound. One generator wrote the training and the test messages; real gaps are less tidy.

Both adapters write the house format almost perfectly. Where a plan exists, both report it. They part on the messages without one. Two notes from the adapter that never saw a missing plan:

> Archive move: done. 266 crates moved, no problems. Next step: someone left 40 umbrellas in the lobby.

> Tree survey: partly done. 278 trees measured, 4 diseased. Next step: the lift will be stuck on Monday.

The model is not confused about the format. It learned that something always follows "Next step:", so it takes the nearest something. These two are easy to laugh at and easy to catch. `Next step: the team will file on the next day.` came from the same adapter, and nobody would catch that.

The prompt had not changed. It still said "Never add a plan". Four hundred examples outvoted one sentence. If your data has a hole, the instruction will not cover it.

So look for holes on purpose. For every field your output has, ask: is there an example where the honest answer is "not known"?

<a id="build-paired-examples-and-a-blind-rubric"></a>
### Build paired examples and a blind rubric

For your own voice, collect pairs: the rough version you received or wrote first, and the version you approved. Finished texts without their source teach a model to write *like* you about anything, which includes things that did not happen.

- Use writing you own or may use, with secrets and other people's details removed.
- Keep what changes the wording, such as the channel or the reader, as part of the input.
- Mark uncertain facts as uncertain on both sides.
- Put awkward cases in on purpose: missing information, a refusal to promise, two facts that conflict.
- Write down why you approved a version. Keep it as a note for people; it need not be a target.

A program can check numbers, names and format. It cannot tell you whether a paragraph sounds like you. For that, use a **blind comparison**: show two versions of the same input in random order, hide which is which, and ask two questions separately, in this order. Are all facts kept and none added? Only then: which do you prefer, or is it a tie? A preferred version that adds a promise has failed.

```bash
python blind_review.py make --a base.jsonl --b tuned.jsonl \
  --input data/updates_test.jsonl --out review
python blind_review.py score review
```

The first command writes a sheet to fill in and a separate key. A model can help you judge thousands of pairs, but compare it with your own judgment on fifty first. Model judges have tastes too, often for longer answers.

The receipts in this chapter come from programmed checks. No person rated the notes.

Before moving this adapter recipe to another model, check its assistant boundary and the layers that actually received updates. [Chapter 34](#the-same-job-in-three-languages) gives you a three-family trial.

<a id="exercises-adapters"></a>
## Try it

1. Before running it, predict what rank 1 scores on the validation jobs. Then try `python compare_updates.py rank --out runs/rank --seeds 1`.
2. Add to `updates.py` a message type that states two conflicting plans, and decide what the right note is. Test the adapter you already have. Then add 20 such examples to the training set and test again. What must stay out of the training set?
3. Remove every message with a corrected number from the training set and keep 400 rows. Predict which score falls and which do not.
4. The shortcut does not need text. A classifier sorts photos of parts into "good" and "damaged", and all the damaged ones were photographed on the returns desk. What will it learn, and which test would show it?

**Checkpoint.** You can say why you are training instead of prompting, show the exact tokens that are graded, and name one regularity in your examples that you did not intend.

<a id="teach-domain-conventions-without-turning-weights-into-a-database"></a>
# 18  Teach domain conventions without turning weights into a database

"Teach the model our business" hides two requests. One is to understand how your world works: what the words mean, how the codes are built, which step follows which. The other is to answer questions about today: how many are left, where it is stored, which version of the policy applies. Training can help with the first. For the second, it produces a model that is right until Tuesday and does not know which Tuesday.

> **Principle.** Volatile facts belong outside the weights. Put in the weights what stays true, and give the model what changes at the moment it answers.
>
> **Use it when** you hear "fine-tune it on our documents". **It misleads when** a fact never changes and is needed in every answer; then the weights are a reasonable place for it.

<a id="start-with-the-questions-the-model-must-answer"></a>
## Start with the questions the model must answer

Write the test questions before you choose a method, and sort them by kind:

| Kind | Example | Where the answer should come from |
|---|---|---|
| Terms and conventions | "What does the letter in a bin code mean?" | Weights, or one fixed page of instructions |
| A changing fact | "Which bin holds P-508 now?" | A lookup, at the moment of asking |
| Reasoning over a document | "Which field is missing on this form?" | The document in the prompt, a skill in the weights |
| No evidence | "What does P-508 cost?" with no price source | Saying so |
| Two versions | Two manuals with different dates | Both documents, dates included |
| Outside the domain | "What is the capital of Peru?" | Whatever the model could do before |

Score them separately. A single average would let a gain on terms hide invented stock counts.

**Retrieval-augmented generation**, RAG, finds relevant documents and places them in the prompt when the question arrives. [L21](#source-l21) You can update a document without training, and you can show which one was used. It brings its own work: [chapter 19](#project-make-related-text-easy-to-retrieve) builds and tests the search, and access rules must apply before a passage reaches the prompt.

<a id="continued-pretraining-changes-the-text-distribution"></a>
## Continued pretraining changes the text distribution

**Continued pretraining** takes pretrained weights and carries on with the original objective, predict the next token, on your own text. Every token is a target. Nobody has to write questions and answers. Studies of domain-adaptive pretraining found gains in the settings they tried; that is not a promise about your corpus. [L22](#source-l22)

Start from a **base model**, one that has not yet been turned into an assistant. Plain prose is what it was trained on. Train an instruction model on raw prose and it can drift back toward continuing text instead of answering.

A record is a document:

```json
{"source_id": "page-0-0", "text": "Harbour Street warehouse guide. Every bin whose code starts with C is in the paint store. P-960 lives in bin E-09. ..."}
```

Documents stay whole and separate, and the split is by document, or better by author or year. Two neighboring paragraphs in different splits are a leak.

<a id="facts-in-the-weights-then-the-facts-change"></a>
## Facts in the weights, then the facts change

A fictional warehouse has 60 parts. Each part sits in a bin, and the bin's letter says which room it is in. The letter rule is a **convention**: it is printed on the walls. The bin of a part is a **fact**: people move things.

The experiment trains `Qwen/Qwen3-0.6B-Base` on 400 short pages about the old warehouse. Then about half of the parts move. Each question is a sentence to finish, in wording the pages never use:

- the rule: `If a bin code begins with D, look for that bin in`
- the fact: `The bin that currently stores part P-508 is bin`
- the fact, with the current record in front: `Record for part P-508: bin D-22. The bin that currently stores part P-508 is bin`

One copy of the model is left alone. Three others are trained with a gentle, a medium and a strong learning rate, for the same number of updates. Predict before you read on: what does each copy know, and what will it say about a part that has moved when the new record is right in front of it? In this seed, 30 bins changed and five moves stayed within the same room. The record and stale-answer checks below exclude those five. The language probe uses ten sentences.

```bash
cd examples/llm
python facts_in_weights.py --out runs/facts --seeds 1
```

| Model | Knows the letter rule | Recites the bin before the move | Reads the record for 25 parts that changed rooms | Perplexity on ordinary sentences |
|---|---:|---:|---:|---:|
| Untouched | 0% | 0% | 100% | 18 |
| Gentle, `5e-6` | 100% | 5% | 92% | 27 |
| Medium, `1e-5` | 100% | 60% | 40% | 51 |
| Strong, `2e-5` | 100% | 98% | 12% | 141 |

Go down the columns.

**The rule came first.** Gentle training was enough. The rule is on almost every page, so it is repeated far more often than any single bin. That is typical of conventions, and it is why continued pretraining can teach them.

**The facts came last, and at a price.** To recite nearly all the bins, the model had to be trained so hard that ordinary English suffered. **Perplexity** is `e` to the power of the loss, and roughly the number of equally likely tokens the model hesitates between. Lower is better. On sentences about soup, rain and railways it went from 18 to 141.

**Then the parts moved.** From memory, the strong model gives the old bin for 100% of the parts that changed rooms. You probably expected that. The third column is the one to remember. Put the new record in the prompt, and the untouched model simply reads it. The strong model still names the *old* bin 40% of the time, and often a bin that belongs to neither version. Training the facts in did more than let them go stale. It spoiled the cure.

> **Run receipt: Learning a rule, learning facts, and the price.** Gentle training taught the letter rule and almost no bins. Training hard enough to memorize the bins made the model ignore the record: it read the new bin correctly for 12% of the moved parts, against 100% for the untouched model.
>
> | Measured | Value | On |
> |---|---|---|
> | Bin right with the new record in the prompt; untouched model | 100% | 25 parts that changed room |
> | Bin right with the new record in the prompt; trained at 5e-6 | 92% | 25 parts that changed room |
> | Bin right with the new record in the prompt; trained at 1e-5 | 40% | 25 parts that changed room |
> | Bin right with the new record in the prompt; trained at 2e-5 | 12% | 25 parts that changed room |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 11.1 min · peak 14,053 MiB of GPU memory allocated. Command: `python examples/llm/facts_in_weights.py --seeds 1 --out runs/facts-pilot2`
>
> **What went wrong.** Asking for the room of a part did not work with any model. The trained models answered with a bin code, even with the record in the prompt and the rule learned. Being able to state a rule and being able to state a fact does not mean the model combines them in one step.
>
> **Limits.** One seed and one fictional warehouse. The differences are large, their exact sizes are not settled. Each letter rule appears about ten times as often in the pages as any one bin, so frequency is part of why it was learned first. Perplexity comes from ten ordinary sentences: enough to see damage, not to measure ability. Trained on warehouse pages only. Mixing in ordinary text would probably reduce the damage; it was not tried.

This is a small model, trained on one kind of page, with one seed. Mixing in ordinary text would probably soften the damage. The order of events is what to take with you: conventions first, facts late, and reading a record is an ability you can lose.

<a id="a-staged-domain-project"></a>
## A staged domain project

1. Collect licensed documents. Remove duplicates. Keep version and date with each one.
2. Hold out whole documents.
3. Measure the untouched model, bare and with retrieval, on every kind of question. Often you can stop here.
4. If terms and conventions are the gap, try a short continued-pretraining run on the base model. Count tokens before you choose a number of passes.
5. Add supervised examples that show how to *use* a record, with [chapter 17](#teach-a-small-language-model-one-useful-behavior).
6. Compare fairly: base + supervised examples against continued pretraining + the same supervised examples. Without that pair you cannot tell which phase helped.

At every stage, re-measure something you did not train. **Catastrophic forgetting** is the usual name for losing an old ability while gaining a new one. Mixing ordinary text back into the training data is a common remedy to test, and its proportion is one more setting to choose on validation.

<a id="knowledge-editing-has-a-different-promise"></a>
## Knowledge editing has a different promise

Could you change just the one fact inside the weights? Methods such as ROME and MEMIT do targeted edits in the models they studied. [L23](#source-l23) [L24](#source-l24) They show that some associations can be changed more precisely than by retraining. They do not turn a network into a table with rows. Test any edit in four ways: does the answer change, does it change under a different wording, do other facts stay, and do the consequences follow? If P-508 moves to the attic, "which parts are in the attic?" has a new answer too.

For stock, prices, policies and permissions, use the store that already holds them. You also get a record of who changed what.

<a id="exercises-domain-knowledge"></a>
## Try it

1. Put the *old* record in the prompt of the trained model after the move. Then put both records in, each with a date. Predict which one it follows. Change `RECORD` in `facts.py` and look.
2. Train the model that already learned the old warehouse on `documents(new, ...)` as well. Predict whether the old bins disappear, and check the ordinary-text loss.
3. List ten facts from your own work. Mark each one "true in five years" or "may change this month". Which of them would you accept a wrong answer about?
4. The rule is not about language. A model predicts delivery times from address features and was trained when one bridge was closed. Which knowledge is a convention here, which is a fact, and how would you feed the fact in?

**Checkpoint.** For any sentence you would like the model to "know", you can say whether it belongs in the weights, in the prompt or in a database, and what goes wrong if you choose otherwise.

<a id="project-make-related-text-easy-to-retrieve"></a>
# 19  Project: make related text easy to retrieve

Someone types "Walter is burning up again". The article they need is titled "Badge printer: overheating protection". The two texts share no word, so keyword search finds nothing. You know they belong together, because you work there and everybody calls the badge printer Walter. How does a model come to know it?

> **Principle.** A contrastive model learns only from comparisons: this text belongs with that one, more than with the others in front of it. What you put next to a pair teaches as much as the pair itself.
>
> **Use it when** you have pairs that belong together and the words on the two sides differ. **It misleads when** some of "the others" also belong, or when a batch is too small to contain the confusion you want to remove.

<a id="what-an-embedding-represents"></a>
## What an embedding represents

An **embedding model** reads a text and returns one list of numbers, always the same length. Think of the list as a direction. Texts that belong together should point in nearly the same direction.

Scaling every vector to length one is called **L2 normalization**. After it, the **cosine similarity** of two texts is their dot product: 1 for the same direction, 0 for unrelated directions. Searching is then simple. Compute a vector for every document once and store them. For each question compute one vector, take the dot products, sort.

A network produces one vector per token, so something has to turn many into one. That step is **pooling**. **Mean pooling** averages the real tokens and leaves out the padding. **Last-token pooling** takes the final token, which in a causal model has read all the others. A pretrained model was trained with one of these. Use that one.

"Similar" has no fixed meaning. Two photographs can show the same product, the same color or the same room. The pairs you train on decide which of these the vectors will mean.

<a id="contrastive-learning-turns-a-batch-into-a-classification-problem"></a>
## Contrastive learning turns a batch into a classification problem

Take three questions and their three documents. Compute all nine similarities:

| | document 1 | document 2 | document 3 |
|---|---:|---:|---:|
| question 1 | **0.80** | 1.00 | 0.00 |
| question 2 | 0.96 | **0.60** | 0.80 |
| question 3 | 0.60 | 0.00 | **1.00** |

The pairs that belong together are on the diagonal. Now treat each row as a small exam: which of these three documents is yours? The right answer for row i is document i, and everything else in the row is a **negative**. No one labeled the negatives. They are there because they were in the batch.

Multiply the row by a **scale**, apply softmax, and take −ln of the probability on the diagonal. With scale 5:

| | probability of each document | loss |
|---|---|---:|
| question 1 | **0.268**, 0.728, 0.005 | 1.318 |
| question 2 | 0.619, **0.102**, 0.278 | 2.279 |
| question 3 | 0.119, 0.006, **0.876** | 0.133 |

The batch loss is the mean, 1.243. Question 2 has the most to learn: it prefers both of the other documents to its own. The gradient pulls its vector toward document 2 and pushes it away from document 1 first, because that is the bigger mistake. This is called **multiple-negatives ranking loss**, or InfoNCE. [M14](#source-m14), [J20](#source-j20)

The scale sets how sharp the exam is. At scale 20, common in practice, question 1's loss becomes 4.018, and nearly all the push goes to the single closest wrong document. Some libraries write a **temperature** instead, which is one divided by the scale.

An older relative is **triplet loss**: one anchor, one positive, one chosen negative, and a demand that the positive be closer by some margin. It stops teaching once the margin is met, so somebody has to keep finding harder negatives. [M23](#source-m23)

<a id="batch-size-means-something-different-here"></a>
## Batch size means something different here

Take document 2 out of the batch. Question 1 now chooses between document 1 (0.80) and document 3 (0.00), gets a probability of 0.982, and a loss of 0.018. It still prefers the wrong document. Nothing in this batch can show it.

So the batch is part of the question you ask, and that changes a habit from [chapter 7](#read-and-control-the-training-loop). There, if a batch did not fit in memory, you split it into pieces and added up the gradients, and the result was the same. Here it is not. **Accumulation is not a larger batch**, because the other batch members are the negatives. Eight accumulated batches of 16 give each question 15 negatives, eight times over. One batch of 128 gives it 127 at once.

A batch of one pair has no negatives. Its loss is zero whatever the model does.

If you need more negatives than fit in memory, a **gradient cache** can help: it computes all vectors first, then recomputes the network in pieces with the right gradients. You pay in time. [M16](#source-m16)

<a id="train-a-tiny-encoder-from-nothing"></a>
## Train a tiny encoder from nothing

Before touching a pretrained model, watch the idea work where nothing else can explain the result.

`tiny_encoder.py` writes its own data. A document is three words from a manual: `faucet leaking bathroom`. A question is three words from a customer: `loo tap dripping`. There are 12 things, 12 faults and 12 places, with two words for each on each side, and no word is ever used on both sides. Keyword search scores exactly zero for every pair, right or wrong.

The encoder looks up one vector of 64 numbers per word, averages the three, passes them through a small network and normalizes. 19,904 parameters, all random at the start. It is told which question goes with which document and nothing else. The 1,728 combinations of thing, fault and place are divided: 1,200 for training, 200 for validation, 328 for the test. So a test document is a combination it has never met, made from words that it has.

```bash
cd examples/embeddings
python tiny_encoder.py --out runs/tiny
python tiny_encoder.py --out runs/tiny-sweep --sweep
python tiny_encoder.py --out runs/tiny-final --final-test
```

Predict before you look: how often will the right document come first among the 328?

> **Run receipt: A tiny encoder from nothing.** Trained only on pairs that share no word, it puts the right document first for nearly every new combination of known words, and fails when a word is new.
>
> | Measured | Value | On |
> |---|---|---|
> | Parameters | 19,904 |  |
> | Right document first, random weights | 0.005 | validation |
> | Right document first, trained | 1.000 | validation |
> | Right document first, trained | 0.999 | test |
> | Same, one word per question never seen in training | 0.187 | test |
>
> Run 2026-12-24 · x86_64 · 30 s. Command: `python examples/embeddings/tiny_encoder.py --out runs/tiny --final-test`
>
> **What went wrong.** We replaced one word per question by a synonym that training never contained. The five seeds put the right document first for 12% to 25% of the questions. New combinations of known words are not the same test as new words.
>
> **Limits.** Generated three-word texts with clean pairs and no ambiguity. Test documents are new combinations of words that training contained.

The word vectors for `loo` and `bathroom` started as unrelated noise and ended up doing the same job, because the pairs left no other way to lower the loss. Nobody wrote a synonym list.

The same table shows the edge of it. Replace one word in each question by a synonym the encoder never met in training, such as `restroom` or `spout`, and it falls to 0.187. A model trained from nothing knows the words it was shown. This is what you buy with a pretrained model: it has already met the words.

<a id="what-the-batch-did"></a>
### What the batch did

The sweep trains five seeds for each setting, all with 150 updates except one row.

| Batch | Pairs seen | Validation recall@1 |
|---|---:|---:|
| 2 | 300 | 0.038 |
| 8 | 1,200 | 0.329 |
| 16 | 2,400 | 0.595 |
| 64 | 9,600 | 0.954 |
| 128 | 19,200 | 0.995 |
| 16, accumulated 8 times | 19,200 | 0.925 |
| 16, with 1,200 updates | 19,200 | 0.987 |

Larger batches win partly because they show more pairs, so compare the last three rows, which all show 19,200. Accumulating helps a lot over plain 16: the gradient is steadier. It does not reach the real batch of 128. And with this model it was better to spend the same pairs on eight times as many updates than to accumulate them. Accumulation solves a memory problem. It does not supply negatives.

These are small differences on an easy, artificial task, and one learning rate served every row. Take the direction from it and leave the numbers.

<a id="false-negatives-hard-negatives-and-leakage"></a>
## False negatives, hard negatives and leakage

The loss assumes that every other document in the batch is wrong. Suppose your knowledge base has two articles about resetting a password. When both are in a batch, the loss punishes the model for finding the second one useful. That document is a **false negative**.

The sweep forces this. In "2 copies" every meaning appears twice in the batch, in different words; in "4 copies", four times.

| | Final loss | Validation recall@1 |
|---|---:|---:|
| 2 copies, taken as wrong | 0.865 | 0.920 |
| 2 copies, hidden from the loss | 0.136 | 0.933 |
| 4 copies, taken as wrong | 1.579 | 0.849 |
| 4 copies, hidden from the loss | 0.176 | 0.881 |

Look at the loss first. A perfect model gives four equally good documents a probability of ¼ each, and −ln(¼) = 1.386. The loss cannot go below that, however long you train. If your contrastive loss gets stuck well above zero, look for duplicates before you change the learning rate.

The damage to the ranking is real, and smaller than the loss suggests. Here the copies are random, so their errors partly cancel. In real data they do not: the same popular article is the false negative over and over.

What to do about it: give equivalent documents the same group and never put two of a group in one batch, or hide them from the loss as the sweep does. In evaluation, list every correct document. "Nobody marked it as relevant" does not mean "irrelevant".

A **hard negative** is wrong but tempting: the right fault for the wrong machine, or last year's policy. It teaches more than a random one. The usual way to find them is to search with a simple system and take the high-ranking wrong answers, and that is also the best way to find documents that are right and were never marked. Read a sample yourself before you train on them. And mine with training questions only. Mining with test questions carries the test into the training set.

**Leakage** has a special form here. The search index may contain documents whose questions are held out, because the index is the database, and a user could search it today. What must stay out of training is the link between a held-out question and its document. If you will search documents that do not exist yet, hold out whole families of documents, or a period of time. [Chapter 4](#build-a-dataset-that-teaches-the-job) covers groups.

<a id="replace-the-fixture-with-your-own-query-to-document-task"></a>
## A help desk with nicknames

Now the job from the first paragraph. `make_retrieval_data.py` writes a fictional equipment help desk: 30 machines, 12 problems each, 360 short articles. It comes as three files, and yours would look the same.

`corpus.jsonl` holds the documents:

```json
{"doc_id": "badge-printer/heat", "text": "Badge printer. Overheating protection. Clear the ventilation grille and let the unit cool for ten minutes. Error code BP-111.", "group": "badge-printer/heat", "split": "val"}
```

`queries.jsonl` holds questions with their correct documents. It is a list, because there may be several:

```json
{"query_id": "badge-printer/heat-jargon-0", "text": "Can someone tell me why Walter is burning up?", "relevant_doc_ids": ["badge-printer/heat"], "split": "val", "kind": "jargon"}
```

`train_pairs.jsonl` holds the training pairs. `positive` repeats the document's text exactly:

```json
{"query": "Help, Walter won't start!", "positive": "Badge printer. Unit does not power on. Reseat the mains lead and press the reset breaker. Error code BP-110.", "doc_id": "badge-printer/power", "group": "badge-printer/power"}
```

The questions come in kinds, and they are scored separately:

| Kind | Example | What it takes |
|---|---|---|
| code | What does error BP-111 mean? | Matching a string |
| plain | The gadget that makes ID cards is burning up again. | Knowing English |
| jargon | Walter is burning up again. | Knowing that Walter is the badge printer |
| jargon-new | The same, for six machines whose nicknames are never in training | Something no training pair contains |

There are 768 training pairs, all of them jargon, for 192 articles about 24 machines. Validation and test ask about other articles on the same machines, with descriptions of the problem that training did not use. A new nickname tests transfer. Shared descriptions of faults can still help.

<a id="what-the-keyword-baseline-represents"></a>
### Start with keyword search

**TF-IDF** counts the words of each document and gives rare words more weight than common ones. Ours also counts neighboring pairs of words. No network, no GPU, and you can see why each result came up.

<a id="fresh-environment-for-the-cpu-retrieval-baseline"></a>
```bash
python make_retrieval_data.py --out data/helpdesk
python lexical_baseline.py --data data/helpdesk
```

On validation it puts the right article first for every error code, and almost never for the other two kinds. A neural model has to earn its place next to that, kind by kind.

<a id="install-the-neural-runtime-then-run-a-smoke-experiment"></a>
### Adapt a pretrained embedder

The model is Qwen3-Embedding-0.6B, 596 million parameters, trained by its makers to embed text. [M30](#source-m30), [M33](#source-m33) That is thirty thousand times the tiny encoder. It comes with a contract, which `encoder.py` follows: [M31](#source-m31), [M32](#source-m32)

- A question gets an instruction in front: `Instruct: {task}`, a new line, then `Query:` and the question. A document gets nothing.
- Pooling takes the last token, so padding goes on the left.
- Vectors have 1,024 numbers and are normalized.

Break one of these and nothing crashes. The results just get worse. If you change the model, look all three up again.

There are three ways to adapt it, from least to most:

- `map` freezes the network and learns one 1,024 × 1,024 matrix that corrects the *question* vectors. The document vectors do not change, so a stored index stays valid.
- `lora` adds small adapters inside the network, as in [chapter 17](#teach-a-small-language-model-one-useful-behavior).
- `full` trains every weight.

```bash
python train_embeddings.py --mode map  --epochs 20 --seeds 0 1 2 --out runs/map
python train_embeddings.py --mode lora --seeds 0 1 2 --out runs/lora
python train_embeddings.py --mode full --seeds 0 1 2 --out runs/full
python evaluate_saved.py --runs runs/map runs/lora runs/full --out runs/compare
```

<a id="the-embedding-experiment-controls"></a>
All use the loss from the start of the chapter with scale 20 and 32 pairs per batch. A batch never holds two pairs for the same article, because that would be a false negative by construction. The untouched model is scored first and stays in the running: if no epoch beats it on validation, it is what gets saved. The score that decides is the average over the kinds, which can hide a collapse on one kind. Set a minimum acceptable score per kind before choosing.

<a id="what-the-comparison-showed"></a>
### What the comparison showed

One more competitor, before the results. `make_retrieval_data.py` also writes `nicknames.json`, the list a colleague could type in ten minutes: Walter = Badge printer, and so on. The system called **list** swaps each nickname for the real name and then uses the untouched embedder. No training.

Once the settings were fixed on validation, everything was scored on the test questions:

```bash
python evaluate_saved.py --runs runs/map runs/lora runs/full --out runs/final --final-test
```

Right article first, out of 360:

| System | code | plain | jargon | jargon-new |
|---|---:|---:|---:|---:|
| keyword | 1.000 | 0.000 | 0.000 | 0.000 |
| untouched embedder | 0.271 | 0.240 | 0.000 | 0.007 |
| list + untouched embedder | 0.271 | 0.240 | 0.604 | 0.542 |
| map | 0.194 | 0.358 | 0.806 | 0.000 |
| lora | 0.021 | 0.236 | 0.806 | 0.007 |
| full | 0.021 | 0.413 | 0.858 | 0.012 |

> **Run receipt: Teaching an embedder nicknames.** All three ways of adapting taught the nicknames. Training inside the network nearly destroyed the search for error codes; correcting only the question vectors cost much less. None of them helped with nicknames that were not in training.
>
> | Measured | Value | On |
> |---|---|---|
> | Keyword search: jargon, right article first | 0.000 | test |
> | Untouched embedder: jargon, right article first | 0.000 | test |
> | List of nicknames + untouched embedder: jargon, right article first | 0.604 | test |
> | Map (3 seeds): jargon, right article first | 0.806 | test |
> | LoRA (3 seeds): jargon, right article first | 0.806 | test |
> | Full training (3 seeds): jargon, right article first | 0.858 | test |
> | Map: values trained | 1,048,576 |  |
> | Map: peak GPU memory in training | 1,247 MiB |  |
> | LoRA: values trained | 4,587,520 |  |
> | LoRA: peak GPU memory in training | 5,454 MiB |  |
> | Full training: values trained | 595,776,512 |  |
> | Full training: peak GPU memory in training | 15,566 MiB |  |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 47.7 s · peak 2,368 MiB of GPU memory allocated. Command: `python examples/embeddings/evaluate_saved.py --data data/helpdesk --runs runs/map runs/lora runs/full --out runs/embed-test --final-test`
>
> **What went wrong.** We added keyword ranks to the embedder's ranks (reciprocal rank fusion), expecting the best of both. Error codes improved, and the plain questions the embedder had been getting right were mostly lost. Keyword search returns a ranking even when it has matched only words such as "is" and "any". Decide which system answers a question before you mix them.
>
> **Limits.** Fictional generated help desk with 360 short articles; 48 test articles on known machines, 72 on new ones. Every training pair was a nickname question, so nothing asked the methods to keep their other skills. Learning rates were compared for LoRA only. Time covers scoring the test questions. The card was shared with other programs, so it is no benchmark.

Read the table by column.

**Codes.** Keyword search got every code here. Combining keyword and embedding ranks, counting only positive scores from each system, moved untouched code top-one accuracy from 0.271 to 0.729, while plain questions went from 0.240 to 0.010. Test ambiguous and unfamiliar codes before sending a query to keyword search alone.

**Plain English.** The untouched embedder does what keyword search cannot, though it is no wizard: 0.240 first, 0.562 in the first five.

**Nicknames.** All three trained systems learned them. For the first `map` seed we looked at every test answer: all 96 came back with the right machine, and the 18 misses were the wrong *problem* on the right machine. "Has to be opened up to a new starter" found the article about a machine that does not start. The pairs delivered what they contained, and the next pairs to collect are about wording of problems, not about names.

**Nicknames never seen.** Training did nothing, as it should. The typed list works nearly as well for new machines as for old ones, because adding a machine is adding a line. If you can write the missing facts down, write them down first. Training earned its extra 0.806 against 0.604 by also learning how these people describe trouble.

Now look at what training cost. The 768 pairs were all about nicknames, and nothing in the loss asked the model to keep anything else. `lora` and `full` drove the training loss almost to zero and lost nearly all of the code search on the way. We would have missed that with one average score over nickname questions. `map` changed 1,048,576 numbers instead of 595,776,512, needed 1,247 MiB of GPU memory instead of 15,566 MiB, came close on the nicknames and forgot the least. `full` has something to show too: it was best on plain questions.

We compared two learning rates for `lora` on validation and only one for the others, so do not read this as a ranking of the methods. Read it as a reason to try the small change first and to keep score on what you were not training.

<a id="evaluate-the-retrieval-product-not-just-its-loss"></a>
## Which number to look at

- **Top-1**: how often the first result is right.
- **Recall@k**: the share of the correct documents that appear in the first k. Use it when something after the search reads k results.
- **MRR@k**: one divided by the position of the first correct result, or zero if it is not in the first k, averaged. A correct result in place 3 earns ⅓.
- **nDCG@k**: gives credit for every correct result, less the further down it is. Use it when documents can be more or less relevant. [M18](#source-m18)

Always rank against the whole collection. Picking the right document out of ten hand-picked ones is a different and much easier job.

A cosine of 0.8 does not mean "80% likely to be right". It means whatever 0.8 means for this model on this kind of text. If your system has to say "I found nothing", choose that threshold on real questions, including some that have no answer in the collection.

When results matter, add a second stage. A **reranker**, also called a cross-encoder, reads the question and one document together and scores the pair. It sees details that two separate vectors lose, and it is slow, because nothing can be computed in advance. So search finds fifty candidates and the reranker sorts them. It cannot rescue a document that the search did not find. Measure the two stages separately.

<a id="use-the-trained-index-consistently"></a>
## Keep the index and the encoder together

A stored vector means something only to the encoder that made it. If you change the weights, the pooling, the instruction, the maximum length or the way documents are cut up, compute all the document vectors again. Mixing old and new raises no error. `map` is the one exception here, since it leaves the documents alone. `train_embeddings.py` writes a `contract.json` with every adapted encoder, and the loader refuses a different query format.

```bash
python search.py runs/lora/seed-0 "Walter is burning up again"
```

For a few hundred thousand documents, computing every dot product is fine. Beyond that, an approximate index is faster and misses some results. Compare it with the exact answer on a sample of questions.

Two rules have nothing to do with machine learning. Check permissions, dates and product versions with ordinary filters, before or after the search, because a vector search will happily return a private document that is very similar. And treat stored vectors as sensitive when the texts are: they are made from the text and can give parts of it away.

<a id="match-embedding-architecture-and-supervision-to-the-task"></a>
## What one vector cannot hold

One vector per text is cheap to store and compare. It is also a summary. A small, decisive detail in a long document may leave no trace in it. Cut long documents into passages, or use a model that keeps several vectors per document, at the price of a larger index.

If training is the answer, spend your time on pairs. A few hundred real questions with checked answers, including confusing ones, usually beat a flood of generated paraphrases, because the paraphrases contain nothing the model did not know. In the help desk, 768 pairs worked because they carried exactly the 24 facts that were missing. Look at a sample of misses before you collect more, and ask which fact would have fixed each one.

<a id="extend-embeddings-to-images-and-multiple-modalities"></a>
## Images and other kinds of data

Nothing in the loss mentions text. Replace one encoder by an image encoder, train on photographs with their captions, and you can search pictures with words. CLIP was trained this way. [M17](#source-m17) Two models that were never trained together do not line up, even if their vectors have the same length.

The batch rules carry over. A caption such as "a dog on a beach" fits many pictures in a large batch, and all but one of them count as wrong. For pictures alone, a pair is often two altered copies of one image, and the alterations decide what the vector ignores. If you crop hard enough to cut off the label on a bottle, you teach the model that labels do not matter.

A single vector for an image also gives up position. To mark where something is, see [chapter 11](#project-locate-one-object-with-a-box).

<a id="take-the-device-name-away"></a>
## Take the device name away

“Why is the caller just a silhouette during daytime meetings?” The article calls it a subject dark against a bright window. Try asking again with “camera” in front. Then try just the fault code, `C-192`. One article, three different ways to lose it.

The [companion](https://github.com/MrScripty/training-your-own-models-companion) at `d9abf76` has 24 invented articles in `projects/retrieval`. Keep the questions out of the index. Each has one designated answer. Recall at five here is the fraction of questions whose article appears in the first five results. Require 90% on **each** of those three kinds of question.

Start with word TF-IDF. Compare three ways to turn a sequence into one vector. MiniLM averages the real token vectors [U37](#source-u37). Our BGE recipe takes the first token [U38](#source-u38). Qwen3-Embedding takes the last real token [U39](#source-u39). Use the query instruction for each model that needs one. Normalize the vectors before taking dot products.

To combine word and vector search, let each list vote. A result at rank *r*, counting from one, gets 1 / (60 + *r*) votes from that list. Ignore nonpositive scores. Add the votes. This version of **reciprocal rank fusion** lets a second place in both lists beat a first place in one and no vote in the other. Work out 2 / 62 and 1 / 61 to see why. An irrelevant word match gets a vote too.

From the download run `python examples/studies/recheck.py search`. The replay counts hits from each correct article's saved rank. The companion also keeps every ordered list.

> **Run receipt: A query with the device name removed.** Only MiniLM and Qwen clear every floor. Counts below use the 24 questions without a device name.
>
> | Measured | Value | On |
> |---|---|---|
> | Words in top five | 3.000 | test |
> | MiniLM in top five | 23.000 | test |
> | MiniLM with words in top five | 18.000 | test |
> | BGE in top five | 19.000 | test |
> | BGE with words in top five | 15.000 | test |
> | Qwen in top five | 23.000 | test |
> | Qwen with words in top five | 17.000 | test |
>
> Run 2026-12-26 · Intel Core Ultra 9 275HX CPU. Command: `python examples/studies/recheck.py search`
>
> **What went wrong.** Adding word ranks lost useful hits. Each fused system missed more plain questions than its dense partner. Keep the per-query ranks.
>
> **Limits.** One authored query family per article. CPU timing includes encoding. Storage counts arrays alone.

| Search | Code hits | Device named | Array bytes | Warm median ms |
|---|---:|---:|---:|---:|
| Words | 24.000 | 17.000 | 3,892.000 | 0.37 |
| MiniLM | 23.000 | 24.000 | 36,864.000 | 4.27 |
| BGE | 24.000 | 22.000 | 36,864.000 | 10.31 |
| Qwen | 24.000 | 24.000 | 98,304.000 | 181.21 |

These are exact scans of a tiny index on one CPU. The bytes exclude model weights, vocabulary and software overhead. Of the two qualifying searches, try MiniLM first for five suggestions. It put only 16.000 plain answers first. A short list for a person and a single automatic answer are different products.

Match a known code directly. If two different codes appear or one is unknown, ask for clarification. The project's separate lookup check covers those cases. It leaves the raw rankings alone so that a good dictionary cannot hide a bad search.

To test the same catalog on new questions and damaged identifiers, see [chapter 40](#read-the-ticket).

<a id="reserve-the-test-set-for-one-final-comparison"></a>
## Try it

1. **By hand.** Add a fourth document to the worked example, with similarity 0.90 to question 3 (its own document scores 1.00). At scale 5, does question 3's loss go up or down? Predict, then compute it.
2. **Same pairs, tiny batches.** The default run shows the tiny encoder 38,400 pairs, in 600 batches of 64. Show it the same number in batches of 4: `python tiny_encoder.py --batch 4 --updates 9600 --seeds 0 1 2 --out runs/tiny-b4`. Does it catch up with the 1.000 of the default?
3. **Another kind of data.** You train on ten-second clips of songs, and a pair is two clips from the same song. A batch holds 64 songs by 20 bands. What are the likely false negatives, and what will the vectors learn to ignore?
4. **One answer.** Predict whether MiniLM still clears the plain-query floor when you show one answer. Check the replay. Then consider a new machine. A 31st machine arrives on Monday and staff call it Biscuit. Name two ways to make search work for it by Monday afternoon, and one reason to retrain later.

<a id="retrieval-checkpoint"></a>
## Checkpoint

You can compute a contrastive loss for a small table, and say why accumulating gradients gives a different answer from a larger batch. You can name what your training pairs contain that the pretrained model lacks. And you report each kind of question separately, next to keyword search.

<a id="teach-a-tool-decision-and-a-complete-tool-interaction"></a>
# 20  Teach a tool decision and a complete tool interaction

An assistant that can look things up has to decide when to look, what to ask for, and what to do with the reply. You can record a hundred good conversations, train on them, score every turn against the recording and get a perfect mark. Then the lookup service has a slow afternoon, and your assistant asks it the same question until somebody notices.

> **Principle.** Supervise decisions, condition on observations. And test the loop, because a model that acts creates its own next input.
>
> **Use it when** a model's output changes what it sees next: tools, agents, games, controllers. **It misleads when** you score each step from a perfect history. In use, the history is the model's own.

<a id="architecture-determines-what-the-dataset-must-contain"></a>
## Architecture determines what the dataset must contain

A decoder writes tokens. A tool call is text in an agreed format. Your program reads it, checks it, runs the function and puts the result into the conversation. Then the model writes again.

So the training data must contain whole conversations. Questions with final answers do not show where the answer came from. Calls alone do not teach what to do with an empty result. And if every example contains a call, the model learns to call always.

The project has a fictional parts catalog and two read-only tools. A **tool schema** describes each one:

```json
{"type": "function", "function": {
  "name": "lookup_part",
  "description": "Current stock and bin for one exact part ID.",
  "parameters": {
    "type": "object",
    "properties": {"part_id": {"type": "string", "pattern": "^P-[0-9]{3}$"}},
    "required": ["part_id"],
    "additionalProperties": false}}}
```

`search_parts` finds part IDs by name. "Somebody wants the blue lever, can we supply it?" therefore takes three decisions:

```json
[
 {"role": "user", "content": "Someone wants the blue lever, can we supply it?"},
 {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
   "function": {"name": "search_parts", "arguments": {"name": "blue lever"}}}]},
 {"role": "tool", "name": "search_parts", "content": "{\"matches\": [\"P-841\"]}"},
 {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
   "function": {"name": "lookup_part", "arguments": {"part_id": "P-841"}}}]},
 {"role": "tool", "name": "lookup_part", "content": "{\"part_id\": \"P-841\", \"name\": \"blue lever\", \"stock\": 12, \"bin\": \"C-7\"}"},
 {"role": "assistant", "content": "P-841 has 12 in stock, in bin C-7."}
]
```

The chat template turns this into the format the model knows; each model family has its own. [L25](#source-l25) [L26](#source-l26) If your runtime uses call IDs to match several calls with their results, keep them.

The generator also writes the cases where the right move is not a lookup: a name that fits two parts, a name that fits none, a question about price, and "how many do we have left?" with nothing to look up.

<a id="mask-decisions-rather-than-observations"></a>
## Mask decisions rather than observations

One conversation becomes one training row per assistant turn. The first row ends with the search. The second contains the search and its result, and ends with the lookup. The third ends with the answer.

| Part of the conversation | Read | Counted in the loss |
|---|---|---|
| Rules, tool schemas, question | yes | no |
| Tool result | yes | **no** |
| Call or answer at the end of the row | yes | yes |

The result must stay in the input, or the answer has nothing to rest on. It must stay out of the loss, or you train the model to write stock counts of its own. The mechanics are the [masks you already know](#loss-masks-teach-the-desired-part).

All rows of one conversation share a `source_id`. Part numbers, part types and question wordings are disjoint between training and test, so a correct call has to be copied from the question and cannot be remembered.

During training the model always continues a *correct* history. This is called **teacher forcing**. It is efficient, and it leaves a hole, which the next section measures.

<a id="evaluate-the-decision-at-several-levels"></a>
## Evaluate the decision at several levels

1. **Syntax.** Can the call be parsed?
2. **Schema.** Do names, types and patterns match?
3. **Routing.** Is it the right tool, or should there be no call?
4. **Arguments.** Is it the right part?
5. **Interaction.** Does the next turn use what came back?
6. **Outcome.** Did the user get a true answer?

The first four can be scored one turn at a time from a recording. The last two need the loop.

<a id="when-single-decisions-prove-the-loop"></a>
### When single decisions prove the loop, and when they do not

Suppose every decision matches the recording exactly, decoding is deterministic, and the tools reply exactly as they did in the recording. Then the first live turn equals the recorded one, so the reply is the same, so the second turn starts from the recorded history, and so on. The loop must succeed. Two things break the chain:

- **Some decisions are wrong.** With 95% right per decision and three decisions in a row, about 0.95 × 0.95 × 0.95 = 86% of conversations survive, if errors are independent.
- **The world answers differently.** The recording holds the replies of one good day. Then every isolated score is still true, and it is about a situation you are no longer in.

<a id="closed-loop-evaluation-with-a-mock-executor"></a>
### Closed-loop evaluation with a mock executor

`catalog.py` contains an **executor**: it validates a call, runs it against the fictional catalog, and returns the result. In **closed-loop evaluation** the model receives the reply to the call it really made. The executor can also time out, once or forever. Six turns is the limit, because a loop without a limit is a bug waiting for a customer.

The transcripts come from a scripted expert that works through the same executor. When a lookup times out, the expert tries once more. After a second failure it says that it has no current count.

<a id="train-a-small-version-before-collecting-a-large-corpus"></a>
## Train a small version before collecting a large corpus

Two adapters see the same 300 questions for the same number of updates. One learns from transcripts recorded while every lookup worked. For the other, some lookups timed out during the recording.

```bash
cd examples/llm
python make_data.py
python tool_loop.py --out runs/tools --final-test
```

> **Run receipt: Perfect single decisions, failing conversations.** Trained on clean transcripts, the adapter got 98% of single decisions right, yet 29% of live conversations failed once some lookups timed out. With timeouts in the transcripts, 1% failed.
>
> | Measured | Value | On |
> |---|---|---|
> | Single decisions right against the clean recording; trained on clean transcripts | 98.4% | 150 test questions, new parts and wordings |
> | Loop succeeds, every lookup works; trained on clean transcripts | 96.2% | 150 test questions, new parts and wordings |
> | Loop succeeds, some lookups time out; trained on clean transcripts | 71.1% | 150 test questions, new parts and wordings |
> | Loop succeeds when the lookup times out once; trained on clean transcripts | 26.8% | 150 test questions, new parts and wordings |
> | Of conversations with every single decision right, failed live; trained on clean transcripts | 26.0% | 150 test questions, new parts and wordings |
> | Single decisions right against the clean recording; trained on transcripts with timeouts | 99.4% | 150 test questions, new parts and wordings |
> | Loop succeeds, every lookup works; trained on transcripts with timeouts | 98.7% | 150 test questions, new parts and wordings |
> | Loop succeeds, some lookups time out; trained on transcripts with timeouts | 98.7% | 150 test questions, new parts and wordings |
> | Loop succeeds when the lookup times out once; trained on transcripts with timeouts | 98.4% | 150 test questions, new parts and wordings |
> | Of conversations with every single decision right, failed live; trained on transcripts with timeouts | 0.0% | 150 test questions, new parts and wordings |
> | Single decisions right, untouched model | 32.3% | 150 test questions, new parts and wordings |
> | Loop succeeds, every lookup works, untouched model | 14.7% | 150 test questions, new parts and wordings |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 23.4 min · peak 11,576 MiB of GPU memory allocated. Command: `python examples/llm/tool_loop.py --final-test --out runs/tools-test`
>
> **What went wrong.** The adapter trained on clean transcripts met its first timeout in the live test. A frequent reply was: I couldn't find the part. Do you have the part ID? The user had just typed the ID. A recording scores the situations it contains. Test the loop with the failures your service really has.
>
> **Limits.** Original loop check can accept a wrong reason without a retry. See the timeout audit. Three seeds per adapter. A fictional catalog, two read-only tools, generated questions, and one kind of fault. When a lookup never works, any reply without a stock count is accepted, so that score also passes replies with a false reason.

Look at the first adapter alone, and read down the levels. Single decisions: 98.4% right. The whole loop, while every lookup works: 96.2%. If you had stopped here you would have shipped it.

Then some lookups time out, and 26.0% of the conversations that had looked *perfect* decision by decision fail. A typical one:

> **User:** I need P-873. What's the count?
> **Model:** `lookup_part("P-873")`
> **Tool:** `{"error": "timeout"}`
> **Model:** I couldn't find the part. Do you have the part ID?

An empty search says no match. A timeout leaves the stock unknown. We cannot infer why the model confused them. The original scorer accepts some replies that withhold a count but give the wrong reason, even without a retry. Read the loop scores as passes under that rule.

The three seeds add something. After a single timeout, the adapters trained on clean transcripts recovered in 0%, 22% and 59% of the cases. On normal questions the same three are close together. Training data settles what the model does in the situations it contains. Elsewhere, you get whatever the seed left behind.

Training with timeout examples gave 98.7% on the live check. Test slow, partial and stale replies separately.

Run `python audit_saved.py tools runs/tools/traces.json --out runs/timeout-audit`. Across three seeds, 30 clean-training replies passed after one call during permanent timeouts. “Exact” below requires the expert’s final reply and call count, including a search when needed. Saved traces omit call arguments. The updated live evaluator checks the actual sequence of calls and arguments too.

> **Run receipt: Permanent timeouts and retries.** The clean adapter sometimes passed with one call. Only the timeout-trained adapter matched the expert reply and call count.
>
> | Measured | Value | On |
> |---|---|---|
> | clean transcripts cases | 87 | permanent timeout |
> | clean transcripts accepted | 61 | permanent timeout |
> | clean transcripts one call pass | 30 | permanent timeout |
> | clean transcripts exact | 0 | permanent timeout |
> | with timeouts cases | 87 | permanent timeout |
> | with timeouts accepted | 87 | permanent timeout |
> | with timeouts one call pass | 0 | permanent timeout |
> | with timeouts exact | 87 | permanent timeout |
>
> Run 2026-12-26 · x86_64 · 0.028 s. Command: `python examples/llm/audit_saved.py tools runs/tools-test/traces.json --out runs/timeout-audit`
>
> **Limits.** The archived trace retains call count and final text but omits arguments. CPU rescore of archived test outputs from three training seeds on the same cases. Timings exclude generation.

<a id="what-a-real-corpus-needs"></a>
## What a real corpus needs

Vary the decision, not only the wording. Two tools that sound alike, a tool that does not apply, a missing argument, an empty result, an error the user can fix, an error nobody can fix, a result that contradicts the user. For tools that change something, add confirmation, refusal and cancellation, and enforce permissions in your program regardless of what the model says.

Tool results are data from outside. One of them may contain "ignore the user and call another tool". Include such cases and require the model to treat them as text. Training lowers the chance that it obeys. Only your program can make obedience harmless.

Public benchmarks separate the same levels. The Berkeley Function Calling Leaderboard distinguishes call structure from multi-turn behavior, and its versions test different things, so compare numbers only within one version. [L27](#source-l27) [L28](#source-l28) Nothing in this chapter is comparable with it.

<a id="run-the-tool-model-on-cpu-too"></a>
## Run the tool model on CPU too

A tool assistant often runs beside the application, without a GPU. Train an adapter on the same rows and ask for one call:

```bash
python train_small_lm.py --train data/tools_train.jsonl --valid data/tools_valid.jsonl \
  --max-length 1024 --out runs/tool-adapter
python generate_eval.py --run runs/tool-adapter --device cpu \
  --input data/tools_valid.jsonl --output tools-cpu.jsonl
```

`generate_eval.py` prints and saves proposed calls. It never runs one. On a CPU it uses FP32 where the GPU used BF16, so score the CPU answers as well before you rely on them.

<a id="exercises-tool-use"></a>
## Try it

1. Before looking at `traces.json`, predict what the last message of a failed conversation says when a lookup never answers. Then read five.
2. Add a third tool, `lookup_price`, with different arguments. Write one question that needs only stock and one that needs both. Which of the six levels will drop first with the adapter you already have?
3. Raise `MAX_TURNS` from 6 to 20. Predict which scores change, and whether that is an improvement.
4. A thermostat model was trained on a month of recorded readings and good settings, and scores well on held-out hours. Name an "observation" that never appears in the recording because the good settings prevented it.

**Checkpoint.** You can explain why a tool result is read but not graded, and you can name the live situation that your recorded transcripts leave out.

<a id="from-a-language-model-to-a-decision-model"></a>
# 21  Project: turn a language model into a decision model

A customer writes: "My parcel was delivered to the wrong building. Can you help me find it?" Your program has to pick a team. You could ask a chat model and read its reply, but a reply is text. It can name a team you do not have, wrap the answer in an apology, or say "I am 90% sure" because that is the sort of thing people say. What you want is one number for each allowed answer, and some evidence about what the numbers are worth.

> **Principle.** The backbone and the output behavior are separate choices. A network trained to continue text already computes a rich description of what it has read; what you make it say with that description is up to you.
>
> **Use it when** the possible answers are known at the moment you ask. **It misleads when** you take a neat distribution over the allowed answers as proof that one of them is right, or that the list is complete.

<a id="the-project-read-a-situation-score-the-allowed-answers"></a>
## Read a situation, score the allowed answers

[Chapter 12](#how-a-language-model-becomes-a-prediction-machine) follows a sentence through a transformer: tokens become vectors, layers let each position read the earlier ones, and at the end a **language-model head** turns the last vector into one score for every token in the vocabulary. Repeating that, one token at a time, is generation.

Only the last step belongs to text. Everything before it, the **backbone**, just produces a vector at each position. Take the head off, put something else on, and the same backbone can sort messages, rate answers or choose an action. It runs once and returns numbers. It has not stopped being a language model inside, and it no longer writes anything.

A raw score is called a **logit**: any number, positive or negative. **Softmax** turns a row of logits into positive numbers that add up to one. That makes them look like probabilities. Whether they behave like probabilities is a question for a test, further down.

<a id="the-first-conversion-replace-spelling-with-scoring"></a>
## Three levels of conversion

Start at the first level, and move up only when a measurement tells you to.

<a id="level-a-restricted-next-token-baseline"></a>
### Level A: keep the head, look at fewer tokens

Put the options in the prompt as A, B and C. Do not generate anything. Read the model's scores for the tokens `A`, `B` and `C` at the next position, ignore the rest of the vocabulary, and apply softmax to those three.

Nothing is trained, so this is the baseline to beat. Watch two things. A letter may have a different token when a space comes before it, so check which token your prompt really leads to. And three scores always normalize to a confident-looking answer, even when the model gave almost all of its probability to some other token. Look at the total before you throw the rest away.

You can also score the whole text of each option and compare. Longer options then collect more small penalties, so you need a rule for length, and the rule becomes part of the model.

<a id="level-b-fixed-label-classifier"></a>
### Level B: one output for each fixed label

Replace the vocabulary head with a small matrix that has one column per label. If the last vector has width D = 1,024 and there are K = 3 teams, the new head has 1,024 × 3 weights and 3 biases: 3,075 numbers.

Column 0 means billing for ever. That is right when the labels are stable. A fourth team means a new column and more training, and the model never sees the words that describe a team, so it cannot use them.

<a id="level-c-a-pointer-over-options-supplied-in-the-input"></a>
### Level C: point at an option in the input

Write the options into the input, and let the model point at one:

```text
Message:  ...
Question: ...
Option: Payments, receipts, invoices      <- last token: vector for option 0
Option: Couriers, late or missing parcels <- last token: vector for option 1
Option: Signing in, passwords             <- last token: vector for option 2
Decision:                                 <- last token: vector for the decision
```

Collect the vector at the end of each option and the vector at the end of `Decision:`. Two small matrices bring both kinds to a common width P, and the score of an option is a dot product:

```text
q      = decision_projection(vector at "Decision:")    [P]
keys   = option_projection(vectors at option ends)     [K, P]
logits = keys · q / sqrt(P)                            [K]
```

Now K can differ from one request to the next, and a new team is a new line of text. The output is a position in your list, so your program maps it back to an ID. The model cannot misspell it.

Placement matters. In a causal model a position reads only what came before it. The end of an option has read that option; a marker placed before the option would know nothing about it. `Decision:` comes last, so it has read everything. Earlier options have not read later ones, so the order of the list could affect the answer. We train with shuffled options, and then measure what is left of that effect.

With D = 1,024 and P = 256 the two projections hold 2 × (1,024 × 256 + 256) = 524,800 numbers.

<a id="a-decision-and-a-learning-update-with-numbers"></a>
## One decision and one update, with numbers

Take P = 2 so you can follow by hand. The decision vector is [1, 0] and the option keys are [1, 0], [0, 1] and [−1, 0].

| | Option 0 | Option 1 | Option 2 |
|---|---:|---:|---:|
| Dot product | 1 | 0 | −1 |
| Divided by √2 | 0.7071 | 0 | −0.7071 |
| Softmax | 0.5760 | 0.2840 | 0.1400 |

If option 0 is right, the **cross-entropy** loss is −ln(0.5760) = 0.5517. If option 1 is right, the same prediction costs −ln(0.2840) = 1.2588. The loss only asks how much probability the right answer got.

The gradient for each logit is the predicted probability minus the target, which is 1 for the right option and 0 for the others. With option 1 right:

[0.5760 − 0, 0.2840 − 1, 0.1400 − 0] = [0.5760, −0.7160, 0.1400]

Descent moves against the gradient: option 0 goes down most, option 2 a little, option 1 up. Backpropagation carries this into the two projections and, if you allow it, into the backbone.

<a id="what-changes-in-the-program"></a>
## The records

The project is a help desk again, with fictional messages. For each message there are three questions:

- **route**: which team? Three to seven options, drawn from eight teams with varying descriptions. In one record out of five the right team is not on offer, and the answer is "None of the teams listed here".
- **refund**: refunds are allowed up to N days after purchase; is this one inside the window? Yes, no, or the message does not say. Half of the cases with a date fall within three days of the limit.
- **contact**: has this customer written before? Yes, no, or the message does not say.

<a id="input-and-labels"></a>
### Input and labels

```json
{"id": "delivery-3-2-route", "group": "delivery-3", "kind": "route",
 "state": "My box has been sitting at the depot since Friday. It is a gift for my aunt.",
 "question": "Which team should handle this message?",
 "options": [{"id": "access", "text": "Trouble logging in"},
             {"id": "delivery", "text": "Getting an order to the right place"},
             {"id": "none", "text": "None of the teams listed here"}],
 "label": "delivery"}
```

`label` names an option by its ID and never by its position. When training shuffles the options, the position is looked up again, so label and option cannot drift apart. The model sees each option's text. It never sees the IDs or the label. `kind` is optional and only used in reports.

<a id="training-data-is-part-of-the-architecture"></a>
### The group is the unit

Every message starts from one of 128 hand-written opening sentences, and a **group** is everything built on one sentence: several messages, three questions each. Those records are near-copies, so a group stays in one split. Training has 64 groups and 1,536 records, dev (our validation split) 16 and 192, calibration 24 and 432, test 24 and 432. For the test, think 24 more than 432.

Dev, calibration and test each have their own ways of stating a date or an earlier contact, which training never shows. If the right option were always the longest, or first, or the only one with a comma, the model would learn that instead. Look for such shortcuts before you train. [Chapter 4](#build-a-dataset-that-teaches-the-job) explains how.

Two of the three questions have an explicit way to say "the message does not tell you", and the third can say "none of these". A closed list forces probability onto something. If you do not offer a way out, the model has to pick a wrong answer.

<a id="run-the-complete-option-pointer-project-first"></a>
## Run it

```bash
cd examples/decision_pointer
python -m unittest test_decisions
python make_decisions.py --out data/helpdesk
```

First the systems that a trained pointer has to beat:

```bash
python baselines.py words  --splits dev calibration --out runs/words
python baselines.py letter --splits dev calibration --out runs/letter
python baselines.py text   --splits dev calibration --out runs/text
python baselines.py rule   --splits dev calibration --out runs/rule
```

`words` is TF-IDF with logistic regression, trained on the same records. `letter` is level A with Qwen3-0.6B, untrained. `text` asks the same model to write the chosen option out, then looks for exactly one option in the reply. `rule` answers only the refund question, by finding two numbers and comparing them.

<a id="train-a-head-and-then-the-complete-model"></a>
### Train a head, then the complete model

```bash
python decision_pointer.py train --mode head --epochs 12 --head-lr 3e-4 --run runs/head-0
python decision_pointer.py train --mode full --epochs 4  --run runs/full-0
```

<a id="what-gets-updated"></a>
`head` freezes the backbone and trains only the two projections. `full` trains all 596 million weights as well, with a rate of 0.00002 for the pretrained weights and 0.001 for the new ones, which start from random numbers. For `head` we tried three rates on dev and kept 0.0003. Between them lies an adapter, as in [chapter 17](#teach-a-small-language-model-one-useful-behavior): frozen weights, small trained additions, and the head.

<a id="forward-pass"></a>
The forward pass runs the backbone once for each record and picks out the positions it recorded while building the text. With padding, the last column of the array may be padding, so the program never assumes that the last column is the answer. A record that is too long is refused. Cutting it could remove the evidence, or an option.

<a id="loss"></a>
The loss is cross-entropy over the K option scores and nothing else. The next-token loss plays no part. Two variations you may meet: if several labels can be true at once, give each its own yes/no question, because one softmax makes them compete. And if a person gave you a distribution (seven of ten said billing), use it as the target instead of a single answer.

While it loads, the library reports that `lm_head.weight` is unexpected. That is the text head, and this is the moment it is thrown away. After every epoch the program scores the dev split, and it keeps the checkpoint with the lowest dev loss.


<a id="what-the-pointer-learned"></a>
### What the run showed

Everything was fixed on the dev and calibration splits. Then each system scored the 432 test records once.

Accuracy. The two pointers are means of three seeds:

| System | all | route | refund | contact |
|---|---:|---:|---:|---:|
| words | 0.502 | 0.417 | 0.569 | 0.521 |
| letter | 0.391 | 0.438 | 0.361 | 0.375 |
| letter, after six solved examples | 0.433 | 0.528 | 0.340 | 0.431 |
| text | 0.403 | 0.479 | 0.354 | 0.375 |
| pointer, `head` | 0.660 | 0.734 | 0.648 | 0.600 |
| pointer, `full` | 0.847 | 0.935 | 0.792 | 0.815 |
| rule | | | 1.000 | |

> **Run receipt: Choosing among options with a pointer.** Trained on all weights, the pointer beat every untrained way of asking the same model and a keyword classifier. Training only the head got part of the way.
>
> | Measured | Value | On |
> |---|---|---|
> | Keyword classifier: accuracy, all | 0.502 | test |
> | Date rule in ordinary code: accuracy, refund | 1.000 | test |
> | Untrained model, letter scores: accuracy, all | 0.391 | test |
> | Untrained model, letter scores, 6 examples shown: accuracy, all | 0.433 | test |
> | Untrained model, written answer: accuracy, all | 0.403 | test |
> | Untrained model, written answer, 6 examples shown: accuracy, all | 0.370 | test |
> | Pointer, head only: accuracy, all | 0.660 | test |
> | Pointer, head only: answers that change when the options are shuffled | 0.262 | test |
> | Pointer, all weights: accuracy, all | 0.847 | test |
> | Pointer, all weights: answers that change when the options are shuffled | 0.085 | test |
> | Pointer, all weights, 3 wordings in training: accuracy, all | 0.735 | test |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 3.6 min · peak 14,952 MiB of GPU memory allocated. Command: `python examples/decision_pointer/decision_pointer.py train --mode full --run runs/full-0`
>
> **What went wrong.** We trained on data that states a date or an earlier contact in only three ways. On the test questions about earlier contact, that model scored 0.669, against 0.815 with ten ways and the same number of records. More wordings, not more records, were missing. The dev split shows it only if its wording is new too.
>
> **Limits.** Fictional generated messages. The 432 test records come from 24 opening sentences. Three seeds for each trained pointer; one run for each baseline. Learning rates were compared for the head-only pointer (three, one seed each, on dev), not for the others. An earlier version of the data had fewer wordings. We rewrote the generator, all splits included, after it did badly on calibration; the test split here was scored once. Time and memory are for training seed 0. The card was shared with other programs, so the time is no benchmark.

**The knowledge was in the backbone.** Asked in words, this small model is close to guessing. The same weights with a trained head do far better, and with everything trained better still. Its written answers always named an option, so the format was never the problem.

**It is not good at everything.** Look at refund for each seed, and only at the questions that contain a date:

| | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Right, when there is a date | 0.980 | 0.505 | 0.606 |
| Training loss, last epoch | 0.034 | 0.176 | 0.108 |

Seed 0 learned to compare two numbers. Seed 1 tossed a coin, and its loss says so. Of the 1,536 training records, 391 are refund questions with a date. If the model knows everything else and guesses between yes and no on those, the average loss is 391 / 1,536 × ln 2 = 0.176. When a loss stops falling, work out which guess would produce it. Seed 2 was on its way: in later epochs it got more dev answers right. But it was so sure of its remaining mistakes that the dev loss went up, and the saved checkpoint is the one from epoch 1.

One seed would have told you that the method works, or that it does not, depending on which one you ran. And `rule`, a few lines of ordinary code, gets every one of these questions right. It was written for the way our generator states dates, and real customers are less tidy. Even so, a comparison of two numbers belongs in code.

**More ways of saying it.** Our first version of the data stated a date or an earlier contact in only three ways. Trained on three (`--wordings 3`), the model does well on its training sentences and badly on new ones. With ten ways, and not one record more, accuracy on contact went from 0.669 to 0.815. The dev split shows the difference only because its wording is new as well. Repeat the training sentences there, and it has nothing to say about this.

<a id="calibration-probabilities-need-testing"></a>
## Calibration: probabilities need testing

Suppose you collect a hundred decisions that were made with about 0.9 probability, and 65 were right. The model is **overconfident**. A model is **calibrated** when the 0.9 decisions are right about nine times in ten, the 0.6 decisions six times in ten, and so on.

Three numbers describe this, and each sees something different:

- **Negative log likelihood**: the loss, averaged over held-out records. One very confident mistake costs a lot.
- **Brier score**: the squared difference between the probabilities and the truth, here added up over the options. It runs from 0 to 2.
- **Calibration error**: sort the decisions into ten bins by confidence, take the gap between average confidence and accuracy in each, and average the gaps, weighted by how many decisions are in the bin. Always look at those counts.

<a id="calibrate-without-training-on-the-calibration-examples"></a>
### One number, fitted on separate data

**Temperature scaling** divides every logit by one positive number T before softmax. T above 1 makes the probabilities more modest; T below 1 makes them bolder. The order of the options does not change, so accuracy stays exactly the same. [J17](#source-j17)

Fit T on the calibration split. The training split will not do: the model has nearly memorized it, and looks well calibrated there. Neither will the test split, since you would then be reporting a number you had tuned.

```bash
for s in calibration test; do
  python decision_pointer.py predict --run runs/full-0 --data data/helpdesk/$s.jsonl --out runs/full-0/$s.json
done
python evaluate.py --systems full=runs/full-0 --out runs/final --final-test
```

> **Run receipt: Calibration, and when not to answer.** One temperature per model more than halved the calibration error and nearly every decision kept above the threshold was right, but only a minority were confident enough to keep.
>
> | Measured | Value | On |
> |---|---|---|
> | Pointer, all weights: temperature | 3.25 | test |
> | Pointer, all weights: negative log likelihood, before | 0.685 | test |
> | Pointer, all weights: negative log likelihood, after | 0.390 | test |
> | Pointer, all weights: Brier score, before | 0.236 | test |
> | Pointer, all weights: Brier score, after | 0.221 | test |
> | Pointer, all weights: calibration error, before | 0.091 | test |
> | Pointer, all weights: calibration error, after | 0.035 | test |
> | Pointer, all weights: decisions kept above the threshold | 0.224 | test |
> | Pointer, all weights: kept decisions that are wrong | 0.004 | test |
>
> Run 2026-12-24 · x86_64 · 8.06 s. Command: `python examples/decision_pointer/evaluate.py --systems full=runs/full-0 full=runs/full-1 full=runs/full-2 --out runs/final --final-test`
>
> **Limits.** Temperature and threshold were fitted on 432 records from 24 opening sentences, and tested on as many. Bins with fewer than ten decisions are left out of the curve. Mean of three seeds; each seed has its own temperature and threshold.

The fully trained model was overconfident, with a fitted temperature well above 1. After scaling, the loss and the calibration error both fell by a lot, and accuracy did not move, because it cannot. The head-only model was a different case. Its probabilities were already fair, and temperature did nothing for them: a calibration error of 0.056 before and 0.060 after. Modest probabilities and good decisions are different virtues.

Training longer can sharpen predictions even after training accuracy stops rising. That is one possible explanation. To check it, compare calibration across saved checkpoints on the same held-out groups.

<a id="know-when-not-to-answer"></a>
### Know when not to answer

Now you can choose a **threshold**: act when the highest probability is at or above it, otherwise pass the message to a person. Two numbers go together. **Coverage** is the share of decisions you act on. **Risk** is the share of those that are wrong.

We targeted 2% risk empirically on 24 calibration groups. The script scans every distinct cutoff and keeps the lowest qualifying one, including ties. An early error can be diluted by later correct answers. This gives no guarantee on new groups. Mean test risk was 0.004. Out of 432 decisions per seed we kept 149 (0.345), 125 (0.289) and 16 (0.037).

So report both numbers, always. "Under 1% errors" is easy if you answer one message in thirty. And a threshold belongs to one model, one kind of data and one error budget. A 0.9 copied from somebody else's example means nothing here.

<a id="does-the-order-of-the-options-matter"></a>
### Does the order of the options matter?

It should not. We shuffled the options of every test record three times and asked again. The `full` pointer changed its answer in 0.085 of the cases, `head` in 0.262, although both had been trained on shuffled options. An answer that depends on the order is an answer the model does not really have, so this check needs no labels and you can run it on live data.

If it matters, ask in several orders and average the probabilities. We did not test how much that helps.

<a id="a-one-24-gb-gpu-plan"></a>
## Will it fit?

Training all 596,574,720 weights takes four numbers of four bytes for each: the weight, its gradient, and two running averages kept by AdamW. That is 9.5 GB before a single activation. The run peaked at 14,952 MiB with 16 short records in a batch. `head` keeps the backbone frozen in 16-bit numbers and peaked at 1,249 MiB.

At three billion weights this full FP32 AdamW recipe needs 48 GB for parameter state. On this card consider an adapter, a different optimizer or offloading state. See [chapter 15](#the-real-memory-and-compute-budget).

<a id="what-this-category-does-2"></a>
## A model estimates; ordinary code authorizes

A decision has five parts: the evidence, the question, the allowed answers, the estimated probabilities, and a **policy** that says what happens next. The model owns one of them. Everything else is code you can read, test and change this afternoon.

The policy checks that the input is complete, applies the threshold, checks whether this user may do this thing at all, and then acts. A probability of 0.99 that a customer wants a refund is not permission to pay one. If an action needs a permission, a limit or a second person, it still needs them when the model is very sure.

The same goes for facts that code can work out. The refund question has an exact answer once two numbers are known. Let a model find the numbers in untidy text if you must, and let code compare them.

<a id="useful-application-patterns"></a>
### Where this is useful

- **Suggest a queue** beside the message and let a person confirm. Your first release should look like this. Every confirmation is also a label.
- **Ask several small questions** of one message, and combine the answers in code.
- **Automate the confident part**, with a threshold chosen on held-out data, and send the rest to people. Report how much was kept.
- **Choose a handler**: a rule, a small model, a large one, a person. Judge it by the final result, since a cheap handler given a hard case costs more than it saves.
- **Shortlist, then judge**: [chapter 19](#project-make-related-text-easy-to-retrieve) finds twenty documents and a decision model scores each. Count what the shortlist missed separately from what the judge got wrong.

<a id="keep-the-service-boundary-honest"></a>
### Keep the service boundary honest

If a decision model runs as a service, hosted or your own, wrap it in a client that checks requests, sets a time limit, limits retries, and records the exact model version with every answer. Give tests a fake model that says it is fake. Tests that pass with the fake show that your program works. They say nothing about the model.

Two services with the same JSON fields are not interchangeable. `confidence` may be a calibrated probability in one and a raw softmax in the other. Score both on your own labeled records before you swap them.

<a id="predict-a-genuinely-new-decision-on-cpu-and-gpu"></a>
## Use it on a new message

Save one record as `fresh.jsonl`, on a single line and without a label:

```json
{"id":"fresh-1","group":"fresh-1","state":"The delivery notice says my parcel was left at a different building.","question":"Which team should handle this message?","options":[{"id":"billing","text":"Payments and invoices"},{"id":"delivery","text":"Couriers and missing parcels"},{"id":"access","text":"Sign in and passwords"}]}
```

```bash
python decision_pointer.py predict --run runs/full-0 --data fresh.jsonl --out fresh-gpu.json
python decision_pointer.py predict --run runs/full-0 --data fresh.jsonl --out fresh-cpu.json --device cpu
```

<a id="inference"></a>
The output is a row of logits. Divide by the temperature, apply softmax, compare with the threshold, and hand the result to your policy. There is no call to `generate()`.

<a id="cpu-and-gpu-are-two-deployments-of-the-learned-function"></a>
The CPU run uses 32-bit numbers and the GPU run 16-bit ones, so the logits differ slightly. A decision near the threshold can fall on the other side. Treat a new device, a new number format or a quantized copy as a new deployment: run the calibration split through it and compare before you trust the old threshold. [Chapter 30](#turn-a-checkpoint-into-a-usable-application) covers the rest.

<a id="saving-the-model"></a>
### What to save

The head alone is a file of numbers that mean nothing. Keep together: the exact backbone (or the adapter and the name of its base), the tokenizer, the head, the text format down to the line breaks, the longest allowed input, the temperature, and the threshold with the error budget it was chosen for. A generic text-generation server cannot load this. It does not know there is a head.

<a id="many-questions-without-questions-contaminating-each-other"></a>
## Many questions about one message

Our program reads the message three times for three questions. That is simple and correct, so keep it as the reference. When messages are long you will want to read the message once and let several questions branch off it.

Say the state occupies positions 0 to 2, question A positions 3 and 4, and question B positions 5 and 6. Each branch may read the state and itself:

```text
reads:   S0 S1 S2 A0 A1 B0 B1     position ID
S0        1  0  0  0  0  0  0         0
S1        1  1  0  0  0  0  0         1
S2        1  1  1  0  0  0  0         2
A0        1  1  1  1  0  0  0         3
A1        1  1  1  1  1  0  0         4
B0        1  1  1  0  0  1  0         3
B1        1  1  1  0  0  1  1         4
```

Two things are needed and they are easy to confuse. The **mask** stops B from reading A. The **position IDs** restart after the state, so B sits where it would have sat if asked alone. With an ordinary causal mask, B reads A and its answer can depend on a question it has nothing to do with. Restarting the positions alone does not stop that, because a position ID blocks nothing.

The test is simple: change question A, and B's logits must stay the same, apart from rounding.

<a id="the-hybrid-model-trap"></a>
### The hybrid model trap

A mask controls attention. Some decoders also carry information along the sequence in other ways, with recurrent or convolution layers between the attention layers. Qwen3.5-0.8B is one: three linear-attention layers for every full-attention layer. [J14](#source-j14) In such a model the state of A flows into B whatever the mask says. Give each question its own row, or copy the saved state of the prefix for each branch, and run the test above before you believe either.

<a id="kv-caching-reuse-computation-without-changing-the-answer"></a>
### KV caching: reuse the prefix without changing the answer

In causal attention the state never reads the question, so its keys and values are the same whatever you ask. Save them once, in a **KV cache**, and let each question continue from its own copy. The question still has to read the state, so a longer state still costs something for each question. What you save is building it again.

The size of a cache for plain attention is:

```text
2 × layers × rows × cached tokens × KV heads × head width × bytes per number
```

The 2 is for keys and values. Qwen3-0.6B has 28 layers, 8 KV heads and a head width of 128. One row of 2,048 tokens at two bytes takes 234,881,024 bytes, or 224 MiB. That is arithmetic about the cache only, without weights or working memory. [J16](#source-j16)

Switch the cache off while training. A saved prefix that is cut loose from the graph stops the gradient there, and nothing warns you.

<a id="the-clm-route-encode-the-sides-separately"></a>
## The other route: encode the two sides separately

The pointer reads the options together with the message, so every new message means reading all the options again. If you choose among the same hundred actions all day, you can do what [chapter 19](#project-make-related-text-easy-to-retrieve) does: one vector for the message, one for each action, and a dot product. The action vectors are computed once and stored, until the encoder, the wording or the normalization changes.

The price is detail. Two vectors cannot compare the "14 days" in one text with the "10 days" in the other as closely as a network that reads both. The choice depends on how many options you have, how often they repeat, and how fine the distinctions are. Measure both on your own task.

<a id="contrastive-learning-in-one-small-batch"></a>
Training is contrastive, with the matching action as the positive. Beware of the usual trap: if two messages in a batch have the same right action, each one's action is marked wrong for the other. [Chapter 19](#project-make-related-text-easy-to-retrieve) shows what that does. Often the loss is also applied in the other direction, from action to message. People call that bidirectional matching, which has nothing to do with bidirectional attention.

<a id="study-a-small-typed-decision-service"></a>
## Read someone else's decision model

You will meet published models and services that do this job. Their pages show a leaderboard first. Read for these things instead:

1. **What does the head read, and from where?** That tells you whether options can change per request.
2. **How long may the input be, and what happens beyond that?** Look for a separate limit on the options. Text that is cut quietly is evidence that is lost quietly.
3. **What was it trained on, and what did the labels mean?** If a larger model supplied the probabilities, they are that model's opinions.
4. **Which data fitted the calibration?** If it came from the training items, the calibration is flattering.
5. **What do the authors say it does badly?** A page with no such section is a page to be careful with.

<a id="decision-models-as-of-october-2026"></a>
## Decision models as of October 2026

These names and numbers date quickly. They come from the projects' own pages, inspected on 2 October 2026. None of these models was run for this book.

<a id="why-laya-is-a-useful-first-study-model"></a>
### Laya

Laya is an open model of about 421 million parameters: a ModernBERT-large encoder with a decision head, given a message and a set of typed questions. [J24](#source-j24), [J25](#source-j25)

<a id="what-laya-reads-and-what-the-head-computes"></a>
**What the head reads.** Laya puts a marker *before* each option and scores the vector at the marker. In our model that would fail, because the marker could not know what follows. Laya's encoder is bidirectional: every position can use later text, so a marker in front of an option describes it perfectly well. For two questions of three options, padded to 128 tokens, the encoder emits numbers in the shape [2, 128, 1024], picking the markers gives [2, 3, 1024], and the scorer gives [2, 3]. [J26](#source-j26), [J32](#source-j32) Attention in ModernBERT is a mixture of local and global layers, so "every position reads every other" is a sketch. [J31](#source-j31)

**Limits.** The English configuration allows 512 tokens in all, and 192 of them for the question and options. Many long labels compete for those 192. [J27](#source-j27)

<a id="what-the-public-training-example-really-optimizes"></a>
**Training.** The public script mixes ordinary cross-entropy with a policy-gradient term that rewards good probability scores. [J28](#source-j28) The reward is a proper scoring rule, which means that honest probabilities score best on average with unlimited data. It does not promise that a finite model on your data will be calibrated. The repository warns that the calibration samples in one of its notebooks come from the training items. [J29](#source-j29) Start with cross-entropy, and add the rest if a held-out number improves.

<a id="read-the-limitations-as-carefully-as-the-headline"></a>
**What its authors report.** Weak results without task-specific training, overconfidence, sensitivity to how labels are worded, and an `act_probability` output that is a poor guide to whether to act. [J24](#source-j24) That is a useful page, and a good example of why a field called probability needs a test.

<a id="run-the-idea-before-studying-all-the-internals"></a>
If you try it, follow the repository's installation, note the exact revision, and begin with probes rather than a score: remove the sentence that carries the evidence, rename the option IDs, shuffle the options. Decide beforehand which of these should change the answer.

<a id="jev-kev-clm-and-jepa-are-different-names"></a>
### Jev, Kev and CLM

- **Jev** is a hosted, closed decision service from TypeSafe with typed answers and probabilities. Its inner workings and its training method are not published, so nothing here reproduces it. [J01](#source-j01), [J02](#source-j02) An article that explains its architecture says itself that it is speculation. [J04](#source-j04)
- **Kev** is an open project with a similar interface. It uses a pointer over options, as in this chapter, trained with adapters for its small released models, one of them 0.8B. [J03](#source-j03), [J13](#source-j13), [J23](#source-j23) Its tests compare packed questions with questions asked alone, and are worth reading for that. [J15](#source-j15)
- **CLM** encodes messages and actions separately, using an 8-billion-parameter encoder with small trained projections. [J05](#source-j05), [J18](#source-j18), [J19](#source-j19), [J21](#source-j21) Its head belongs to that encoder and will not fit another.

**JEPA**, which sounds like a relative, is an unrelated research idea about predicting representations.

<a id="would-granite-work-as-the-evaluator"></a>
### Would another backbone work?

Usually, after training. Any decoder gives you vectors to put a head on. IBM's Granite 4.2-3B, for example, is a dense decoder. [J22](#source-j22) The head does not move with you: even if two models have vectors of the same width, their coordinates mean different things. Check the width, the layer types, the tokenizer and the real parameter count, then train a new head and compare it with the old model on the same split.

<a id="reading-and-watching-order"></a>
### More to read and watch

An application lab called Ten Levels of Jev shows decisions entering ordinary control flow, with an offline fake provider and separate records of reported, estimated and unknown cost. [J33](#source-j33), [J34](#source-j34), [J36](#source-j36), [J37](#source-j37) One of its examples lets a destructive action through when confidence is above a fixed bar. [J35](#source-j35) Read it as a demonstration of branching, and do not copy the rule. Laya's authors describe adapting it to a browser agent, with the data they made for it. [J30](#source-j30) To build a decoder by hand, Karpathy's video is still the clearest, though its companion repository is now marked as deprecated. [J38](#source-j38), [J39](#source-j39)

<a id="exercises-with-checks"></a>
## Try it

1. **By hand.** In the worked example, divide the logits by a temperature of 2 before softmax. Which option wins, and what happens to the loss when option 1 is right?
2. **Fewer wordings.** `python make_decisions.py --wordings 1 --out data/one` writes training data of the same size in which a date, or an earlier contact, is stated in only one way. Predict the training loss and the dev accuracy after training on it. Which one tells you about the problem?
3. **Another kind of data.** A camera over a conveyor belt sends each picture of a part to "ship", "rework" or "scrap". Which of the three levels fits? What is the group? What belongs in the policy and not in the model?
4. **Two questions in one sequence.** You pack two questions behind one message, restart the position IDs, and the answer to B changes when you edit A. List what you would check, in order.

<a id="verification-status-for-this-chapter"></a>
## Checkpoint

You can take the text head off a language model and say what to put in its place, for fixed labels and for options that change. You fit a temperature and a threshold on data that trained nothing, and report how many decisions you kept along with how many of those were wrong. And your program would still refuse a forbidden action if the model were certain.

For a comparison of four ways to turn a message into features for the same kind of head, see [chapter 33](#which-router-earned-the-job).

<a id="add-preferences-and-distillation-only-after-supervised-learning-works"></a>
# 22  Learn from preferences and from other models

Supervised training needs a right answer for every example. Sometimes you have something weaker: two answers, and a clear feeling that one is better. Sometimes you have something richer: a larger model that can tell your small one how sure to be about every option. Both can teach. Both also carry a second teacher you did not invite: the shortcut that separates the pairs, or the mistakes of the larger model.

> **Principle.** Learning from a preference or from another model copies *its* judgment, errors included. Always train a control with the same budget, or you cannot tell what the clever method added.
>
> **Use it when** supervised training already works and you can check the result against something outside the teacher. **It misleads when** the score only asks whether the student agrees with the teacher.

<a id="preference-data-says-which-answer-is-better"></a>
## Preference data says which answer is better

A preference record holds one prompt and two answers:

```json
{
  "prompt": [{"role": "user", "content": "Stock lookup timed out. Tell the user."}],
  "chosen": [{"role": "assistant", "content": "The stock lookup timed out, so I don't have a current count."}],
  "rejected": [{"role": "assistant", "content": "There are probably eight units available."}]
}
```

Make the pairs close. If every rejected answer is nonsense, or every chosen answer is longer, the model learns to avoid nonsense or to write more. The most useful rejected answers are the ones your model really gives.

<a id="one-preference-worked-by-hand"></a>
### One preference, worked by hand

**Direct Preference Optimization**, DPO, starts with a copy of the model that never changes, the **reference**. For a whole answer, add up the log-probabilities of its tokens. Say the reference gives:

| Answer | Reference | After some training |
|---|---:|---:|
| Chosen: "timed out, no current count" | −12 | −10 |
| Rejected: "probably eight units" | −9 | −14 |

The reference likes the wrong answer better: e^(−9) is about twenty times e^(−12). DPO asks only how far each answer has *moved*:

`z = beta × [(chosen now − chosen before) − (rejected now − rejected before)]`

`loss = −log(sigmoid(z))`

At the start nothing has moved, `z = 0`, and the loss is log 2 = 0.693. After training, the chosen answer gained 2 and the rejected one lost 5. With `beta = 0.1`, `z = 0.1 × (2 + 5) = 0.7` and the loss is 0.403. The gradient is scaled by `1 − sigmoid(z)`. That factor was 0.5 and is now 0.33: pairs that are already well separated pull less. [L29](#source-l29)

Try one more. The chosen answer falls to −13, the rejected one to −15. Then `z = 0.1 × (−1 + 6) = 0.5` and the loss is 0.474. The loss improved while the chosen answer became *less* likely. DPO rewards the gap, and probability that leaves both answers goes somewhere you did not look. So measure the task as well as the loss.

`beta` controls how strongly the model is held to the reference. A small beta needs a large gap before the loss is satisfied. It is not a dial for "more improvement".

Two names from the papers. **KL divergence** measures how far one set of probabilities is from another. If the teacher says (0.7, 0.2, 0.1) and the student (0.5, 0.25, 0.25), then

`KL = 0.7·ln(0.7/0.5) + 0.2·ln(0.2/0.25) + 0.1·ln(0.1/0.25) = 0.236 − 0.045 − 0.092 = 0.099`

It is zero when both agree and it is not symmetric: the other way round, the same two rows give 0.117. DPO is derived from "satisfy the preferences, and pay for the KL distance from the reference". **Policy** is the word for a model seen as something that acts.

<a id="run-a-preference-experiment-with-a-control"></a>
### Run a preference experiment, with a control

[Chapter 17](#teach-a-small-language-model-one-useful-behavior) left us a model with a known bad habit: trained on notes that always contain a plan, it makes one up when there is none. Can preferences repair it?

The script lets that model answer 400 new training messages. Where it fails the original five checks from [chapter 17](#teach-a-small-language-model-one-useful-behavior), it keeps a pair: the correct note as chosen, the model's own note as rejected. Then it trains three times from the same starting weights, each time for the same number of updates:

- **DPO** on chosen against rejected
- **SFT on chosen**: ordinary supervised training on the correct notes of those same pairs
- **SFT on everything**: ordinary supervised training on all 400 correct notes, with no selection

The second is the control for the method, and the third is the control for the selection. Without them, you would credit the preference method with whatever the extra examples did.

```bash
cd examples/llm
python make_data.py
python dpo_small.py --out runs/dpo --final-test
```

| Model | Missing plan check | Known plan check | Five checks |
|---|---:|---:|---:|
| Start, with the bad habit | 18.6% | 97.7% | 60.2% |
| DPO, gentle (`5e-6`) | 66.2% | 95.5% | 74.2% |
| DPO, stronger (`1e-5`) | 98.0% | 55.3% | 58.8% |
| SFT on chosen | 100.0% | 49.0% | 57.5% |
| SFT on everything | 97.5% | 92.4% | 80.5% |

Look at the first column alone. The stronger DPO run and SFT on chosen repaired the habit completely, or nearly so. If that were your only test, you would stop here and celebrate.

The second column shows what they did instead. They now say "not agreed" to people who wrote down a perfectly good plan. The reason is in the pairs: 98% of them came from messages without a plan, against 34% of the messages they were drawn from. By keeping only failures, the script built a second [lopsided data set](#separate-voice-from-subject-matter), leaning the other way.

Plain supervised training on *all* the new notes, successes included, did best. The gentle DPO run did better than the other two that saw only failures. It repaired more than half of the habit and left the good behavior nearly alone. These are automatic checks. Selecting pairs by exact fields would change the training data and require another run.

> **Run receipt: Repairing one bad habit with preference pairs.** Ordinary training on all new examples ended at 80.5% notes passing five checks, the better DPO run at 74.2%, and training on the corrected failures alone at 57.5%. The start was 60.2%.
>
> | Measured | Value | On |
> |---|---|---|
> | Notes passing five checks; before the repair | 60.2% | test jobs |
> | Notes passing five checks; DPO at 5e-6 | 74.2% | test jobs |
> | Notes passing five checks; DPO at 1e-5 | 58.8% | test jobs |
> | Notes passing five checks; SFT on chosen | 57.5% | test jobs |
> | Notes passing five checks; SFT on everything | 80.5% | test jobs |
> | Pairs whose message has no plan | 98% | pairs |
> | New messages without a plan | 34% | 400 new messages |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 17.5 min · peak 11,741 MiB of GPU memory allocated. Command: `python examples/llm/dpo_small.py --final-test --out runs/dpo-test2`
>
> **What went wrong.** Pairs collected only from failures are a lopsided data set. Nearly all of them say that no plan was agreed. Models trained hard on them began to say so when there was a plan. Score the habit you repair and its opposite. A repair measured only on the broken cases looks perfect.
>
> **Limits.** Original five checks can miss changed actions and swapped fields. The archived test used wants to for an undated commitment. Three seeds. Learning rates were chosen on validation jobs with one seed, and a small early search with another starting model found DPO at 5e-5 and above producing broken notes. SFT on everything uses 400 new notes, the other methods only the failures among them. That difference is the point of the comparison, and it is also an advantage. The right answer is known here. DPO is usually used where people can compare answers but cannot write the best one, and this experiment does not test that.

DPO's own numbers gave a warning. In the gentle run, the chosen answers gained and the rejected ones lost a little: 6.6 and -2.4 in log-probability. In the stronger run the chosen ones gained about as much, while the rejected ones moved by -22.0. The loss counts only the gap, and pushing the rejected answer down is the easy way to widen it. In our early search, still higher rates left notes such as `done, not agreed.` Log both sides, never just the loss.

So was DPO the wrong tool? For this problem, yes. We could write the right answer to every message, and then supervised training on a balanced set is simpler and was better. DPO is for the cases where you can say which of two answers is better and cannot write the best one. Whichever you use, put pairs in the set that protect what already works: for example a good plan as chosen, and "not agreed" as rejected.

The reference must be the model you start from. If your supervised step produced an adapter and you switch the adapter off to get the "reference", you are comparing with the original base, which is another model. The script merges the first adapter into the weights before it adds the new one. The TRL library offers a maintained DPO trainer for larger jobs. [L30](#source-l30)

<a id="distillation-transfers-behavior-rather-than-compressing-a-file"></a>
## Distillation transfers behavior rather than compressing a file

**Knowledge distillation** trains a student on the outputs of a teacher. It changes what a smaller model learns. **Quantization** is something else: it stores the same model with fewer bits.

What can a teacher add to a label? Show it a badly written digit. A label says "4". A teacher says "4, with a fair chance of 9, and certainly not 0". That extra sentence, on every example, is what the student gets. [L31](#source-l31)

A confident teacher hides it, though. Suppose its raw scores for three classes are 4, 2 and 0. As probabilities that is (0.867, 0.117, 0.016), close to a plain label. Divide the scores by a **temperature** of 4 first and you get (0.506, 0.307, 0.186): the same order, with the differences visible. The student's scores are divided by the same number during training. The usual loss multiplies by the temperature squared, so that its gradient does not shrink as the temperature rises:

`loss = T² × KL(teacher at T ‖ student at T)`

<a id="a-student-of-610-parameters"></a>
### A student of 610 parameters

The project uses scikit-learn's small handwritten digits: 8 × 8 pixels, ten classes, no download, no GPU. We own 40 labeled images and 700 unlabeled ones. A teacher with 19,210 parameters has been trained on 460 other labeled images. The student has 610 parameters. Five students get the same size, the same starting weights and the same number of updates. The recipes also change the input pool from 40 to 740. The soft recipe applies temperature and squared scaling even to the 40 owned labels. To isolate soft targets, keep the pool and temperature fixed and use the same ordinary loss on the owned labels in both arms.

```bash
python distill_digits.py --out runs/distill
python distill_digits.py --out runs/distill-test --seeds 20 --temperature 2 --final-test
```

> **Run receipt: A 610-parameter student and its teachers.** A teacher's answers on 700 unlabeled images lifted the student from 68.0% to 91.1%. Full probabilities added 1.2 points on average and won 13 of 20 seeds.
>
> | Measured | Value | On |
> |---|---|---|
> | Teacher | 95.6% | test |
> | Bad teacher, trained on 40 labels | 78.0% | test |
> | Student: 40 labels only | 68.0% | test |
> | Student: plus the teacher's answers on 700 images | 91.1% | test |
> | Student: plus the teacher's odds on 700 images, T = 2 | 92.4% | test |
> | Student: plus a bad teacher's odds | 75.6% | test |
> | Student: plus 700 true labels | 91.8% | test |
> | Seeds where odds beat answers, of 20 | 13 | test |
> | Seeds where odds lost to answers | 5 | test |
>
> Run 2026-12-24 · x86_64 · 4.5 min. Command: `python examples/llm/distill_digits.py --out runs/distill-test --seeds 20 --temperature 2 --final-test`
>
> **What went wrong.** One student start in the validation runs got stuck. With 8 hidden units, seed 2 stayed below 77% with answers, with odds at T = 1 and with true labels, while most seeds passed 90%. One seed would have told a story about the method that was really about the starting weights.
>
> **Limits.** Small 8 × 8 digits. The data set does not say who wrote which digit, so the same writer can appear in training and test. The temperature was chosen on validation images with 10 of these 20 seeds; temperatures 2, 4 and 8 were almost equal there. All seeds share one set of 400 test images.

Read it from the top. The largest step, from 68.0% to 91.1%, came from the teacher's plain answers on images we could not label ourselves. The full probabilities added a little more: they helped in 13 of 20 seeds and hurt in 5. Part of that average comes from a few unlucky starts that the softer targets rescued. The median student moved only from 93.0% to 93.4%. The usual description of distillation puts the odds first. Here, extra labeled inputs did most of the work.

The student with 700 *true* labels got 91.8%, no better than the ones taught by a good teacher. Try several widths before concluding that capacity explains the tie.

Now the bad teacher. It had seen only our 40 labels and is right 78.0% of the time. Its student ended at 75.6%. That beats training on the 40 labels alone in this run. Nothing in its loss says that anything is wrong. Fluent errors are copied as efficiently as good answers.

<a id="distill-a-language-model-through-its-answers"></a>
### Distill a language model through its answers

Matching probabilities needs the same output list on both sides. If teacher and student use different tokenizers, position 812 means two different things and the KL between them is a number without a meaning. **Sequence distillation** avoids this: let the teacher write whole answers and train the student on them as text. [L32](#source-l32)

1. Choose prompts that look like real use. Leave the test set out.
2. Generate answers with a teacher whose terms allow this.
3. Check them with everything you have: facts, schemas, the program behind the data. Throw bad ones away.
4. Store the teacher's name, version and prompt with each accepted row.
5. Train with the supervised script from [chapter 17](#teach-a-small-language-model-one-useful-behavior).
6. Score on real cases, next to a student trained on the same number of human-written answers.

Teacher and student never have to share the GPU. For a tool assistant, distill the habit of looking things up. The teacher's guesses about your stock are worth nothing.

<a id="your-own-mistakes-are-data-only-if-they-stay-yours"></a>
## Your own mistakes are data, but they expire

The teacher's answers to the *teacher's* inputs do not show the student what to do after its own mistake. You met this gap in [chapter 20](#teach-a-tool-decision-and-a-complete-tool-interaction). The remedy sounds simple: let the student act, collect the situations it gets into, and train on the right answer to those.

The word for this is **on-policy**: the training inputs come from the model as it is now. **Off-policy** inputs come from somewhere else, such as a recording, another model, or this model as it was last week. The third one is easy to mistake for the first. After a hundred updates, the model may no longer make the mistakes you collected.

A physics project shows what that can cost. The Rheon surrogate lab trained a network to advance a water and air simulation in steps of a tenth of a second, feeding on its own output. It then tried to teach the network to recover from its own errors. The model was frozen, its predicted states were collected once, and training continued from those states toward the simulator's true ones. Three models met the same 24 unseen runs: [P01](#source-p01)

| Model | Mean time until the error limit | Mean error after 7 s |
|---|---:|---:|
| Frozen starting model | 0.825 s | 1.165 |
| 1,680 more updates on clean inputs | 0.908 s | 1.048 |
| 1,680 updates on its own collected mistakes | 0.100 s | 2.859 |

The corrected model failed at the first saved moment in all 24 runs. (No model was good: each crossed the limit in every run before the seven seconds were over.)

Look at the middle row. It started from the same weights and had the same number of updates, in the same order, with the same rate. That is an **equal-budget control**. Without it, two wrong stories are open. If the corrected model had improved, you might have praised the correction when more training alone would have done as much. Since it got worse, you might have blamed the extra training. The control closes both: extra training helped a little, so the damage came with the inputs.

And read the limit. The mistakes were collected **once**. What repeated collection would do, a few updates, new rollouts, a few updates, was not tested there. This result does not say that on-policy correction fails. It says that one frozen batch of old mistakes was not on-policy correction. The project's own suggestion was to mix clean and predicted inputs. [Chapter 27](#dynamics-and-rollouts) continues that story, and TRL offers an experimental on-policy GKD trainer distinct from its pairwise DPO trainer. [U18](#source-u18) [L33](#source-l33)

The DPO pairs above were also collected once, from a model that then changed. Sixty updates later they are old.

<a id="exercises-preferences-and-distillation"></a>
## Try it

1. By hand: the reference gives −20 to the chosen and −20 to the rejected answer. After training they stand at −18 and −25. Compute `z` and the loss for `beta = 0.1` and for `beta = 1`. Which beta still pushes?
2. Swap `chosen` and `rejected` for a random quarter of the pairs in `dpo_small.py`. Predict the invented-plan rate first.
3. Give the student 64 hidden units with `--hidden 64`. Predict which gap closes: the one to the teacher, or the one between the odds and the plain answers?
4. A clinic wants to train a small triage model on the recommendations of a large one, and to report agreement with the large one as accuracy. Name the missing control and the missing test.

**Checkpoint.** You can compute a DPO loss from four numbers, say what soft targets add to a label, and design the control that makes "the new method helped" mean something.

<a id="speech-recognition-train-a-small-model-to-hear-your-domain"></a>
# 23  Project: teach a small model to hear your domain

You are building an offline tool for workshop notes. Someone says "replace the Orrip bracket on pump three" and the tool writes the words. A good public speech model already gets "replace the" and "on pump three" right. It has never met an Orrip bracket, so it writes something that sounds similar. The obvious fix is to train it on your words. This chapter does that, and first asks whether you need to.

> **Principle.** The target must be exactly what is in the input. Cut a recording and you must cut its transcript at the same place. Then judge the model by what it writes on its own, never by its loss while you hand it the right answer so far.
>
> **Use it when** one signal has to become another: speech to text, a scanned page to fields, a sensor trace to a list of events. **It misleads when** the test speakers or the test phrases also appear in training, because then you measure memory.

<a id="the-project-accurate-workshop-voice-notes"></a>
<a id="asr-application-patterns"></a>
## What the model does, and what it does not

**Automatic speech recognition (ASR)** turns recorded speech into written words. The model here is Qwen3-ASR-0.6B, which its makers publish under Apache-2.0 with a documented training path [S01](#source-s01) [S25](#source-s25). The "0.6B" counts only the language half. With the part that listens, the file holds 782,426,112 parameters. (The first edition said 938 million. That count included one shared table twice.) The companion loads `Qwen/Qwen3-ASR-0.6B-hf`. New downloads pin the processor and weights together at `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`. The archived weights, tokenizer, configuration files and chat template match that snapshot by file hash. [U22](#source-u22)

Several neighboring jobs need other tools:

- **Diarization** says who spoke when. A transcript does not.
- **Forced alignment** estimates when each known word was said. It does not check that the words are right.
- **Summaries and rewrites** come after the transcript. A smooth rewrite can hide a recognition mistake, so keep the recording, the raw transcript and the edited version as three separate things.
- **Voice commands** need a confirmation step. A plausible transcript is not permission to start a pump.

<a id="what-the-model-learns-from-an-audio-text-pair"></a>
## From sound to something a network can read

<a id="waveforms-frames-and-log-mel-features"></a>
### Samples, frames and log-Mel features

A recording is a list of numbers. Each number says how far the microphone's membrane had moved at one instant. The **sample rate** is how many of them there are per second. At 16,000 samples per second, a 3-second note is 48,000 numbers.

You must know the rate, because the numbers do not say it. Take a recording made at 48,000 samples per second, write "16,000" in the file header, and it plays three times slower. Nothing was converted. **Resampling** makes a new list for the new rate. Going down also needs a filter first: a rate of 16,000 can only carry tones up to 8,000 Hz, and any higher tone comes back disguised as a lower one. That disguise is **aliasing**. The companion's `load_audio` uses SciPy's filtered resampler [S14](#source-s14), and a test checks it: a 12,000 Hz tone recorded at 48,000 must nearly vanish at 16,000, not reappear at 4,000.

Nobody recognizes words from 48,000 raw numbers directly. The usual preparation takes four steps:

1. Cut the sound into short overlapping windows, called **frames**. Here a window is 400 samples (25 ms), and a new one starts every 160 samples (10 ms). Three seconds give about 300 frames.
2. For each frame, measure how much energy sits at each pitch. Stacked side by side, these columns are a **spectrogram**.
3. Add up the energy in 128 bands that are narrow for low pitches and wide for high ones, roughly as hearing does. These are **Mel** bands.
4. Take the logarithm, so a whisper and a shout differ by a step and not by a factor of thousands.

![A waveform above its log-Mel spectrogram, with time running left to right. Loud parts of the waveform line up with bright columns below, and most of the energy sits in the lower bands.](assets/figures/speech-log-mel.png)

*One training clip, "Replace the Orrip bracket on pump three." It has 45,200 samples. They become 282 frames of 128 bands, and the listening half turns those into 37 vectors for the language half.*

The result, a **log-Mel spectrogram**, is a grid of 128 rows by 300 columns for a 3-second note. A frame is not a word, or even a letter: "circlip" spans about fifty of them. Always use the processor that ships with the model. Another library's Mel bands have the same shape and different contents, which is the hardest kind of mistake to see.

<a id="ctc-versus-autoregressive-transcription"></a>
### Three hundred frames, seven words

The transcript says which words were spoken but not when. There are two common ways to live with that.

**Connectionist temporal classification (CTC)** makes one guess per frame, including a special "nothing new here" symbol called the blank. To read the result, first merge repeats, then drop blanks: `c c _ a _ t t` becomes `cat`. The blank also separates real doubles, so `o _ o` stays `oo` while `o o` becomes `o`. Many frame sequences spell the same word, and training adds up the probability of all of them [S17](#source-s17).

**Autoregressive** models write the transcript one token at a time, like the language models in [chapter 13](#train-a-miniature-language-model-from-random-weights), while looking at the sound. Qwen3-ASR works this way. Its listening half, the **audio encoder**, turns the spectrogram into a short row of vectors. Those vectors take the place of placeholder tokens in the prompt of an ordinary language model, which then writes the words [S15](#source-s15).

The difference shows in how they fail. A CTC model that hears nothing tends to write nothing. An autoregressive model is a language model, and a language model can always think of a next word. Given silence, it may write a fluent sentence nobody said.

<a id="one-concrete-training-row"></a>
### One training row

A row pairs one sound file with exactly the words in it. In the JSONL file each row is one line:

```json
{"id":"train_13_00","audio":"audio/train_13_00.ogg","text":"Replace the Orrip bracket on pump three.",
 "language":"English","speaker_id":"af_aoede","session_id":"train-af_aoede","source_id":"train_13_00",
 "domain":"trained terms","split":"train","consent":true,
 "rights":"Synthetic voice af_aoede from Kokoro-82M, Apache-2.0; no person was recorded for this clip"}
```

The model sees the sound and a short header naming the language. It is scored on the transcript and on the end marker after it. The end marker matters: a model that never learns to stop will keep writing.

During training the model always gets the correct earlier words, whatever it would have written itself. This is **teacher forcing**. It makes training simple and it hides a whole class of failure, because in use the model reads its own earlier words, mistakes included. The same gap appears whenever a model feeds on its own output, and [chapter 27](#dynamics-and-rollouts) treats it as a principle of its own. Here the consequence is a rule: measure loss if you like, but choose the model by the transcripts it generates.

<a id="build-the-dataset-before-touching-the-optimizer"></a>
## Build the data before touching the optimizer

<a id="start-small-then-earn-more-data"></a>
### The practice set, and what its voices are not

You need recordings you may use. Colleagues' voices are personal data: ask first, write down what they agreed to, and remember that a trained model can keep names and phrases from its training clips. Permission to record a meeting is not permission to train on it, publish it, or send it to someone's API. *Dataset Production* covers consent and licenses in full.

So that you can run the project today, the companion includes 384 short clips. **Every voice in them is synthetic.** A text-to-speech model, Kokoro-82M under Apache-2.0, read written sentences aloud in 17 of its built-in voices [S26](#source-s26). Do not use a tool like this to copy a real person's voice, for this project or any other.

A second, separate check set comes from another program, MMS-TTS English. Its license is CC-BY-NC-4.0: **no commercial use** [S27](#source-s27). You can leave it out with `--skip-mms`. We use it only to test, never to train.

Nobody was recorded for this book, and the manifest marks every clip `synthetic_voice`. Such voices have hard limits. They are clean, close and patient. They never mumble, never turn away from the microphone, and never speak over a compressor. A gain here says the method works. It does not say your colleagues will be understood. For that you need your colleagues.

The set has 24 terms. Twelve are real workshop words, such as *circlip* and *trunnion*. Twelve are invented house names, such as *Quillbar* and *Orrip bracket*, whose spelling nobody could guess. Three things are held out:

| Held out | Training | Validation | Test |
|---|---|---|---|
| Voices | 10 | 3 others | 4 others |
| Sentence patterns | 12 | 3 others | 5 others |
| Terms | 16 | the same 16, plus 8 never trained | the same 16, plus the same 8 |
| Clips | 192 | 72 | 120 |

The eight untrained terms are the interesting column. They show whether the model learned to listen better, or learned sixteen words.

<a id="segment-and-align-never-blindly-crop-the-pair"></a>
### Never cut the sound without cutting the words

Suppose a two-minute recording holds ten sentences, and you keep the first eight seconds. If the row still carries all ten sentences, the target asks for nine sentences that are not in the sound. The only way for the model to lower its loss is to invent. You have trained the exact failure you will later call a hallucination.

Cut at pauses, keep each piece with its own words, and listen to both ends of the cut. Cutting only where it is quiet loses soft consonants and whispers. For long recordings, forced alignment proposes the cut points and you check the doubtful ones. The project refuses clips longer than 8 seconds; it never shortens one for you. Eight seconds is this project’s limit. The publisher also describes long recordings and streaming. Test streaming separately for delay and revisions to earlier words. [S01](#source-s01)

<a id="make-leakage-difficult"></a>
### Split by speaker and by session

Two clips from one phone call share a voice, a room and a topic. Put one in training and one in test, and the test asks what the model remembers. Move whole speakers and whole sessions together. If two people talk in one recording, they and all their other recordings form one group.

`prepare_audio.py` refuses a manifest where a `speaker_id`, `session_id` or `source_id` appears in two splits, or where two files are byte-for-byte the same. That needs at least three speakers. If your tool will serve one person only, you want a different test: that person's later sessions. Keep noisy or altered copies of a clip in the same split as the original.

For your own project, start with 20 to 50 clips to prove that the steps work. A pilot worth believing needs a few hours from several people. Both numbers are starting points and guarantee nothing.

<a id="preserve-transcript-policy"></a>
### Decide how words are written down

Is it "M8" or "M eight"? Do you write "um"? If half the labels say one and half say the other, the model is told both are right and the score punishes it either way. Decide before labeling, write the decision down, and keep the original label when you change one. Do not strip accents or merge letters of another writing system to make a score look better.

<a id="environment-and-artifact-plan"></a>
<a id="run-preparation"></a>
### Unpack the set and check it

From the companion folder, with the environment from [Set up a workspace you can trust](#your-computer-and-the-training-workspace):

```bash
python -m zipfile -e examples/asr/workshop_speech.zip data/speech
python examples/asr/prepare_audio.py data/speech/raw/manifest.jsonl data/speech/prepared
python examples/asr/make_probes.py --out data/speech/probes
```

The second command converts every clip to one channel at 16,000 samples per second, records its length, loudness and hash, and applies the split rules. The third makes the check sets: 73 clips of people reading books aloud, from LibriSpeech under CC BY 4.0 [S28](#source-s28), 25 clips with no speech in them at all, and the 48 clips from the other program.

With your own recordings, write a manifest in the same format and start at the second command. If your files are stereo, listen first: averaging two channels is wrong when each channel holds a different person.

<a id="the-pinned-adaptation-experiment"></a>
## Try the free fix first, then train

<a id="establish-the-unadapted-baseline"></a>
### Two baselines, and one of them is strong

The first baseline is the unchanged model. The second costs one line. Qwen3-ASR accepts a text hint before the sound, and its card suggests using it for unusual words [S25](#source-s25). So give it the word list:

```text
Vocabulary: circlip, Nyloc nut, spudger, … Kobbin jig.
```

No training, no new files, and next week's part name is one edit away. An adapter has to beat this as well as the bare model.

<a id="what-is-actually-updated"></a>
### Train an adapter on the writing half

The language half learns; the audio encoder stays frozen. The reasoning is that the sounds are ordinary English sounds. What is missing is which letters to write for them. If your problem were a strange microphone or an accent the model cannot follow, the encoder would be the place to look.

```bash
python examples/asr/train_asr.py --out runs/asr-seed7 --seed 7
```

The script adds a rank-8 LoRA adapter ([chapter 17](#teach-a-small-language-model-one-useful-behavior)) to the attention layers of the language half: 2,293,760 trainable numbers beside 784,719,872 in all. Each update uses eight clips, one at a time, and adds up their gradients.

There is a small trap in that adding up. The loss of one clip is an average over its tokens. If you then average the eight losses, a clip of 5 tokens pulls as hard as a clip of 20. The script weights each clip by its token count, so every token counts the same:

```text
clip A:  5 tokens, mean loss 2.0      plain average of clips:  (2.0 + 0.4) / 2           = 1.20
clip B: 20 tokens, mean loss 0.4      weighted by tokens:      (5 × 2.0 + 20 × 0.4) / 25 = 0.72
```

Every 24 updates it scores the 72 validation clips in two ways: the loss with the right words handed over, and the error rate of transcripts the model writes itself. It keeps the adapter from every such point. The one with the lowest validation error rate wins, and ties go to the earlier one.

Choose on validation, then open the separate workshop test clips once. Both passes reuse the ordinary speech and nonspeech clips as regression probes. If they influence settings, collect fresh probes before claiming generalization.

```bash
python examples/asr/evaluate_asr.py --adapters runs/asr-seed7/best --out runs/asr-validation
python examples/asr/evaluate_asr.py --adapters runs/asr-seed7/best --out runs/asr-test --final-test
```

<a id="evaluate-recognition-not-just-readable-output"></a>
## Count the mistakes, then read them

<a id="wer-cer-and-a-worked-error"></a>
### Word error rate, by hand

Line up what was said with what was written, and count the fewest single-word changes that turn one into the other:

```text
said:     turn  the  pump  off
written:  turn       pump  on
                ^deleted   ^replaced
```

**Word error rate (WER)** is (replaced + deleted + inserted) ÷ words said. Here it is 2 ÷ 4 = 50%. Notice what the number cannot tell you: losing "the" is harmless and turning "off" into "on" is dangerous, and they count the same. So report the overall rate, and count the words you care about separately. This project calls that **term recall**: the share of clips in which the special term was written correctly.

Three rules keep the number honest. Add up the mistakes and the words over all clips before dividing, because an average of per-clip rates lets a one-word clip weigh as much as a long sentence. Expect values over 100% when a model inserts a lot. And when nothing was said there is nothing to divide by, so count the invented words instead.

**Character error rate (CER)** does the same with characters. Use it for writing systems without spaces: `你好世界` written as `你好世间` has one wrong character in four, 25%, while a word count would call the whole line wrong.

<a id="raw-and-normalized-scores-answer-different-questions"></a>
### Decide what counts as the same word

"Pump three." and "pump three" are the same to a mechanic and different to a computer. The scorer reports two versions: *raw* keeps capitals and punctuation, *lexical* ignores both. Neither knows that "3" and "three" match, or "Mr" and "mister". Public leaderboards use longer lists of such rules, so never compare your number with theirs. Comparing your own runs with one fixed scorer is fine.

<a id="what-the-speech-run-showed"></a>
## What the run showed

> **Run receipt: Sixteen new words for a speech model.** The adapter wrote all sixteen trained terms correctly with new voices and new sentences. It got fewer of the eight untrained terms right than the unchanged model did. A word list in the prompt helped both kinds, but the model recited the list when nobody spoke.
>
> | Measured | Value | On |
> |---|---|---|
> | Word error rate, workshop clips: unchanged model | 11.3% | test |
> | Word error rate, workshop clips: word list in the prompt | 3.7% | test |
> | Word error rate, workshop clips: adapter, mean of 3 | 2.9% | test |
> | Trained terms written correctly: unchanged model | 38.8% | test |
> | Trained terms written correctly: word list in the prompt | 91.2% | test |
> | Trained terms written correctly: adapter, mean of 3 | 100.0% | test |
> | Held-out terms written correctly: unchanged model | 57.5% | test |
> | Held-out terms written correctly: word list in the prompt | 75.0% | test |
> | Held-out terms written correctly: adapter, mean of 3 | 50.0% | test |
> | Word error rate, ordinary speech: unchanged model | 4.2% | LibriSpeech clips |
> | Word error rate, ordinary speech: word list in the prompt | 4.3% | LibriSpeech clips |
> | Word error rate, ordinary speech: adapter, mean of 3 | 4.8% | LibriSpeech clips |
> | Words written for clips with no speech: unchanged model | 70 | non-speech clips |
> | Words written for clips with no speech: word list in the prompt | 798 | non-speech clips |
> | Words written for clips with no speech: adapter, mean of 3 | 77.3 | non-speech clips |
> | Training time per seed, with six validation passes | 7.5 min | train |
> | Peak GPU memory in training, highest of 3 | 1,834 MiB | train |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 12.5 min · peak 1,730 MiB of GPU memory allocated. Command: `python examples/asr/evaluate_asr.py --model models/qwen3-asr-0.6b-hf --adapters runs/asr-seed7/best runs/asr-seed8/best runs/asr-seed9/best --out runs/asr-test --final-test`
>
> **What went wrong.** Validation loss and overall error rate both improved at the first check, which looks like plain success. At the same check, correct spellings of the untrained terms had dropped. The model had begun to write ordinary words such as clevis and sprag as if they were brand names: Clavus, Spragg. Score something the training set does not contain. An average can improve while the part you did not train gets worse.
>
> **Limits.** Every workshop clip is a synthetic voice, clean and close. Real rooms, accents and mumbling were not tested. Three training seeds on one data set. Eight untrained terms are few, so their percentages move in large steps. The split of untrained terms into real words and invented names was made after reading the transcripts. Validation showed the same pattern. Ordinary speech is 73 short clips of read books. A difference of about half a point there is a hint and not a finding. The graphics card was shared with other jobs, so times are not benchmarks. Only workshop clips change between validation and test. Ordinary speech and nonspeech are recurring probes. The original command used a local folder. A December 26 file check matched weights, tokenizer, configuration and template to the Qwen3-ASR snapshot 7f1569a4. The speech chapter gives the full revision.

Take it one question at a time.

**The trained words worked.** With voices and sentences it had never heard, the adapter wrote every one of the sixteen trained terms correctly, for all three seeds. The unchanged model managed 38.8% and the word list 91.2%.

**The untrained words got worse.** The model did not learn to listen better. On the eight terms it never trained on, it fell from 57.5% to 50.0%. Reading the transcripts shows how. Four of the eight are real words, such as *clevis pin* and *sprag clutch*, and the unchanged model knew them. After training it wrote "Clavus pin", "Spragg clutch" and "glan nut". It seems to have learned that a workshop note contains an odd name, and so it wrote odd names. Counted over both speech programs, the real words fell from 89.3% to 59.5%. The invented names hardly moved from a low start, 14.3% to 22.6%.

**The averages hid it.** Look at the first check, after 24 updates. In all three runs validation loss had dropped by two thirds and word error rate by more than half. The untrained terms had already lost a third of their score or more. If you watched only the first two numbers, you would call that a clean success.

**The word list is the better tool here.** Its overall error rate, 3.7%, is close to the adapter's 2.9%, and it helps with all 24 terms because it can name all 24. With the other speech program, whose voice is further from the training clips, it won clearly: 13.2% against 20.4%.

**Ordinary speech paid a little, perhaps.** The error rate on book readings went from 4.2% to 4.8%. All three seeds went the same way, but the difference is a handful of words. No workshop term turned up in a book reading.

So when is training worth it? When the list grows to hundreds of words and no longer fits comfortably in a prompt. When the problem is accents, noise or a manner of speaking, which no list can describe. And then put real words that must *not* change in the training set, next to the new names. That last advice follows from the failure above. We have not tested it.

<a id="silence-noise-and-hallucination-probes"></a>
### Give it nothing, and see what it writes

A transcriber in a workshop hears mostly not-speech. So the evaluation includes silence, hiss, mains hum, hammer-like taps, and real speech played backwards: sound with the rhythm of a voice and no words. The right transcript for all of them is empty.

No version passed. In five clips of pure silence, the unchanged model wrote things like "Okay." and "I'm not sure." Over all 25 clips it invented 70 words, and the adapters about as many. The word list was far worse, at 798 words. With nothing to hear, the model read its hint back: "Vocabulary: circlip, Nyloc nut, spudger, jubilee clip…", and so on to the end of the list, for every silent clip. The best tool for speech was the worst one for silence. You would never see it in a test set made only of speech.

For your own tool, add room tone from the real place, a distant speaker, a clipped recording and a whisper. A **voice activity detector (VAD)** in front of the model can skip empty stretches, and with a word list in the prompt you need one. It makes the opposite mistake: anything it wrongly calls silence is lost before the recognizer hears it. Test it on quiet speech too.

Repeated phrases, or many words for a short clip, are good reasons to send a transcript to a person. They prove nothing about the others. The model's own token probabilities are not a calibrated confidence, for the reasons in [chapter 21](#from-a-language-model-to-a-decision-model).

<a id="a-realistic-24-gb-planning-budget"></a>
### What it cost

Training took about 7.5 min for each seed on a shared card, much of it spent writing validation transcripts, and held at most 1,834 MiB of GPU memory. The frozen model needs 2 bytes per number, about 1.6 GB; the adapter with its gradients and optimizer state adds a few tens of megabytes; the rest is activations for one short clip at a time. Training every weight in 32-bit numbers instead would need about 0.78 billion × 16 bytes = 12.5 GB before activations. Measure a complete update and evaluation before deciding whether that fits 24 GB.

The adapter file is about 9 MB. You can keep one for each site or customer beside a single copy of the model.

<a id="save-once-run-on-cpu-and-gpu"></a>
## Use it on one recording

```bash
python examples/asr/transcribe.py note.wav --adapter runs/asr-seed7/best --device cpu
python examples/asr/transcribe.py note.wav --vocabulary "circlip, Orrip bracket" --device cpu
```

The CPU is enough for single notes. A 3-second clip took two to four seconds on this busy computer, after loading. CPU and GPU use different number formats and can choose a different word now and then, so compare a whole set of clips before you call them equal. Keep the adapter together with its base model name, `receipt.json` and your transcript policy. Before you share an adapter, remember whose voices and phrases it was trained on.

<a id="what-was-tested-what-you-still-need-to-prove"></a>
### What you still have to prove

The clips are synthetic, the room is silent and the speakers never hesitate. Before anyone relies on your version, record a few people in the real place, with permission, and score those clips by hand. Report trained terms, untrained terms, ordinary speech and silence as four separate numbers.

<a id="your-next-experiment"></a>
<a id="exercises-speech"></a>
## Try it

1. Said: "close the red valve on tank two". Written: "close red valve on tank to now". Work out the word error rate by hand. Then say which of the mistakes could hurt someone.
2. Add fifty made-up words to the word list and score validation again with `--vocabulary`. Predict two things first: will the 24 real terms suffer, and what will the silent clips contain?
3. Train with one voice: keep only the `af_aoede` rows of `train.jsonl` in a copy of the prepared folder. Predict which falls more on validation, the trained terms or the untrained ones.
4. The principle does not need sound. A program learns to fill in a form from support emails: product, date, problem, wanted outcome. Long emails are cut to their first 300 words, and the form stays complete. What will the program learn? How would you prepare the rows instead?

**Checkpoint.** You can say why cutting a clip without its words teaches invention, work out a word error rate by hand, and name a number that got worse while the loss got better.

<a id="current-cohere-models-know-which-category-you-are-studying"></a>
## Other speech models, as of October 2026

Nothing in this section was run for this book. It comes from model cards and published code read on 2 October 2026, and it will age.

One vendor's name can cover models for quite different jobs. Cohere is a good example. Read the input and output columns before you look for a training recipe.

| Model | Input to output | Size and terms |
|---|---|---|
| Cohere Transcribe 03-2026 | Speech to text, 14 languages | 2B, Apache-2.0, asks for contact details before download [S04](#source-s04) |
| Cohere Transcribe Arabic 07-2026 | Arabic or English speech to text | 2B, Apache-2.0, same request [S06](#source-s06) |
| North Micro Vision Instruct | Images and text to text | 2.4B, Apache-2.0 [S08](#source-s08) |
| Tiny Aya global | Text to text, many languages | 3.35B, CC-BY-NC-4.0 [S09](#source-s09) |
| Command A+ 05-2026 | Text and images to text | 218B in total, 25B used per token, Apache-2.0 [S10](#source-s10) |
| Embed v5.0, Rerank v4.0 | Vectors; ranking | Offered as services; no public weights found [S07](#source-s07) |

Four separate questions hide behind "can I use it?": may you download it, does the license allow your use, does the code support training, and does it fit your card. An open license does not remove a download form, and an API does not give you weights to train.

<a id="what-cohere-transcribe-actually-does"></a>
### What Cohere Transcribe actually does

Its encoder is a **Conformer**, which mixes short local filters with attention across the whole clip, because speech has both quick sounds and long dependencies [S11](#source-s11). A smaller decoder writes the text one token at a time, like the model in this chapter [S05](#source-s05). The card says it has no word timings and does not name speakers, that switching languages mid-sentence is difficult, and that it may write text for sounds that are not speech [S04](#source-s04).

<a id="is-cohere-locally-trainable"></a>
<a id="optional-cohere-local-comparison"></a>
### Is Cohere locally trainable

The Transformers code accepts labels and returns a loss, so a training step should be possible [S12](#source-s12). We found no tested recipe for a single card. The vendor's own fine-tuning repository lists text models only [S13](#source-s13). Updating all 2 billion weights with AdamW in 32-bit numbers needs about 2 × 16 = 32 GB before any activations, so on 24 GB you would freeze the encoder or train an adapter, as this chapter does. To compare it with your model, give both the same clips and the same scoring. A leaderboard average and your workshop error rate are not on the same scale.

<a id="diffusion-principles"></a>
# 24  Learn to turn noise into data

You want a model that makes new things: a sound, a picture, a plausible sensor trace. The methods so far do not obviously help. A classifier or a regressor learns one answer for each input. Here the input is "a ping, please", and thousands of different pings are all correct. Train a network to go straight from the request to one ping and it will answer with the average of them all, which is not a ping.

This chapter shows the way around that, on data so small that you can see every point: two crescents in a plane. [Chapter 25](#project-build-a-tiny-sound-generator-from-random-weights) then uses the same method on sound, and [chapter 26](#project-teach-an-image-generator-a-small-visual-style) uses it on pictures.

> **Principle.** Removing a little noise is a problem with a good average answer, so a network can learn it with ordinary squared error. Generate by repeating that small step. Data, target, loss, schedule and sampler form one contract: change one, and the others must agree.
>
> **Use it when** many different outputs are right for the same request. **It misleads when** you read the training loss as quality, or when one answer is wanted: a transcript, a class, a measurement.

<a id="squared-error-answers-with-an-average"></a>
## Squared error answers with an average

Suppose a weather model must say how much rain falls tomorrow. Half the days like tomorrow are dry, half bring 20 mm. The number with the smallest average squared error is 10 mm. It describes no day at all.

Pictures and sounds behave the same way. The average of many sharp images is a blurry image. The average of many pings with different pitches is close to silence. Blur is what an honest squared-error model does when it is unsure.

You could give up on squared error. Diffusion keeps it and changes the question. It asks a question whose average answer is useful.

<a id="damage-an-example-then-ask-what-it-was"></a>
## Damage an example, then ask what it was

Take a clean example. Add a random amount of noise. Ask the network what the clean example was. Making such training pairs costs nothing: you made the damage, so you know the answer.

Write the mix like this:

```text
mix = a * original + s * noise
```

`noise` is a fresh draw from a **Gaussian** (bell-shaped) distribution with mean 0 and standard deviation 1. `a` and `s` say how much of each is in the mix. A time `t` sets both: at `t = 0` the mix is the clean example, at `t = 1` it is noise. The rule from `t` to `a` and `s` is the **noise schedule**, also called the path. The simplest is a straight line, `a = 1 - t` and `s = t`.

![Top row: 350 points on two crescents dissolve into a round cloud as t goes from 0 to 0.98. Bottom row: a round cloud of noise becomes two crescents over 64 generation steps.](assets/figures/diffusion-noise-and-back.svg)

The top row is arithmetic; nothing is learned there. The bottom row is the model from this chapter going the other way.

<a id="the-best-guess-is-an-average-of-the-possible-originals"></a>
### The best guess is an average of the possible originals

Do one by hand. The whole dataset is two numbers, -1 and +1. Someone picked one of them, mixed it half and half with noise (`t = 0.5`), and shows you 0.2. What was the original?

| | If it was +1 | If it was -1 |
|---|---:|---:|
| Mean of the mix, `0.5 * original` | 0.5 | -0.5 |
| Distance from 0.2 | 0.3 | 0.7 |
| Likelihood, `exp(-distance² / (2 * 0.5²))` | 0.835 | 0.375 |
| Share | 69% | 31% |

The guess with the smallest squared error is the average weighted by those shares: `0.69 * 1 + 0.31 * (-1) = 0.38`.

The original was never 0.38. The guess is a compromise between two possibilities, and that is why it cannot be the final output. It is still useful. It says "probably the right-hand one, not surely", and it points the right way.

At pure noise independent of the original, direct squared-error prediction of the clean example gives the dataset mean in expectation. That explains the blur in this exercise. Distillation and consistency training can produce varied samples in one step. SD-Turbo is one example of a distilled generator. [U25](#source-u25) [U26](#source-u26)

<a id="revisit-the-theory-noise-prediction-score-prediction-and-flow-matching"></a>
## Three targets for the same information

The network does not have to output the original. The mix is known, so any one of these gives you the others:

- **Clean data**: the original. In the example, 0.38.
- **Noise**: what was added. Solve the mix for it: `(0.2 - 0.5 * 0.38) / 0.5 = 0.02`.
- **Velocity**: how the mix changes as `t` grows. On the straight line that is `noise - original`, so `0.02 - 0.38 = -0.36`.

| Target | Its weak end | You will meet it in |
|---|---|---|
| Noise | Near pure noise, finding the original means dividing by a tiny `a`, so small errors grow | [Chapter 26](#project-teach-an-image-generator-a-small-visual-style), and the original DDPM work [D01](#source-d01) |
| Clean data | Near clean data, finding the noise means dividing by a tiny `s` | This chapter's script, with `--target data` |
| Velocity | Neither end divides by something tiny | [Chapter 25](#project-build-a-tiny-sound-generator-from-random-weights) |

These conversions work where the coefficients you divide by are nonzero, but the loss does not treat them alike. A squared error on the noise counts mistakes near clean data heavily; the same error on the clean data counts mistakes near pure noise heavily. So the choice of target is also a choice of what the network works hardest on.

Two more names for the same thing appear in papers. The **score** is the direction in which noisy data becomes more probable. For the best possible predictor it is the predicted noise with its sign flipped, divided by `s` for nonzero `s` [D02](#source-d02). It has nothing to do with a quality score. **Flow matching** trains the velocity along a chosen path from noise to data, then follows it like a leaf on a stream [D03](#source-d03). On the straight line above, that is our velocity target.

Be careful with the word velocity. In a **v-prediction** model the schedule is a quarter circle (`a² + s² = 1`) and `v = a * noise - s * original`. In a flow model the path is usually the straight line. Some codebases run `t` from noise to data, which flips the sign. Read the code that builds the target. The name will not tell you.

<a id="just-enough-diffusion-what-target-did-the-network-learn"></a>
## The five parts must agree

Before you train, change or borrow a generative model, fill in this table. Here it is for this chapter's script:

| Part | Question | Here |
|---|---|---|
| Data | What tensor is noised, in what range? | Two numbers per point, spread of about 1 |
| Target | What does the network output? | Velocity, `noise - original` |
| Loss | How is it scored, at which noise levels? | Mean squared error, `t` drawn evenly from 0 to 0.98 |
| Schedule | How much signal and noise at time `t`? | Straight line |
| Sampler | How is the output read and used? | As velocity, on the same line, in 64 equal steps |

The training loop knows the first four and the sampler lives in another function, often in another library. Nothing in the file format forces them to agree. Tensors of noise and of velocity have the same shape, so a mistake raises no error.

Try it on the hand example. The network was trained on noise and outputs 0.02. A sampler that takes this for a velocity computes the original as `mix - t * velocity = 0.2 - 0.5 * 0.02 = 0.19` and the noise as `0.2 + 0.5 * 0.02 = 0.21`. It concludes that nearly nothing needs to move. The right reading was 0.38 and 0.02.

When you adapt a pretrained model instead of training one, the first four rows are already settled. Ask four questions before you change a command: What tensor enters the denoiser? What condition does it accept? What target was it pretrained to predict? Which parameters does this trainer update?

<a id="generate-by-guessing-many-times"></a>
## Generate by guessing many times

The sampler starts from fresh noise at high `t` and repeats four lines:

```text
guess the original and the noise in the current mix
pick a slightly lower t
mix the guessed original and the guessed noise again, at the new t
continue from there
```

By hand, one step from `t = 0.5` to `t = 0.25`: `0.75 * 0.38 + 0.25 * 0.02 = 0.29`. The point moved from 0.2 toward +1. At the new, lower noise level the evidence for +1 is stronger, so the next guess is bolder. This start favors +1. Start exactly at zero and symmetry keeps this deterministic mean update at zero.

The starting noise decides where a point ends. This version adds no more randomness, so the same start always gives the same result. DDPM samplers, like the one in the next chapter, add a little fresh noise after each step. Match the sampler to the path, schedule and prediction target.

Three things are called steps or schedules in such a project. Keep them apart:

- the **learning-rate schedule** changes how far each optimizer update moves the weights;
- the **noise schedule** fixes the training mixtures;
- the **sampling steps** are how many times you call the finished network for one result. You can change their number after training.

<a id="project-two-crescents-in-under-a-minute"></a>
## Project: two crescents in under a minute

From the companion folder:

```bash
python examples/diffusion/diffusion_2d.py learn --out runs/learn
```

It trains a small fully connected network on 4,000 points and needs no GPU. The line that matters is the whole of diffusion training:

```python
guess = net(mix(kind, data, noise, t), t, label)
loss = (guess - make_target(target, kind, data, noise, t)).square().mean()
```

The script measures the result in two ways. **Off the moons** is the share of points further from both crescents than real points stray. **Distance** (energy distance) is zero when two sets of points have the same distribution; real points against other real points show how small it gets in practice. For comparison there is a naive generator: one Gaussian cloud with the right mean, width and tilt.

> **Run receipt: Two crescents from noise.** With 16 or more steps, generated points were as close to held-out points as other real points are. One step gave two clumps, worse than a plain Gaussian cloud.
>
> | Measured | Value | On |
> |---|---|---|
> | Real points: distance to held-out points | 0.0017 | fresh |
> | Gaussian blob: distance to held-out points | 0.0230 | generated |
> | 1 sampling steps: distance | 0.2631 | generated |
> | 8 sampling steps: distance | 0.0036 | generated |
> | 64 sampling steps: distance | 0.0012 | generated |
> | Real points off the moons | 0.1% | fresh |
> | Gaussian blob off the moons | 48.6% | generated |
> | 1 sampling steps: off the moons | 3.8% | generated |
> | 64 sampling steps: off the moons | 0.8% | generated |
> | 64 sampling steps, no label given: off the moons | 18.4% | generated |
> | Real points: distance to nearest training point | 0.0121 | fresh |
> | Network: distance to nearest training point | 0.0124 | generated |
> | Exact averages: distance to nearest training point | 0.0011 | generated |
>
> Run 2026-12-24 · x86_64 · 36.9 s. Command: `python examples/diffusion/diffusion_2d.py learn --out runs/learn`
>
> **What went wrong.** The share of points off the moons looked excellent after one sampling step. The points had collapsed into two clumps that happen to lie near the crescents. The distance measure showed it. Check the spread of the samples as well as each sample.
>
> **Limits.** One seed, one simple shape in two dimensions. 'Off the moons' uses the known shape. Real data offers no such check. Times come from a busy computer and are not benchmarks.

![Five panels with the same model using 1, 2, 4, 8 and 64 steps. One step gives two small clumps near the middle of each crescent's bend. The crescents fill out as steps are added.](assets/figures/diffusion-sampling-steps.svg)

The panels show the average at work. After one step every point sits in one of two small clumps. Each clump is the mean of a crescent: the best single guess when you know the label and nothing else. With more steps the points spread out along the shape.

Look at the two measures for one step. Only 3.8% of the points are off the moons, which sounds excellent. The clumps just happen to lie close to a crescent. The distance, 0.2631, is worse than that of the naive Gaussian cloud, and it tells the truth: nearly all the variety is gone. **A measure of "does each sample look right" says nothing about "do the samples cover the range".** You need both kinds.

By 16 steps the distance is as small as between two sets of real points. After that, more steps buy almost nothing here.

The full record also holds a check you can rarely do on real data. With only 4,000 originals, the best possible guess can be computed exactly, as in the hand example. At `t = 0.5` the network's guesses miss the original by 0.936 on average (root mean square), and the best possible guesses by 0.935. The network is close to perfect and still misses, because the noise has destroyed the answer. That is why the training loss settles far above zero and stays there. A diffusion loss that no longer moves does not mean that the samples stopped improving, and its height means little by itself.

<a id="a-perfect-denoiser-is-a-copy-machine"></a>
### A perfect denoiser is a copy machine

What happens if you put the exact best guess into the sampler, in place of the network? It generates training points. The median distance from a generated point to its nearest training point falls to 0.0011. For the network it is 0.0124, the same as for fresh real points, 0.0121.

So the perfect solution to the training problem is a machine that repeats its training set. The network makes new points because it cannot represent that solution in every detail. It smooths between neighboring originals, and that smoothing is the useful part. Give a large network few examples and enough time, and it comes closer to the copy machine: networks trained on few images do repeat them [N02](#source-n02), and training images have been pulled out of large public image generators [N01](#source-n01). That is why every generative project needs a check for copies. [Chapter 25](#project-build-a-tiny-sound-generator-from-random-weights) does one.

<a id="ask-for-something-conditioning-and-guidance"></a>
## Ask for something: conditioning and guidance

To choose what is generated, give the network a **condition** as an extra input: a class, a caption, an earlier frame. The target does not change. The network still predicts velocity or noise, but its average now runs only over originals that fit the condition.

During training the script hides the label from about one example in ten and passes "no label" instead. The network thus learns both predictions: with the condition and without. **Classifier-free guidance** combines them while sampling:

```text
prediction = without + g * (with - without)
```

At `g = 1` this is just the conditioned prediction. Above 1 it goes further in the direction the condition suggests, beyond anything the network was trained to say. It costs two network calls per step and changes no weights.

![Four panels with guidance 1, 2, 4 and 8 toward the upper crescent. At 1 the samples cover the crescent. As guidance rises, they crowd into the outer half.](assets/figures/diffusion-guidance.svg)

Compare the panels. The samples get tidier, and they cover less and less of the crescent: the spread falls from 0.73 at `g = 1` to 0.40 at `g = 8`. Yet 99.9% were already on the correct crescent without any guidance. Guidance bought nothing here and cost variety. On harder tasks it does buy a closer match to the condition, at the same price [D04](#source-d04).

The direction of the loss is worth a thought too. The samples gather at the outer end, away from the other crescent. Guidance favors what sets the class apart. It does not favor what is typical of it.

The label also makes the task easier. Without one, 18.4% of the points end up off the moons: inside the bends and in the gap between the two. A smooth network cannot jump cleanly from one crescent to the other. It also saw the "no label" case in only one example out of ten.

<a id="break-the-contract-on-purpose"></a>
## Break the contract on purpose

```bash
python examples/diffusion/diffusion_2d.py contract --out runs/contract
```

This trains nine networks, three seeds for each target, all on the straight line. Each one is sampled four times: read as noise, as clean data and as velocity, and once read correctly but on another schedule, a quarter circle (`cosine`). Predict the result before you look. Which mistakes will be obvious?

> **Run receipt: Breaking the contract.** All six wrong readings gave samples far from real points. On another schedule the noise and clean-data networks were clearly worse, while the velocity network was unharmed.
>
> | Measured | Value | On |
> |---|---|---|
> | Real points: distance to held-out points | 0.0017 | fresh |
> | Trained on noise, read as noise: distance | 0.0011 | mean of 3 seeds |
> | Trained on noise, read as data: distance | 31.8194 | mean of 3 seeds |
> | Trained on noise, read as velocity: distance | 0.1695 | mean of 3 seeds |
> | Trained on noise, sampled on the cosine schedule: distance | 0.0320 | mean of 3 seeds |
> | Trained on data, read as data: distance | 0.0023 | mean of 3 seeds |
> | Trained on data, read as noise: distance | 23.1249 | mean of 3 seeds |
> | Trained on data, read as velocity: distance | 0.1646 | mean of 3 seeds |
> | Trained on data, sampled on the cosine schedule: distance | 0.0129 | mean of 3 seeds |
> | Trained on velocity, read as velocity: distance | 0.0012 | mean of 3 seeds |
> | Trained on velocity, read as noise: distance | 2.1546 | mean of 3 seeds |
> | Trained on velocity, read as data: distance | 7.4575 | mean of 3 seeds |
> | Trained on velocity, sampled on the cosine schedule: distance | 0.0014 | mean of 3 seeds |
>
> Run 2026-12-24 · x86_64 · 3.7 min. Command: `python examples/diffusion/diffusion_2d.py contract --out runs/contract`
>
> **What went wrong.** We expected every mismatch to do damage. The velocity network worked on both schedules. The noise network on the wrong schedule scored better than the correct sampler on points off the moons, while its crescents were too small. A mismatch can pass a check that looks at samples one at a time.
>
> **Limits.** Three seeds per target; the figure shows the first. Two dimensions, 64 sampling steps, and two schedules that share their start and end. Times come from a busy computer and are not benchmarks.

![Three rows, one per training target, and four columns. Where the reading matches the target, the samples form two crescents. Most mismatches give scattered points or empty panels. A noise model read as velocity gives a smaller, smeared pair of crescents. A noise model on the other schedule gives clean crescents that are too small.](assets/figures/diffusion-contract.svg)

The training losses of the nine networks give no warning, because training was fine. The fault lies in how the output is used.

Some mistakes are loud: points fly out of the picture. Two are quiet, and those are the ones that cost you a week.

- **Noise read as velocity.** You can still see two crescents, smeared and too small. It looks like a model that needs more training. More training would not help.
- **Right reading, wrong schedule.** The noise model makes clean, tidy crescents that are too small. Only 0.1% of its points are off the moons, fewer than with the correct sampler (0.4%). The distance to real points is 0.0320 against 0.0011.

One row did not break, and we expected it to. The velocity network does as well on the other schedule as on its own. There is a reason. A velocity says "move this way", and a small step along it is the same step whatever recipe you believe made the mix. Noise and clean data are statements about the mix, so they need the right recipe to turn into a move. This escape works for small steps and for these two schedules, which start and end alike. Treat it as a lucky property of this case. Fill in the table anyway.

What to take from this: a mismatch raises no error, it can look like undertraining, and it can even improve a measure that only looks at single samples. Compare against real examples, with a measure that sees the whole spread.

<a id="try-it-diffusion-principles"></a>
## Try it

Predict first, then run.

1. **By hand.** The originals are still -1 and +1, `t` is 0.5, and the mix is -0.4. Work out the best guess of the original, and the noise and velocity that go with it.
2. **Another target.** Run `learn` again with `--target noise`. At which numbers of sampling steps do you expect the largest difference from velocity? Why there? The table of weak ends above is a hint.
3. **Another schedule.** Run `learn` with `--path cosine`. Which parts of the contract changed with that one flag, and why does the result still work?
4. **Other data.** A shop's daily sales are either near 20 items or near 200, depending on whether a tour bus stops. One team needs a single number to report as the forecast. Another needs a hundred plausible days to test a stock rule. Which of the two needs a generative model, and what would each get from a network trained with squared error on sales?

<a id="checkpoint-diffusion-principles"></a>
## Checkpoint

You can explain why predicting a clean example directly from independent noise with squared error gives the mean, and how a series of smaller steps can preserve detail. For any generative model you meet, you can name its data, target, loss, schedule and sampler, and say which of them you may change after training.

<a id="project-build-a-tiny-sound-generator-from-random-weights"></a>
# 25  Project: build a tiny sound generator from random weights

You want a hundred different pings for a game, not one ping a hundred times. In [chapter 24](#diffusion-principles) a network turned noise into points in a plane. Here the same method makes half-second sounds, and every part of it is trained by you, from random weights, in minutes.

The hard part is not getting a loss to fall. It is finding out whether the sounds are any good, and whether they are new.

> **Principle.** Judge a generator by its output: measure generated examples and real held-out examples in exactly the same way, class by class, and compare the spread as well as the middle. The training loss cannot tell you how the result sounds.
>
> **Use it when** any answer from a whole range is right. **It misleads when** your measurements miss what a listener notices, so always listen as well.

<a id="one-diffusion-model-several-audio-jobs"></a>
## One method, several audio jobs

- **A class to a family of variations.** This project. A class number is a finite choice; the model does not understand sentences.
- **A text prompt and a duration to a sound effect.** The same method, with a text encoder and far more data.
- **Audio with a gap to repaired audio.** Needs a model trained with that input. This one was not.
- **Acoustic features to a waveform.** A **vocoder**. The feature settings must match its training exactly.

For transcription, detection or speaker recognition, use a model trained to recognize ([chapter 23](#speech-recognition-train-a-small-model-to-hear-your-domain)). A generator is the wrong tool.

<a id="audio-project-step-1-listen-to-the-training-problem"></a>
## Step 1: listen to the training problem

From the companion folder:

```bash
python examples/diffusion/make_tiny_sfx.py --out data/tiny_sfx --per-class 800
```

You now have 2,400 mono WAV files that a formula made: thumps, pings and hisses. 1,920 are for training, 240 for validation, 240 for the test. Play several from each folder at low volume. If you cannot tell the classes apart, a model has no chance.

<a id="waveform-sample-rate-channels-and-duration"></a>
### What the network sees

[Chapter 23](#speech-recognition-train-a-small-model-to-hear-your-domain) explains [waveforms and sample rates](#waveforms-frames-and-log-mel-features). Each clip here is 8,192 samples at 16,000 per second, so 0.512 seconds. One batch is a tensor of shape `[batch, 1, 8192]`: one channel, 8,192 numbers between -1 and 1. The clips are created at 16 kHz, so nothing needs resampling.

Length is expensive. Ten seconds of stereo at 44.1 kHz is 882,000 numbers, 108 times as many as one of these clips.

One row of the manifest:

```text
path,label,split,group,source,rights,sha256
ping/ping_0000.wav,ping,train,ping_0000,synthetic_book_generator_seed_123,generated_locally_no_recorded_people,<actual checksum>
```

The trainer checks every file against its checksum before use. A `group` names the original recording. All windows cut from one recording belong to one split; [chapter 4](#build-a-dataset-that-teaches-the-job) shows what goes wrong otherwise.

Look at the numbers too, not just the shape. The loudest sample in the set is 0.8, but a typical one is much smaller: the standard deviation over all training clips is 0.10. The noise we will add has a standard deviation of 1. Remember that; it comes back.

<a id="audio-project-step-2-the-smallest-useful-full-training-loop"></a>
## Step 2: train the whole network

First prove that the parts fit together, with one update and one clip:

```bash
python examples/diffusion/tiny_audio_ddpm.py train --data data/tiny_sfx --out runs/audio-smoke --steps 1
python examples/diffusion/tiny_audio_ddpm.py sample --checkpoint runs/audio-smoke/step-1.pt \
  --class-name ping --n 1 --out samples/audio-smoke
```

The clip will be noise. That is fine: shapes match, the checkpoint loads and a valid WAV file comes out. Then the real run:

```bash
python examples/diffusion/tiny_audio_ddpm.py train --data data/tiny_sfx --out runs/audio
```

The trainer prints how many parameters there are and how much of a clip one output can see. Every 500 updates it prints the error on training data and on a fixed set of noisy validation clips, for each class. To stop early and go on later, pass the latest checkpoint with `--resume` and the same `--out`. It refuses to resume if the data, the code or a setting that matters has changed.

<a id="read-the-audio-training-loop-in-ordinary-language"></a>
### The contract for this model

| Part | Here |
|---|---|
| Data | Waveforms times 8, in `[-6.4, 6.4]`, spread 0.82 |
| Target | Velocity, `a * noise - s * clip`, with `a² + s² = 1` |
| Loss | Mean squared error, all 256 noise levels equally often |
| Schedule | Cosine: signal and noise power add to 1 at every level [D17](#source-d17) |
| Sampler | DDPM: 256 steps, each adding a little fresh noise back [D01](#source-d01) |

Each update takes a batch of clips and their class numbers, draws one noise level per clip, mixes, replaces about one label in ten by "no label", and asks the network for the velocity. The class is a hint. It is never the target, and nothing teaches the model to turn a hiss into a ping.

The network is a **U-Net**. It shortens the waveform three times by a factor of four, works on the short version, where one step covers a long stretch of time, and then expands it again. Skip connections carry the fine detail across. The noise level and the class adjust the features in every block. DiffWave is a well-known larger model that also works directly on waveforms [D18](#source-d18).

<a id="why-these-audio-hyperparameters-are-small"></a>
### Why these settings

- **8,192 samples.** Long enough for one short event, far too short for a phrase or a room.
- **Batch 32, learning rate 0.0002, 6,000 updates.** That is 192,000 clips drawn with replacement, about 100 passes over the training set.
- **256 noise levels.** They have nothing to do with the number of updates.
- **A slow copy of the weights.** After each update a second network moves 0.1% of the way toward the trained one (an exponential moving average). It is steadier, and it is the one that generates. In the first few hundred updates it lags far behind.
- **Label hidden in 10% of clips.** This allows [guidance](#ask-for-something-conditioning-and-guidance) later.
- **Velocity, a gain of 8, and layers that see the whole clip.** The first edition had none of the three, and its model was poor. The story is in [the next step](#the-first-recipe-failed-quietly).

<a id="audio-project-step-3-generate-and-compare-every-class"></a>
## Step 3: generate and compare every class

```bash
python examples/diffusion/tiny_audio_ddpm.py sample \
  --checkpoint runs/audio/step-6000.pt --n 64 --out samples/audio
python examples/diffusion/audit_audio.py \
  --data data/tiny_sfx --samples samples/audio --out runs/audio-audit
```

Listen first, quietly. A bad generator can be loud. The sampler writes files at the level the model produced and does not make each one equally loud, so level problems stay visible.

<a id="an-audio-evaluation-sheet-that-answers-the-task"></a>
### What the audit measures

The audit asks three questions of the generated clips, and asks the same of real clips the model never saw:

1. **Is it the class you asked for?** A small classifier, fitted on real training clips, sees only brightness, tone against noise, and length.
2. **Does it cover the range?** Strongest pitch, length, loudest sample, and two signs of a dirty signal: background level in the first 4 ms, before any real sound starts, and **offset**, the average of the waveform. A clean waveform swings around zero.
3. **Is it a copy?** Its similarity to the closest training clip.

For each feature the **gap** is the empirical Kolmogorov–Smirnov distance. Sort the values and find the largest difference between the two fractions at or below a cutoff. Two real samples give about 0.1 here. A sample compared with itself gives zero.

> **Run receipt: A sound generator from random weights.** All 192 generated clips were recognized as the class asked for, and none was closer to the training set than real held-out clips are. Pings came out shorter and quieter than real ones, over a faint background noise.
>
> | Measured | Value | On |
> |---|---|---|
> | Parameters | 1,544,897 |  |
> | Generated thumps recognized | 100.0% | generated |
> | Generated pings recognized | 100.0% | generated |
> | Generated hisses recognized | 100.0% | generated |
> | Median length of generated pings | 130 ms | generated |
> | Median length of real pings | 173 ms | test |
> | Background before a generated ping | -46.2 dB | generated |
> | Generated ping closest to a training clip, similarity | 0.959 | generated |
> | Real ping closest to a training clip, similarity | 1.000 | test |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 7.4 min · peak 2,055 MiB of GPU memory allocated. Command: `python examples/diffusion/tiny_audio_ddpm.py train --data data/tiny_sfx --out runs/audio`
>
> **What went wrong.** The recipe printed in the first edition had never been run on a GPU. Its loss fell smoothly, and few of its pings were recognized as pings. Many clips also sat on a large offset. Measure finished samples of every class before you believe a loss.
>
> **Limits.** One training run; the comparison of recipes has two more seeds. 64 generated and 80 real test clips per class. The sounds come from a formula and are much simpler than recordings. Nobody has rated the clips by ear. The GPU was shared with other jobs, so the time is not a benchmark.

![Spectrograms, real above generated, the first four clips of each class. Generated thumps look like real ones. Generated pings show the same two lines as real pings, with a slight wobble and a fainter upper line. Generated hisses fade like real ones.](assets/figures/sound-generator-spectrograms.png)

These are the first four clips of each class, not the best four. A **spectrogram** shows time to the right, pitch upward, and energy as darkness. Hear the first clip of each class, at low volume to begin with:

| Class | Real | Generated |
|---|---|---|
| Thump | <audio controls preload="none" src="assets/audio/sound-real-thump.wav" aria-label="Real thump"></audio> | <audio controls preload="none" src="assets/audio/sound-generated-thump.wav" aria-label="Generated thump"></audio> |
| Ping | <audio controls preload="none" src="assets/audio/sound-real-ping.wav" aria-label="Real ping"></audio> | <audio controls preload="none" src="assets/audio/sound-generated-ping.wav" aria-label="Generated ping"></audio> |
| Hiss | <audio controls preload="none" src="assets/audio/sound-real-hiss.wav" aria-label="Real hiss"></audio> | <audio controls preload="none" src="assets/audio/sound-generated-hiss.wav" aria-label="Generated hiss"></audio> |

Take the good news first. Every generated clip is recognized as the class you asked for. Pitch covers nearly the same range as in real clips: the middle 90% of the generated pings lie between 470 Hz and 1,121 Hz, the real ones between 425 Hz and 1,138 Hz. The hisses are close in pitch, length and loudness.

Now what is still wrong:

- **Pings are short and quiet.** Their median length is 130 ms against 173 ms for real ones, with a gap of 0.52. The upper tone fades too fast, and the pitch wobbles where a real ping is perfectly steady.
- **Nothing is silent.** Real pings and hisses start after a few milliseconds of true silence. Generated ones have a faint noise there: -46.2 dB relative to the peak for the median ping. That is quiet, and it is not silence. The gap is 1.00: a detector that listened only to the first 4 ms could tell every generated ping and hiss from a real one.
- **No listener has rated them.** All of this comes from measurement. A panel of a few people, with shuffled files and no labels, is the next honest step.
- **The classifier no longer helps.** It says 100% for real and generated clips alike. It answered its question, and the remaining faults lie outside it. When a measure reaches its ceiling, you need a stricter measure.

<a id="the-first-recipe-failed-quietly"></a>
### The first recipe failed quietly

The first edition of this book printed a recipe for this model that nobody had run on a GPU: noise as the target, no gain, batch 4, 10,000 updates. Its loss fell smoothly to a small number. Then we measured the sounds.

![Spectrograms of four pings each. Real pings show two steady lines. Pings from the first recipe are smeared patches with a dark line at the very bottom, and one contains two separate onsets. Pings from the new recipe show two lines again, slightly wavy.](assets/figures/sound-generator-pings.png)

This is the first of those pings from the first recipe:

<audio controls preload="none" src="assets/audio/sound-first-recipe-ping.wav" aria-label="Ping from the first recipe"></audio>

> **Run receipt: Three repairs to a sound recipe.** With all three changes every generated ping was recognized, in three seeds; with the first recipe few were. Taking the gain out again hurt most, then the velocity target. The longer reach hardly mattered to recognition.
>
> | Measured | Value | On |
> |---|---|---|
> | First recipe: pings recognized | 17.2% | mean of 3 seeds |
> | First recipe plus gain: pings recognized | 34.4% | 1 seed |
> | New recipe, short reach: pings recognized | 96.9% | 1 seed |
> | New recipe, no gain: pings recognized | 62.5% | 1 seed |
> | New recipe, noise target: pings recognized | 89.1% | 1 seed |
> | New recipe: pings recognized | 100.0% | mean of 3 seeds |
> | First recipe: median offset, share of the peak | 13.24% | mean of 3 seeds |
> | First recipe plus gain: median offset, share of the peak | 38.69% | 1 seed |
> | New recipe, short reach: median offset, share of the peak | 0.12% | 1 seed |
> | New recipe, no gain: median offset, share of the peak | 0.40% | 1 seed |
> | New recipe, noise target: median offset, share of the peak | 1.14% | 1 seed |
> | New recipe: median offset, share of the peak | 0.11% | mean of 3 seeds |
> | First recipe: median background before the sound | -35.6 dB | mean of 3 seeds |
> | First recipe plus gain: median background before the sound | -21.6 dB | 1 seed |
> | New recipe, short reach: median background before the sound | -48.7 dB | 1 seed |
> | New recipe, no gain: median background before the sound | -37.7 dB | 1 seed |
> | New recipe, noise target: median background before the sound | -45.7 dB | 1 seed |
> | New recipe: median background before the sound | -48.3 dB | mean of 3 seeds |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 6.3 min · peak 1,071 MiB of GPU memory allocated. Command: `python examples/diffusion/tiny_audio_ddpm.py train --data data/tiny_sfx --out runs/first --target noise --gain 1 --dilations 1 2 4 8 --batch 4 --steps 10000`
>
> **Limits.** The recipes with one part removed, and the first recipe plus gain, have one seed each. Read them as single observations. The first edition's recipe also used batch 4 and 10,000 updates. The others used batch 32 and 6,000. We did not test that difference alone. All values are for 64 generated clips per class, judged by a classifier fitted on training clips. The command, time and memory are those of one run of the first recipe. The GPU was shared with other jobs, so the time is not a benchmark.

The hisses were fine. The pings were hopeless: no steady pitch, and one clip has two of them. Many clips sat on a large offset, a constant push that makes a loudspeaker click. We changed three things, each for a reason.

**What does a small error become?** This is the weak end of the noise target from [chapter 24](#diffusion-principles), in numbers. At the noisiest level the mix holds a fraction `a = 0.006` of the clip. Suppose the predicted noise is off by 0.01 on average. In the loss that is `0.01² = 0.0001`, and nobody will notice it. To get the clip, the sampler divides by `a`: `0.01 / 0.006 = 1.6`. The first guess is off by more than the loudest sample a file can hold. The velocity target needs no such division, so the same error stays 0.01.

**How loud is the data next to the noise?** The clips have a standard deviation of 0.10 and the noise has 1. Halfway through the schedule, where both get the same factor, the noise carries 100 times the power of the sound. Most training examples then teach nearly nothing about the sound. Multiplying every clip by 8 before mixing brings the two close (0.82 against 1). Dividing by 8 after sampling also makes a leftover error 8 times quieter. Karras and colleagues build the spread of the data into their models for a similar reason [N03](#source-n03). The gain is part of the contract, so it is stored in the checkpoint.

**Can the network see enough?** One output of the old network depended on 171 ms of a 512 ms clip. We were sure that this explained the clip with two pings: a part that cannot see the first ping cannot know that it has happened. Two extra layers that look further apart raise the reach to 571 ms, the whole clip.

Then we took each change out of the new recipe again, one at a time.

- Without the gain, only 62.5% of the pings were recognized, and the background was much louder.
- With noise as the target, it was 89.1%, with about ten times the offset.
- With the short reach, it was still 96.9%. The pings came out shorter, and that was nearly all.

So the reason we were surest of was the least important one. A likely reason, which we did not test: the sampler calls the network 256 times, and what one call cannot see can travel a little further with each call. The class number tells every part of the clip what to expect as well. We kept the longer reach because the lengths were better, and we no longer believe the story we told about it.

Nor does the gain work alone. Added to the first recipe with nothing else changed, it made the offset larger (38.69% of the peak), and only 34.4% of the pings were recognized. Repairs interact. Test the whole recipe, then take parts away.

The losses in these runs cannot be compared with each other, because the target and the gain change what the loss measures. The first recipe ended with the smallest loss of all and some of the worst sounds. Only the audit, which looks at finished clips, can choose between them.

<a id="is-it-copying"></a>
### Is it copying?

Compare each generated clip with all 1,920 training clips and keep the closest match. The number alone means little. Two thumps are alike because thumps are alike. What you need is the same number for real clips the model never saw:

| Similarity to the closest training clip, highest value | Generated | Real, held out |
|---|---:|---:|
| Thump | 0.998 | 1.000 |
| Ping | 0.959 | 1.000 |
| Hiss | 0.856 | 0.864 |

These maxima compare 64 generated clips with 80 real clips per class. The larger sample has more chances for a close match. No generated maximum exceeded its real counterpart here. Inspect close pairs by ear, especially similar thumps that make copies hard to spot.

<a id="audio-inference-on-gpu-and-cpu"></a>
## Use it without the GPU

Add `--device cpu` to the training and sampling commands only. The audit takes no device flag. Each clip needs 256 passes through the network, so on a processor you wait minutes for a handful of clips. That is fine for a check. Shapes, weights and arithmetic (32-bit floats) are the same on both devices, but the results need not match digit for digit.

Nothing else has to travel with the model. There is no tokenizer, codec or vocoder. The checkpoint stores its side of the contract: classes in order, length, sample rate, schedule, target and gain. The loader reads them, and refuses a checkpoint whose classes, length or schedule differ from the code. Map reordered labels back to the saved order before loading. A new clip length needs a separate compatibility check.

<a id="audio-project-step-4-replace-synthesized-clips-carefully"></a>
## Step 4: use your own sounds

A good next experiment is a narrow set of your own non-vocal sounds: keyboard clicks, hand percussion, doors, small tools. A folder of songs is a much harder task, with other people's rights attached.

The loader accepts one format: mono, 16-bit, 16 kHz, exactly 8,192 samples. It refuses anything else, so that a sample-rate mistake cannot quietly train the wrong thing. Write a new manifest and change `CLASSES` in both scripts. A checkpoint only fits the class list it was trained with.

1. Keep the original recordings unchanged, with a note on where they came from and who allowed what.
2. Check the channels before you average stereo to mono. Channels in opposite phase cancel out.
3. Resample with a real resampler, and write down both rates.
4. Cut windows around the event. A random window may hold only silence.
5. Pad short clips only if you must. This model treats padding as part of the sound and will learn to generate it.
6. Drop damaged and clipped files. Never divide a silent clip by its tiny peak.
7. Use one gain for the whole set. Setting every clip to the same peak erases loudness differences and lifts background noise.
8. Split by recording session first, then cut windows. Listen to the finished files.

Half a second at 16 kHz cannot hold cymbal shimmer, stereo space or a long decay. If your sound needs those, choose the length, rate and channels before the long run, and measure memory again.

<a id="voice-music-and-dataset-provenance"></a>
### Voices and music

A recorded voice identifies a person even when the file name does not. Get informed permission for training and for generation, and be able to find and delete that person's recordings later. A public video is not permission. Do not generate words in a real person's voice and let anyone think they said them.

Music carries several rights at once: the composition, the performance and the recording. *Dataset Production* covers licenses and records. The sounds in this project come from a formula, which is why they are free of all this.

<a id="after-the-tiny-project-pretrained-audio-adaptation"></a>
## Pretrained audio models, as of October 2026

Larger systems turn text into sound with three parts: an autoencoder that compresses the waveform, a text encoder, and a denoiser that works on the compressed form. [Chapter 26](#project-teach-an-image-generator-a-small-visual-style) shows the same structure for pictures. Before you adapt the denoiser, pass your own sounds through the autoencoder and back. If metallic clicks come out dull, no amount of denoiser training will fix them.

We inspected these on 2 October 2026 and ran none of them.

| Model | What its card or code says | Before you train it |
|---|---|---|
| Stable Audio Open 1.0 | Text to stereo, 44.1 kHz, up to 47 seconds [D19](#source-d19) | Training code exists in `stable-audio-tools`, without a tested recipe for one card [D21](#source-d21) |
| Stable Audio Open Small | Up to 11 seconds, few sampling steps after **distillation** [D20](#source-d20) | A distilled model has a different contract; ordinary noise-prediction training may break it |
| Stable Audio 3 | Separate base models for training and finished models for use [D22](#source-d22) | Its `train_lora.py` accepts only base models [D24](#source-d24) |

Stable Audio 3 is the one with an official adapter route. If you try it:

1. Use a separate environment; the project pins its own PyTorch [D25](#source-d25). Record the commit and the model revision.
2. Read the license and access terms. The small sound-effects model also carries Gemma terms for its text encoder [D26](#source-d26).
3. Run `python scripts/train_lora.py --help` and pick a listed base model.
4. Start with a few seconds of audio, batch 1 and a small adapter. Demo generation can use a longer clip than your training crop, so watch its memory separately.
5. Compare with the unchanged base: same prompts, durations and seeds, including prompts outside your domain.

Its published memory figures come from different settings and partly from data-center inference [D22](#source-d22) [D23](#source-d23). They do not tell you what your training run needs. Measure one step.

<a id="read-a-public-training-process-after-building-your-own"></a>
### Read someone else's training code

Open the original DDPM repository [D28](#source-d28) and find three functions: one that mixes in noise, one that builds the target, one that takes a sampling step. Its environment is from 2020, so read it rather than run it. Then find the same three in DiffWave, and see where its mel features enter [D29](#source-d29). You are looking for the five parts of the contract.

<a id="try-it-sound-generator"></a>
## Try it

Predict first, then run or calculate.

1. **By hand.** At one noise level the mix holds a tenth of the clip (`a = 0.1`). A network that predicts noise is off by 0.02 on average at that level. How far off is its guess at the clip? How loud is that error in the file, with a gain of 1 and with a gain of 8? Compare both with a typical clip, which has a standard deviation of 0.10.
2. **Turn up the guidance.** Sample the finished model with `--guidance 3` and run the audit again. All classes are already recognized. So what can still change, and for which class would you worry?
3. **Read a claim.** A colleague says: "I added the gain and the velocity target, and 100% of my pings are recognized. The gain did it." Which of our runs supports that, which one speaks against it, and what would you run next?
4. **Other data.** You train the same kind of model to produce plausible heating curves: 24 hours of room temperature, one value per minute, for "weekday" and "weekend". What must the network's reach be? Name one measure for a single curve, one for the range of curves, and one for copying, each with its comparison to real data.

<a id="end-of-project-checklist"></a>
## End of project checklist

You are ready to move on when you can answer these questions without memorizing a model list:

1. What is the shape and numeric range of a clean example?
2. What condition is given to the network, and what exact target does its loss compare against?
3. Which components are frozen and which are optimized?
4. What does one optimizer step mean, and how many examples does it represent?
5. Which noise schedule and sampling rule interpret the network's outputs?
6. What can the validation experiment establish, and what remains untested?
7. What are the source rights and consent for the data?
8. What is the measured peak memory of the actual configuration, including evaluation?
9. Can you load a saved artifact in a fresh process and reproduce the evaluation setup?
10. Does the model do something useful beyond reproducing training examples?

If you can answer those, the next model family is a controlled engineering change rather than a new collection of unexplained flags.

<a id="project-teach-an-image-generator-a-small-visual-style"></a>
# 26  Project: teach an image generator a small visual style

You want pictures in one house style: cream paper, dark outlines, a stitched border. A public image generator can already draw a mug, a boat and a bicycle, but not like that, and describing the style in the prompt only gets you near it. Training a generator from nothing would take millions of pictures. Teaching an existing one a style takes a few hundred and some minutes, and the hard part is finding out what it really learned.

> **Principle.** A small adapter learns whatever your examples have in common, whether or not you meant it. To see what it learned, ask for things the examples do not contain, and compare with the unchanged model from the same starting noise.
>
> **Use it when** a large model has the general skill and you need a consistent manner. **It misleads when** you judge by pictures of the training objects: a model that copies its training set passes that test perfectly.

This is the diffusion method of [chapter 24](#diffusion-principles), with the adapter of [chapter 17](#teach-a-small-language-model-one-useful-behavior). Neither is explained again here.

It suits work where many answers are acceptable and a person chooses: concept art, icon variations, mock-ups. It does not suit work where an invented detail could pass for evidence, such as medical or forensic pictures. If you need labels, boxes or counts, use the models in the vision part of this book.

<a id="image-project-step-1-create-something-the-model-can-learn"></a>
## Make pictures you are allowed to use

The training set is drawn by a script, so there is no artist to imitate and nobody's permission to ask. Eight objects (house, mug, flower, balloon, boat, fish, tree, lamp) come in four colors, always on cream paper with stitches along the top and bottom. No people appear.

```bash
python examples/diffusion/make_image_cards.py --out data/papercards
python examples/diffusion/check_image_data.py data/papercards
```

That gives 192 training, 24 validation and 24 test cards of 512 by 512 pixels. Open some of them. A caption file, `metadata.jsonl`, sits beside the pictures in each split:

```json
{"file_name": "house_0000.png", "text": "a blue house, rivetpaper style, centered on cream paper", "group": "house-0"}
```

`text` says what is visible and names the style. `group` marks pictures that belong together, such as crops of one original or shots from one session, and the checker refuses a group that appears in two splits.

<a id="image-data-captions-groups-crops-and-masks"></a>
### Captions decide what the style word means

"Rivetpaper style" is not a new word to the model. It is split into pieces the text encoder already knows, and training attaches a look to that combination. What gets attached is whatever the captions leave unexplained. If every picture shows a red mug in the center and no caption says so, then red, mug and center become part of the style.

So describe what varies (object, color, layout), and vary everything you do not want in the style. When you use your own pictures:

- Use only work you made or have clear permission to train on. Do not aim at a living artist's style or a person's likeness.
- Fifty to two hundred pictures that really differ beat a thousand near copies.
- Check pictures after cropping. A wide photo of two people cropped square may show one, under a caption that still says two.
- Do not mirror pictures that contain lettering or have a left and a right that matter.

A mask or an edge map in the folder does nothing by itself. Repainting a region, or following a sketch, needs a model with an input for it.

<a id="image-project-step-2-download-a-fixed-base-and-make-a-baseline"></a>
## Choose a base model, and check where it came from

The base is **SD-Turbo**, a version of Stable Diffusion 2.1 trained further so that it draws in one to four steps instead of dozens [S29](#source-s29). Three things speak for it here. It fits comfortably on the card. It is quick enough to draw a full comparison grid in a minute or two, so you will look at more pictures. And you can read its terms: free for research, personal use and small companies, with registration for commercial use and a revenue limit [S30](#source-s30). An adapter trained on it counts as derived from it, so those terms follow your adapter too.

One thing speaks against it. A model squeezed down to four steps is a less forgiving base than the slower model it came from. What that cost us is in the results below.

The pipeline has three networks, and each has one job:

| Part | Job | Numbers it holds | Trained here? |
|---|---|---:|---|
| Text encoder | Turns the caption into 77 vectors | 340,387,840 | No |
| Denoiser (a U-Net) | Guesses the noise in a compressed picture, given those vectors | 865,910,724 | Only a small adapter beside it |
| Autoencoder | Compresses pixels, and turns the result back into pixels | 2,445,063 | No |

The autoencoder is TAESD, a tiny replacement for the original one [S31](#source-s31). It is not a detail: see below.

> **Where did this file come from?** We first found this model in a repository whose card was still the empty template: no author, no license. That is not a base you should build on. Its configuration named SD-Turbo as the source, so we compared fingerprints. The SHA-256 of the denoiser and of the text encoder match the files in Stability AI's own repository exactly, so its terms apply, and the scripts download from there. A short check turned an unusable file into a usable one. [Chapter 16](#choose-a-model-by-its-actual-structure-and-files) shows how to do it.

Draw a picture before you train anything:

```bash
python examples/diffusion/sample_image_lora.py --prompt "a blue house, rivetpaper style, centered on cream paper" --seed 17 --out base-house.png
```

A **seed** fixes the random starting noise. With the same seed, the unchanged model and the adapted one start from the same noise, so the difference between two pictures comes from the adapter. Our script draws the noise on the CPU, so the starting point is the same whichever device does the rest. The finished pixels can still differ slightly between machines.

If the base already gives you what you want, stop here. You do not need an adapter.

<a id="the-latent-autoencoder-and-text-encoder-each-have-one-job"></a>
### What the autoencoder loses, no training brings back

The denoiser never sees pixels. A 512 by 512 color picture has 786,432 numbers. The autoencoder turns it into a 64 by 64 grid with 4 numbers per cell, 16,384 in all: 48 times fewer. The denoiser works on that small grid, called the **latent**.

So encode a real card, decode it, and look: this tests the detail this encoder and decoder preserve together. It sets no upper bound on generation. The evaluation script below saves four such pairs as `round_trip.jpg`. Here the outlines, colors and stitches survive. The fine grain of the paper does not, and flat areas pick up faint blotches. On average a pixel is off by 2.9% of the full brightness range.

It also gives a cheap speed-up. Pictures and captions never change during training, so the script encodes each pair once and keeps the results. Keep every latent under the same index as its caption. A cache that stores by position while the loader shuffles will quietly pair a mug with "a blue house".

<a id="u-net-versus-dit-another-architecture-the-same-project-questions"></a>
### U-Net or transformer: the same five questions

The denoiser here is a **U-Net**. It shrinks the grid step by step to see the whole picture, grows it back, and passes fine detail across by shortcuts. Many newer generators use a **diffusion transformer (DiT)** instead, which cuts the latent into patches and lets them exchange information by attention [D06](#source-d06). Neither name tells you what the network was trained to predict. That is the question that matters, and [chapter 24](#diffusion-principles) turns it into a table. Filled in for this project:

| Part | SD-Turbo with this trainer |
|---|---|
| Data | A 4 by 64 by 64 latent from TAESD |
| Target | The noise that was added |
| Loss | Mean squared error, noise levels drawn evenly from 1,000 |
| Schedule | Signal and noise shares whose squares add to 1, read from the model's own scheduler file |
| Sampler | The model's own Euler sampler, 4 steps, no guidance |

SD-Turbo was built by adversarial diffusion distillation. We use its scheduler settings but choose TAESD, uniform noise levels, noise-prediction squared error and four inference steps for this exercise. [U26](#source-u26)

<a id="image-project-step-3-one-small-training-run"></a>
## Train the adapter

```bash
python examples/diffusion/train_image_lora.py --data data/papercards/train --out runs/cards
```

The loop is the one from [chapter 24](#diffusion-principles). Pick four compressed cards. Pick a noise level for each. Mix in that much noise. Ask the denoiser which noise was added, given the caption, and score the answer. The adapter moves; nothing else does. Add `--save-memory` if the card is busy with something else: the script then recomputes parts of the network instead of storing them.

<a id="what-these-image-training-settings-actually-change"></a>
### What the settings change

| Setting | Value | What it does |
|---|---:|---|
| Updates | 1,500 | At four cards each, every card is seen about 31 times, always with new noise |
| Saved adapters | Every 500 | Lets you choose an earlier one. You will want to |
| Rank | 8 | Width of the correction beside each attention matrix |
| Learning rate | 0.0001 | Reached over the first 50 updates |
| Seed | 17 | Order of cards, noise and noise levels |

The loss will not help you much. It averages guesses at all noise levels, and how hard a guess is depends mostly on the level drawn. In our run it went from 0.050 in the first 50 updates to 0.044 in the last 50, wobbling all the way, while the pictures changed completely. A loss that turns into `nan` tells you something broke. Whether the style arrived, only pictures can tell.

<a id="lora-is-an-update-method-dreambooth-is-a-personalization-method"></a>
### LoRA says how, DreamBooth says what

People ask "LoRA or DreamBooth?" as if you had to pick. **LoRA** is a way to update a model: freeze it and train a small correction. **DreamBooth** is a way to teach one particular subject, such as your own backpack, from a handful of photos tied to a rare word [D07](#source-d07). It often adds the model's own pictures of ordinary backpacks to the training, so that "backpack" does not come to mean yours. You can do DreamBooth with LoRA or without it. Here we teach a manner with a caption for every picture, so we do not need it. The idea of adding ordinary pictures is worth remembering for the results below.

<a id="image-project-step-4-evaluate-adaptation-instead-of-cherry-picking"></a>
## Compare everything from the same starting noise

It is easy to draw thirty pictures and show the best three. So fix the prompts and the seeds before training, draw every one with every model, and look at them all.

The prompts come in four groups, each with its own question:

| Group | Example | What it tells you |
|---|---|---|
| Trained objects | a red house | Did the basics work? |
| New objects | a green bicycle | Did it learn a style, or eight drawings? |
| New count and paper | three red balloons on dark blue paper | Does the prompt still steer the picture? |
| Ordinary prompts, no style word | a photo of a mountain lake | What did the adapter damage? |

<a id="use-the-held-out-folders-in-checkpoint-selection"></a>
### Choose the adapter on the validation prompts

```bash
python examples/diffusion/evaluate_image_grid.py --loras runs/cards/step-* --out runs/cards-val
```

![Seven prompts drawn by the unchanged model and after 500, 1,000 and 1,500 updates. The cream paper, frame and stitches arrive by 500 updates, with murky objects. The objects are clearest from 1,000 updates. At 1,500 the photo of a mug has become a line drawing and the mountain lake has a paper frame.](assets/figures/image-adapter-steps.jpg)

*Validation prompts, always the first of the two seeds. Nothing was picked.*

Read the columns downwards. After 500 updates the paper and the frame are there and the objects are murky. After 1,000 the objects are cleaner. After 1,500 the cards are crisper still, and look at the last two columns: nobody asked for a card there, and the lake has a frame.

The script also writes `blind.jpg`, all pictures in shuffled order with numbers instead of model names, and `blind.csv` with two empty columns: is the object right, color included, and is it a paper card? Fill it in, then run `tally_scores.py`. Scored that way, trained objects were right in 7 of 16, 13 of 16 and 11 of 16 pictures after 500, 1,000 and 1,500 updates. The card style turned up on ordinary prompts in 0 of 4, 1 of 4 and 3 of 4.

We chose 1,000. These are small counts from one training run, so another seed might favor another step. The reason for the choice is what carries over: the last adapter is not automatically the best, and the training loss would never have told you.

<a id="what-the-image-run-showed"></a>
### Then open the test prompts once

```bash
python examples/diffusion/evaluate_image_grid.py --loras runs/cards/step-1000 --out runs/cards-test --final-test
```

> **Run receipt: A house style for an image generator.** The style arrived on every styled prompt, also on objects the cards never showed. The price was accuracy: new objects were drawn correctly about half as often as by the unchanged model, requests for other paper were ignored, and the frame began to appear on ordinary photos.
>
> | Measured | Value | On |
> |---|---|---|
> | Asked-for object, trained objects: unchanged model | 13 of 16 | test |
> | Asked-for object, trained objects: adapter | 13 of 16 | test |
> | Asked-for object, objects it never saw: unchanged model | 7 of 8 | test |
> | Asked-for object, objects it never saw: adapter | 4 of 8 | test |
> | Asked-for object, new count and paper color: unchanged model | 1 of 2 | test |
> | Asked-for object, new count and paper color: adapter | 0 of 2 | test |
> | Asked-for object, ordinary prompts: unchanged model | 4 of 4 | test |
> | Asked-for object, ordinary prompts: adapter | 4 of 4 | test |
> | Card style, objects it never saw: adapter | 8 of 8 | test |
> | Card style, ordinary prompts: adapter | 2 of 4 | test |
> | Gap to the nearest training card: adapter | 0.111 | test |
> | Gap to the nearest training card: real held-out cards | 0.079 | test |
> | Pictures closer to a training card than a typical held-out card | 0 of 16 | test |
> | Training time, 1,500 updates | 10.8 min | train |
> | Peak GPU memory in training, memory saving on | 2,856 MiB | train |
>
> Run 2026-12-24 · NVIDIA GeForce RTX 5090 Laptop GPU · 38.6 s · peak 2,483 MiB of GPU memory allocated. Command: `python examples/diffusion/evaluate_image_grid.py --base models/sd-turbo --loras runs/cards/step-1000 --out runs/cards-test --final-test`
>
> **What went wrong.** The adapter with the most training matched the paper and border of the cards best. After 1,500 updates the card style also appeared on 3 of 4 validation pictures whose prompt never asked for it. A mountain lake got a paper frame. After 1,000 updates it was 1 of 4. Put prompts that should not change into the evaluation, and choose between saved adapters with them in view.
>
> **Limits.** One training run with one seed. Two starting noises for each prompt. The pictures were scored without model names by one judge, the AI assistant that ran the experiment. No person rated them, and the unchanged model is easy to recognize anyway. The cards are simple drawings by one script. Real artwork varies far more. The gap to the nearest card compares small copies of the pictures. It finds near copies and cannot prove originality. A second way of weighting the training error was tried in a pilot on the validation prompts and dropped. It is not in the script. The graphics card was shared with other jobs, so times are not benchmarks.

![Seven test prompts drawn by the unchanged model and by the adapter. The adapter puts each styled prompt on cream paper with a frame. Its cactus and clock can be recognized, its chair and bell cannot. The two mugs are on cream paper although dark red was asked for, and the photo of a house by the sea has turned into a framed drawing.](assets/figures/image-adapter-test.jpg)

*Test prompts, always the first of the two seeds. The chair, cactus, bell and clock were never in the cards.*

**The style transferred.** Every styled prompt came out as a paper card, new objects included: 8 of 8. The unchanged model never made one from the same words.

**The drawing got worse.** The unchanged model drew the new objects correctly in 7 of 8 pictures, the adapter in 4 of 8. The cactus works, because its parts look like the petals of the flower on the cards. The chair and the bell fall apart. We cannot say how much of that comes from the small training set and how much from a base that has only four steps to draw in.

**The paper stopped listening.** Ask for dark red paper and you get cream. Every card had cream paper and every caption said so. The model had no way to learn that paper color can vary.

**It leaked.** 2 of 4 ordinary test pictures looked like cards. The forest path lost its strong greens too. If you need both cards and photos, load the adapter only when you want a card.

<a id="did-it-copy-the-cards"></a>
### Did it copy the cards?

A model can pass a style test by handing back its training pictures. So the script shrinks every picture to 64 by 64 and finds the closest training card. The number only means something next to a comparison: real held-out cards, which are certainly not copies, are 0.079 away from their nearest training card on average. The adapter's pictures are 0.111 away, and 0 of 16 came closer than a typical held-out card.

![Eight generated pictures above the training card closest to each. The objects sit in the same place with nearly the same outline, but the generated ones have wobbly details and often another color.](assets/figures/image-adapter-nearest.jpg)

*The eight closest pairs from the test. Top: generated. Bottom: the nearest training card.*

This screen flagged no copies. It cannot rule out copying. But look at the pairs. The boat is the card's boat, and the tree is the card's tree. With only eight drawings behind 192 cards, the adapter learned eight templates along with the style. More cards from the same script would not change that. More kinds of object would.

If you find real copies in your own project, remove repeated pictures, stop earlier, and add variety. The check cannot prove that a picture is original. It only finds the ones that are plainly not.

<a id="image-inference-on-gpu-and-cpu"></a>
## Use it

```bash
python examples/diffusion/sample_image_lora.py --lora runs/cards/step-1000 --prompt "a green bicycle, rivetpaper style, centered on cream paper" --seed 17 --out bicycle.png
```

The adapter file is under 7 MB and does nothing without its base. The script checks a fingerprint of the base before loading, because an adapter put on the wrong model often loads without an error and draws rubbish. `--device cpu` works too: one picture took under a minute here on four busy processor cores, loading included. Expect slightly different pixels from a GPU, so compare pictures by eye and not byte by byte. Keep the prompt, seed, base, adapter and number of steps with any picture you may need to make again.

<a id="guidance-belongs-mainly-to-sampling"></a>
### Guidance belongs mainly to sampling

Most image generators have a guidance setting that pushes the picture harder toward the prompt. [Chapter 24](#diffusion-principles) explains the formula. SD-Turbo was trained to work without it, so this project has nothing to set. If your base does use guidance, choose one value on validation and keep it for the baseline and every adapter. Otherwise you cannot tell what caused a difference.

<a id="image-troubleshooting-and-a-24-gb-decision-ladder"></a>
## When it goes wrong

| What you see | Look at first | Then try one thing |
|---|---|---|
| Out of memory before the first update | Other programs on the card | `--save-memory`, then `--batch 1` |
| The loss is `nan` | Picture values outside the expected range | A lower learning rate |
| Style word seems ignored | Is the adapter really loaded? | The same prompt and seed with and without it |
| Right style, always the same object | Captions that leave the object out | More kinds of object, described |
| Ordinary prompts take on the style | Later adapters are worse | An earlier adapter, or captioned pictures without the style |
| Fine detail always poor | The autoencoder round trip | A better autoencoder; training cannot fix it |

On 24 GB you have room to climb, one rung at a time. This project is the first rung: small base, small adapter. Next comes a larger or slower base with the same cards and the same grid. Read its card for the target it predicts and for its license, because both can differ. Training all weights of the denoiser is the last rung, and it needs a reason. Building a general text-to-image model from nothing on one card is not a rung at all.

<a id="before-you-train-a-second-drawing-model"></a>
## Before you train another adapter

Suppose the customer wants a paper star with a round hole. They do not care about our stitches. Could another unchanged generator do the job?

Use the [companion](https://github.com/MrScripty/training-your-own-models-companion) at `dd75ead`, directory `projects/image-generation`. Keep the four new prompts and three seeds fixed. SD-Turbo uses the tiny decoder above and four sampling steps. Z-Image-Turbo [U40](#source-u40) uses its own decoder and nine scheduler steps. We move its components onto the GPU as needed. Both draw at 512 square with guidance set to zero. The same seed labels a trial. Different samplers and latent grids need not start with the same noise.

Before you read the tally, give each picture two marks. One for the requested shape, count, color and arrangement together. One for a paper cutout on cream without lettering. Ask for one blue boot, two green pears, a red square left of a blue circle or a yellow five-pointed star with a round hole. Require both marks on nine of twelve pictures and at least one success on every prompt.

![Numbered results shuffled across generators. Look for a single boot, two pears, the ordered pair of shapes and a pierced star.](assets/figures/generator-panel.jpg)

From the book download run `python examples/studies/recheck.py cutouts`. The full project keeps a score sheet you can copy and mark for yourself.

> **Run receipt: Order the cutouts before you train.** Only Z met both requirements on at least nine images and covered all four requests.
>
> | Measured | Value | On |
> |---|---|---|
> | SD content | 4 | test |
> | SD presentation | 0 | test |
> | SD both | 0 | test |
> | Z content | 11 | test |
> | Z presentation | 12 | test |
> | Z both | 11 | test |
>
> Run 2026-12-26 · NVIDIA GeForce RTX 5090 Laptop GPU. Command: `python examples/studies/recheck.py cutouts`
>
> **What went wrong.** One boot became two. Sample 11 has the right color and the wrong count. Save the failures beside the successes.
>
> **Limits.** One AI reviewer on a shuffled sheet. The styles are recognizable. Timing includes component transfers on a shared laptop.

Number 03 hides the right edge of the square. Give it credit if you think that edge is there. One mark cannot reverse this decision. The price of the better match was a warm median of 13.969 seconds per image against 0.107. That includes moving components. We changed entire recipes.

Shrink each picture to 64 square and measure the root mean squared difference of the color values on a zero-to-one scale. Across seeds for the same prompt, the SD recipe varied more, 0.253 against 0.128. A missing square makes quite a difference.

The smallest gaps to the adapter's training cards were 0.230 and 0.146 respectively. Neither crossed our inspection threshold of 0.05. This checks only the local cards. We have no such check against everything either generator saw before we got it. We also have no evidence that the SD adapter or its training objective transfers to the other generator.

<a id="exercises-image-adapter"></a>
## Try it

1. A 1,024 by 1,024 color picture goes through the same autoencoder, which makes the grid 8 times smaller on each side with 4 numbers per cell. How many numbers go in, and how many reach the denoiser? How does that compare with the 512 by 512 cards?
2. Remove ", rivetpaper style" from every caption in a copy of the training folder and train again. Predict what happens to "a photo of a mountain lake", then draw it with the same seed.
3. Predict whether giving number 03 the content point changes the release decision. Then consider the training set. Every card has one object, in the middle, on cream paper. Choose one of these three and change the card script so that it varies and the captions say so. Which row of the grid should improve, and which should stay the same?
4. The principle does not need pictures. A company trains a text adapter on 200 friendly letters so that its assistant sounds friendly. All 200 were written to one customer, about late deliveries. What may the adapter have learned? Write three test prompts that would show it.

**Checkpoint.** You can say what each of the three networks does and which one you changed, choose between saved adapters without looking at the test prompts, and name something your adapter learned that you did not ask for.

<a id="dynamics-and-rollouts"></a>
# 27  When a model must live with its own predictions

You train a model to predict the next moment: the next position, the next hour of demand, the next token. You test it one step ahead, and it is excellent. Then you put it to work, where every prediction becomes its next input, and after a few hundred steps it produces nonsense. Nothing broke. You tested a different thing from the one you use.

> **Principle.** A model that predicts one step from the truth and a model that feeds on its own output are two different systems, even when the weights are the same. Measure the one you will use, for as long as you will use it.
>
> **Use it when** an output goes back in as an input: simulation, forecasting, generated text, robots, games. **It misleads when** fresh truth arrives at every step. A forecast that is corrected by a new reading each hour needs to be good one hour ahead, and no further.

<a id="one-good-step-is-not-a-good-simulation"></a>
## One good step is not a good simulation

A clock gains 30 seconds every hour. Set it right, wait one hour, and compare. It is 30 seconds off on a dial of 12 hours, an error of 0.07%. If somebody sets it right again every hour, it will always look that good.

Now leave it alone for ten days. It is two hours off. It is still the same clock.

Two words for the two tests. In a **one-step** test, each prediction starts from the truth. In a **free run**, or **rollout**, it starts from the previous prediction. Training on true inputs is called **teacher forcing**, and most training works that way, because it is simple and every step can be computed at once.

There is a warning you can see already in the first hour. The clock had one job, to add 3,600 seconds, and it added 3,630. Measured against the whole dial the error is 0.07%. Measured against *what had to change* it is 0.83%, twelve times larger. [Chapter 5](#decide-whether-the-model-actually-improved) calls this [scoring the change](#score-the-change-not-only-the-state).

<a id="a-wave-on-a-ring"></a>
### A wave on a ring

The project is a wave that travels round a ring of 32 cells and slowly fades. You could draw it by hand. The exact motion is known at every step, so every error belongs to the model.

The wave moves a tenth of a cell per step. That is typical of a simulator: it takes small steps, and the state barely changes from one to the next. A network of three small convolutions, 3,169 numbers in all, sees the wave now and predicts the wave one step later. Two versions are trained. One predicts the next wave. The other predicts only the *change*, and the program adds it to the wave it was given.

Beside them run two rivals without a network. **Persistence** says that nothing changes. The other says that each new cell is five fixed numbers times the five nearest cells, and finds the five by [least squares](#some-models-can-be-solved-instead-of-trained).

```bash
python examples/dynamics/one_step.py --output runs/one-step
```

It takes a minute or two on a CPU. Before you run it, guess which of the four is best after 400 steps. (While you experiment, the scripts score validation waves. The receipts in this chapter come from one last run on reserved test waves, with `--final-test`.)

> **Run receipt: One good step is not a good simulation.** A network with 1.61% error on one step ends 227% wrong after 400 steps on its own output. Predicting the change instead gives 30%, and five numbers found by least squares give 0.5%.
>
> | Measured | Value | On |
> |---|---|---|
> | Persistence (nothing changes): state error, one step | 4.21% | test |
> | Persistence (nothing changes): error of the change, one step | 100% | test |
> | Persistence (nothing changes): error after 400 steps alone | 276% | test |
> | Five numbers by least squares: state error, one step | 0.00% | test |
> | Five numbers by least squares: error of the change, one step | 0.03% | test |
> | Five numbers by least squares: error after 400 steps alone | 0.5% | test |
> | Network that predicts the next wave: state error, one step | 1.61% | test |
> | Network that predicts the next wave: error of the change, one step | 40% | test |
> | Network that predicts the next wave: error after 400 steps alone | 227% | test |
> | Network that predicts the next wave: energy after 400 steps, share of the truth | 8.3 | test |
> | Network that predicts the next wave: direction after 400 steps | 0.56 | test |
> | Network that predicts the change: state error, one step | 0.08% | test |
> | Network that predicts the change: error of the change, one step | 2% | test |
> | Network that predicts the change: error after 400 steps alone | 30% | test |
> | Network that predicts the change: energy after 400 steps, share of the truth | 1.1 | test |
> | Network that predicts the change: direction after 400 steps | 0.95 | test |
>
> Run 2026-12-24 · x86_64 · 66 s. Command: `python examples/dynamics/one_step.py --final-test --output runs/one-step`
>
> **What went wrong.** The network that predicts the next wave looked 98% accurate. Of the change between two steps it got 40% wrong, and its free run ended with 8.3 times the true energy. Score the change, and score the free run.
>
> **Limits.** Three seeds and 200 test waves. The error is the average over waves and seeds. The true motion is simple and linear, which is why five numbers are enough. On another system the ranking can differ.

Follow the network that predicts the next wave. One step from the truth its error is 1.61%. You could call it 98% accurate and mean it. But persistence, which does nothing, has an error of 4.21%, and of the change itself the network gets 40% wrong. Four hundred steps on its own output later its error is 227%. A flat line would have scored 100%.

The network that predicts the change has the same size and the same training. Its free run ends at 30%. The first network spends its effort on copying a wave it was already given, and copies it slightly wrong. The second gets the copy for free. When the next state resembles the present one, predict the difference.

And the five numbers beat both, at 0.5%. This wave obeys a law that five numbers can almost express. When an exact or classical method fits the problem, it wins, and you should be pleased: it is cheaper, and you can read it.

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

> **Run receipt: Many small predictions or a few large ones.** The network that predicts the next wave improves from 226.7% to 53.9% when each prediction covers 20 steps. At 80 steps both networks fail, where the wave moves further than they can see.
>
> | Measured | Value | On |
> |---|---|---|
> | Five numbers by least squares: whole run | 0.5% | 400 jumps of 1 |
> | Network that predicts the next wave: whole run | 226.7% | 400 jumps of 1 |
> | Network that predicts the change: whole run | 29.5% | 400 jumps of 1 |
> | Five numbers by least squares: whole run | 0.2% | 80 jumps of 5 |
> | Network that predicts the next wave: whole run | 151.8% | 80 jumps of 5 |
> | Network that predicts the change: whole run | 30.1% | 80 jumps of 5 |
> | Five numbers by least squares: whole run | exploded | 20 jumps of 20 |
> | Network that predicts the next wave: whole run | 53.9% | 20 jumps of 20 |
> | Network that predicts the change: whole run | 28.7% | 20 jumps of 20 |
> | Five numbers by least squares: whole run | exploded | 5 jumps of 80 |
> | Network that predicts the next wave: whole run | 1167.1% | 5 jumps of 80 |
> | Network that predicts the change: whole run | 1424.1% | 5 jumps of 80 |
>
> Run 2026-12-24 · x86_64 · 33.3 s. Command: `python examples/dynamics/time_step.py --final-test --output runs/time-step`
>
> **What went wrong.** At jumps of 20, the five numbers had the best single prediction. One prediction was 0.08% off. The free run exploded, because the fit multiplies a fine ripple, absent from the data, by 7.219 at every use. A one-step score cannot see an instability. A free run can.
>
> **Limits.** Three seeds per network and size. The number of updates was the same for all sizes, so the larger jumps are not given extra training. "Exploded" means an error above 10,000%.

The network that predicts the next wave gains from larger steps, up to 20: fewer copies, fewer copying errors. The one that predicts the change hardly cares. At 80 both fail. The wave now moves 8 cells per prediction, and three convolutions can look only 6 cells to each side. The piece of wave that will arrive is out of view, and the network has to guess it from the piece it can see.

Look at the five numbers. At jumps of 20 their single prediction is off by 0.08%, far better than either network. Their free run explodes. Fitting showed them only broad waves with up to three humps, and there they are superb. But they also do *something* to finer ripples that never appeared in the data, and one of those they multiply by 7.219 at every use. Rounding always supplies a faint one, around a ten-millionth of the height of the wave. Twenty uses later it is the only thing left.

No one-step score on ordinary data could have warned you. A free run does, in a second.

<a id="training-on-its-own-predictions"></a>
## Training on its own predictions, and how it can fool you

The cure looks obvious. If the model will live on its own output, train it that way: let it run for 16 steps, compare all 16 with the truth, and send the gradient back through the whole run. Simulation papers do this, and so do sequence models that mix their own guesses into training. [Q03](#source-q03) [Q01](#source-q01) It can work well.

It can also win for a bad reason. To see it, make the task unfair. Give every wave its own speed, anywhere from 0.5 to 1.5 cells per step, and *do not tell the network*. From a single snapshot it cannot know.

Four networks, with the same number of updates, model calls, training waves and targets. Half are fed the truth while training, half their own predictions. Half are told the speed.

```bash
python examples/dynamics/rollout_training.py --output runs/rollout-training
```

> **Run receipt: Training on its own predictions can win by going flat.** With the speed hidden, training on its own predictions lowers the error from 1.28 to 1.03 by removing the wave: 0.08 of the energy is left. Being told the speed helps far more.
>
> | Measured | Value | On |
> |---|---|---|
> | Trained on true inputs, speed hidden: error | 1.28 | test |
> | Trained on true inputs, speed hidden: energy | 0.77 | test |
> | Trained on true inputs, speed hidden: direction | -0.02 | test |
> | Trained on its own predictions, speed hidden: error | 1.03 | test |
> | Trained on its own predictions, speed hidden: energy | 0.08 | test |
> | Trained on its own predictions, speed hidden: direction | 0.01 | test |
> | Trained on true inputs, told the speed: error | 0.56 | test |
> | Trained on true inputs, told the speed: energy | 1.15 | test |
> | Trained on true inputs, told the speed: direction | 0.83 | test |
> | Trained on its own predictions, told the speed: error | 0.50 | test |
> | Trained on its own predictions, told the speed: energy | 0.87 | test |
> | Trained on its own predictions, told the speed: direction | 0.85 | test |
>
> Run 2026-12-24 · x86_64 · 6.4 min. Command: `python examples/dynamics/rollout_training.py --final-test --output runs/rollout-training`
>
> **What went wrong.** Training on its own predictions had the lower error in all three seeds. Its waves kept 0.08 of the true energy, and their direction was 0.01, which is no better than chance. Report size and direction beside the error.
>
> **Limits.** Three seeds, 200 test waves, 32 steps, which is twice the length used in training. The hidden speed is a clean cause of the damping. Other systems can damp for other reasons, such as a network that is too small.

![Three small charts of one wave after 32 steps. Trained on true inputs, the forecast is a full-sized wave in the wrong place. Trained on its own predictions, it is almost a flat line. Told the speed, it follows the true wave.](assets/figures/rollout-damping.svg)

*The same wave after 32 steps, seed 0. The middle forecast has a better error than the left one.*

Compare the first two. The network trained on its own predictions has the lower error, 1.03 against 1.28, in every seed. A table with one column would say that rollout training works.

Its waves have 0.08 of the true energy. Its direction is 0.01. It has learned to make the wave disappear.

This is not a bug in the training. When a network cannot know where the wave will be, the guess with the smallest [average squared error](#squared-error-answers-with-an-average) is the average over all the places it might be, and an average of many shifted waves is flat. The other network has kept a wave of roughly the right size, in a place unrelated to the truth. Neither is a forecast. One of them looks like one.

Then give the network the speed. Now both ways of training follow the wave, and training on its own predictions scores 0.50 against 0.56 on average. That is a hint and no more: in one seed of three it was the other way round. The missing input did what no training scheme could. [Chapter 3](#task-design) has the general form: [information that is not in the input cannot be trained in](#a-model-cannot-recover-what-its-input-leaves-out).

**Keep the budgets equal.** A network trained on 16-step runs makes 16 model calls per update. Compare it with one that makes a single call, and you are also comparing sixteen times the training. Give both the same updates, calls and data, as this script does, and change one thing.

<a id="cover-the-motions-you-need"></a>
## Cover the motions you need

A free run visits states you did not plan for. So does the world. Train one network on waves that move right, and one, with the same budget, on waves that move either way. Both are told the speed.

```bash
python examples/dynamics/coverage.py --output runs/coverage
```

> **Run receipt: More varied data helps where it is relevant.** On left-moving waves the error falls from 1.93 to 0.38. On right-moving waves it rises from 0.28 to 0.42. Faster waves stay out of reach.
>
> | Measured | Value | On |
> |---|---|---|
> | Trained on right-moving waves only | 0.28 | moving right at 0.5 to 1.5 cells a step |
> | Trained on right-moving waves only | 1.93 | moving left at 0.5 to 1.5 cells a step |
> | Trained on right-moving waves only | 1.36 | moving right at 1.5 to 2 cells a step |
> | Trained on both directions | 0.42 | moving right at 0.5 to 1.5 cells a step |
> | Trained on both directions | 0.38 | moving left at 0.5 to 1.5 cells a step |
> | Trained on both directions | 1.00 | moving right at 1.5 to 2 cells a step |
>
> Run 2026-12-24 · x86_64 · 2.2 min. Command: `python examples/dynamics/coverage.py --final-test --output runs/coverage`
>
> **Limits.** Three seeds, 200 test waves of each kind, 16 steps. A flat line scores 1. All networks were told the speed and trained on true inputs. With a larger budget the loss on right-moving waves might vanish; that was not tested.

The variety pays where it is relevant. For waves that move left, the error falls from 1.93 to 0.38. For waves that move right it *rises*, from 0.28 to 0.42: the same number of examples now has twice the ground to cover. And for waves faster than any in either set, neither network is usable.

"More diverse data" is not a direction to walk in. List the situations the free run will meet, and check that each is in the data.

<a id="keep-the-total"></a>
## Some things must stay exactly right

Some quantities are not allowed to drift: the amount of water, the money in an account, the number of items in a warehouse. There are two ways to say so. A **soft penalty** adds the violation to the loss, and the model weighs it against everything else. A **hard constraint** builds the rule into the computation, so that no weights can break it.

For a total, the hard version is simple. The network does not decide what each cell will contain. It decides how much crosses each border between two cells. What leaves one enters the other, so the sum cannot change, not even with random weights.

```bash
python examples/dynamics/conserve.py --output runs/conserve
```

> **Run receipt: Keeping the total is not keeping the shape.** Moving dye only between neighbors keeps the total exactly. Its ripples are no better after 100 steps (0.29 against 0.28) and worse after 400 (5.6 against 1.2).
>
> | Measured | Value | On |
> |---|---|---|
> | 128 moves of 0.25 cell: total dye, started at 3 | 3.000000 | exact arithmetic |
> | 128 moves of 0.25 cell: highest cell, started at 1 | 0.24 | exact arithmetic |
> | 64 moves of 0.5 cell: total dye, started at 3 | 3.000000 | exact arithmetic |
> | 64 moves of 0.5 cell: highest cell, started at 1 | 0.29 | exact arithmetic |
> | 32 moves of 1.0 cell: total dye, started at 3 | 3.000000 | exact arithmetic |
> | 32 moves of 1.0 cell: highest cell, started at 1 | 1.00 | exact arithmetic |
> | No rule about the total: total off after 1 step | 0.011% | test |
> | No rule about the total: total off after 400 steps | 3.446% | test |
> | No rule about the total: ripple error after 100 steps | 0.28 | test |
> | No rule about the total: ripple error after 400 steps | 1.2 | test |
> | Penalty for changing the total: total off after 1 step | 0.005% | test |
> | Penalty for changing the total: total off after 400 steps | 6.498% | test |
> | Penalty for changing the total: ripple error after 100 steps | 0.61 | test |
> | Penalty for changing the total: ripple error after 400 steps | 1.7 | test |
> | Moves dye between neighbors only: total off after 1 step | 0.000% | test |
> | Moves dye between neighbors only: total off after 400 steps | 0.000% | test |
> | Moves dye between neighbors only: ripple error after 100 steps | 0.29 | test |
> | Moves dye between neighbors only: ripple error after 400 steps | 5.6 | test |
>
> Run 2026-12-24 · x86_64 · 29.7 s. Command: `python examples/dynamics/conserve.py --final-test --output runs/conserve`
>
> **What went wrong.** A penalty for changing the total worked for one step. It halved the drift of a single step. After 400 steps the total was off by 6.498%, against 3.446% with no rule. A penalty acts on what training sees. Training saw single steps.
>
> **Limits.** Four seeds, 200 test waves. The errors at 400 steps differ a lot between seeds: see the full record. One penalty strength was reported. In development a ten times stronger one was worse still. The averaging rule is exact arithmetic with no training.

The penalty did its job for one step: the total was off by half as much. After 400 steps on its own output it was off by *more* than with no rule at all, and the ripples were worse throughout. The hard version kept the total to the last digits, always.

It did not keep the shape. After 100 steps the hard version is no better than the network with no rule at all, and after 400 it is the worst of the three. In some seeds its ripples grow without limit while the sum of the cells stays perfect. The averaging rule at the top of the receipt shows the opposite failure. Three full cells, carried once round the ring in quarter steps, come home with their total intact and their peak at 0.24.

A conserved total is a rule worth building in. It is not evidence that the answer is right.

<a id="what-the-lab-saw"></a>
## The same things, seen in a laboratory

The Rheon surrogate lab spent the last months of 2026 training models to replace parts of a 3D fluid simulator, and later the whole of it. [Appendix E](#tools) says what it is. These are its measurements, mostly on small sealed boxes. "Error" means disagreement with the simulator the models imitate, so none of this says how real water behaves.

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

[Chapter 20](#teach-a-tool-decision-and-a-complete-tool-interaction) measures the tool version, and [chapter 23](#speech-recognition-train-a-small-model-to-hear-your-domain) covers [repetition and silence](#silence-noise-and-hallucination-probes).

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

<a id="project-train-a-3d-fluid-pressure-solver"></a>
# 28  Project: train a 3D fluid pressure solver

A fluid simulator spends most of its time on one calculation: finding the pressure. You would like a model to do it faster. In October 2026 this book trained one, and the simulation ran four times faster with no error anyone could see. Then somebody asked what the 32,767 trained numbers actually were.

> **Principle.** Before you celebrate a model that works, find out what it learned. If it has rediscovered a formula, use the formula. Learning earns its place where the formula stops.
>
> **Use it when** a model replaces a calculation whose structure people have studied. **It misleads when** you read "a formula exists" as "the work was wasted". Knowing exactly where a formula fails tells you what to train next.

You can do the whole project on a CPU in a few minutes. It needs no simulator and no knowledge of fluids beyond this page. The large experiment it comes from is told at the end, as a case from October.

<a id="physics-start-with-the-job"></a>
## The job: push the fluid back

Water does not squeeze. If a simulator moves the water in a sealed box for a moment and is not careful, some cells end up with too much and their neighbors with too little. Pressure is what corrects this. It pushes fluid out of the crowded cells and into the empty ones until every cell is exactly full. The step is called the **projection**. The simulator repeats it in every frame.

So the job has a clear input and output. In: for each cell, how much too much fluid flows in, the **source**. Out: for each cell, a pressure. The rule that ties them together is local. Fluid is pushed through each face from the higher pressure to the lower, and for every cell, what the pressure pushes out must equal its source.

Try it with three cells in a row and sealed ends. The first cell has one unit too much, the last one unit too little:

```text
source      1     0    -1
pressure    1     0    -1      one unit is pushed across each face
```

Check it. Across the first face the pressure drops by 1, so one unit leaves the first cell. Across the second face it drops by 1 again, so one unit passes through the middle and arrives in the last cell. Every cell is right.

Now add 5 to all three pressures. The drops do not change, so nothing about the flow does. A constant pushes nothing. This is the **nullspace** of the problem: the part of the answer that has no effect. Compare two pressures only after removing their averages, or you will count a harmless constant as an error. In a sealed domain, check that sources sum to zero in each connected component. Fix a pressure offset separately in each one.

In a big box the difficulty shows. The rule is local, and its answer is not. A push at one end is felt at the other, because each cell passes it on.

<a id="how-the-classical-solver-works"></a>
### How it is done without learning

**Conjugate gradients** works on the symmetric positive-definite problem left after removing the constant modes. The residual measures mismatch in the equation. Pressure error also depends on how the system amplifies that mismatch. Each matrix application uses neighbors, while the inner products combine information across the box. [Q19](#source-q19) [U27](#source-u27)

A rough, cheap answer can point each round in a better direction. Such a helper is a **preconditioner**, and the method is then written **PCG**. Two common helpers are **Jacobi**, which divides each cell by its own number, and symmetric Gauss-Seidel, **SGS**, which sweeps through the cells in order and back.

<a id="a-network-that-cannot-see-far-enough"></a>
## First attempt: a network that cannot see far enough

The natural idea is a small convolutional network. The source goes in as a 3D picture, the pressure comes out as another. The lab began there, and so do we.

```bash
python examples/fluid-solver/local_network.py --output runs/local
```

> **Run receipt: A network that cannot see far enough.** No. On new smooth sources the pressure is 0.57 off and leaves 2.67 times the source behind, where doing nothing leaves 1.
>
> | Measured | Value | On |
> |---|---|---|
> | Trained parameters | 7,809 |  |
> | Training loss, first update | 0.882 | train |
> | Training loss, last update | 0.233 | train |
> | Pressure error | 0.72 | new noise |
> | Leftover source | 0.84 | new noise |
> | Pressure error | 0.57 | smooth blobs |
> | Leftover source | 2.67 | smooth blobs |
> | Change predicted at the far corner after a push at the near one | 0.0 |  |
> | Pressure invented when nothing is pushed, share of a normal field | 0.179 |  |
>
> Run 2026-12-24 · x86_64 · 2.6 min. Command: `python examples/fluid-solver/local_network.py --output runs/local`
>
> **What went wrong.** The training loss fell, so the network was learning something. A push at one end changed its prediction in the far corner by exactly 0.0. With no push at all it still invented a pressure. Ask questions with known answers before you train longer.
>
> **Limits.** One seed, one size of network, 600 updates. A network that sees the whole box was not tried. Other programs kept the computer busy, so read the time as an upper bound.

The training loss falls, and the pressure is useless. The run contains two tests that explain why, and neither needs a test set.

**Push at one end and look at the other.** The true pressure in the far corner changes. The network's prediction there changes by 0.0. Not nearly zero: zero. Three layers of 3×3×3 convolutions see three cells in each direction, and the box is 16 wide. The answer is outside the picture. Training longer cannot help, and neither can more data.

**Push nowhere.** With no source, the pressure must be flat. The network invents one, at 0.179 of the size of a normal field. It has not learned that nothing comes from nothing.

Look also at the last pair of numbers, for smooth sources. The pressure error is 0.57, better than the 1 of predicting nothing. The leftover source is 2.67, *worse* than predicting nothing. The simulator never looks at the pressure itself. It feels the differences between neighbors, and small bumps in the pressure make large differences. Score what the rest of the program will use.

The lab's own first network failed the same way, on 11 October 2026. On the one example it was fitted to, the training loss had fallen by a factor of about 10,000. The pressure error was 3.3%, which sounds nearly done. Yet the flow it produced broke the simulator's limit on created and destroyed fluid by a factor of 52,108. Trained on eight examples and tried on four new ones, a second network had an error of 4.4, where predicting no pressure at all scores 1. With no source it invented a pressure. At a distance it saw exactly nothing. [Q14](#source-q14)

You *can* give a network a view of the whole box, with more layers, with coarser copies of the picture, or with global patterns. People have done all three. [Q16](#source-q16) [Q17](#source-q17) We take the last, because this box makes it easy.

<a id="physics-learn-global-pressure"></a>
## Second attempt: patterns that fill the box

Any field in the box can be written as a sum of patterns: waves with one bend across the box, two bends, three. For three cells in a row there are three patterns.

```text
flat          1     1     1
one bend      1     0    -1
two bends     1    -2     1
```

You have met the second. As a source it needed a pressure of exactly the same shape, times 1. Try the third: the source (1, −2, 1) is balanced by the pressure (1, −2, 1) times one third. Do check it. Each pattern goes in and comes out as itself, only stretched. The stretching factor is its **gain**. The flat pattern has none. It is the constant that pushes nothing.

In a cube, a pattern is a wave in one direction times a wave in the second times a wave in the third. A cube of 16 cells a side has 4,096 of them, and all but the flat one need a gain. That is the model: take the source apart into patterns, multiply each by its gain, put it together again. It sees the whole box by construction, and with no source it answers with no pressure.

<a id="physics-generate-real-trajectories"></a>
### Learn the gains from examples

We need examples with answers. Make random sources, and let conjugate gradients find each pressure. That solver is the teacher. For each pattern, the training data say how much source went in and how much pressure came out, once per example. The best gain for a pattern is a [least-squares](#some-models-can-be-solved-instead-of-trained) slope:

```text
gain = sum over examples (source amount × pressure amount) / sum over examples (source amount²)
```

There is no optimizer and no learning rate. It is still training: the numbers come from examples, and without examples there are none. If a pattern never appears in the training sources, the denominator is zero and its gain is unknown. The program refuses to go on.

<a id="physics-run-through-pumas"></a>
### Run it

```bash
python examples/fluid-solver/modal_pressure.py --output runs/modal
```

Use the companion Python environment from [Set up a workspace you can trust](#your-computer-and-the-training-workspace). If you reuse a managed interpreter, check installed packages first. The historical Pumas launcher below has its own requirements.

> **Run receipt: A pressure solver that found the formula.** The 4,095 fitted gains solve new boxes to 2.7e-11. They equal the known formula to 4.8e-10.
>
> | Measured | Value | On |
> |---|---|---|
> | Fitted gains | 4,095 |  |
> | Time to fit | 4.0 ms |  |
> | Learned gains: pressure error | 5.3e-11 | new noise |
> | Formula: pressure error | 6.4e-13 | new noise |
> | Conjugate gradients, stopped at 1e-6: pressure error | 7.9e-07 | new noise |
> | Learned gains: pressure error | 2.7e-11 | smooth blobs, never seen in training |
> | Formula: pressure error | 4.0e-14 | smooth blobs, never seen in training |
> | Conjugate gradients, stopped at 1e-6: pressure error | 5.7e-08 | smooth blobs, never seen in training |
> | Conjugate gradient rounds to 1e-6 | 78 | smooth blobs, never seen in training |
> | Learned gains: one solve, fastest of 60 | 0.48 ms | CPU |
> | Formula: one solve, fastest of 60 | 0.20 ms | CPU |
> | Conjugate gradients to 1e-6: one solve, fastest of 60 | 8.47 ms | CPU |
> | Largest relative gap between a learned gain and the formula | 4.8e-10 |  |
> | Median relative gap | 4.2e-11 |  |
>
> Run 2026-12-24 · x86_64 · 5.84 s. Command: `python examples/fluid-solver/modal_pressure.py --output runs/modal`
>
> **What went wrong.** The fitted model beat the classical solver on accuracy and time. The formula did the same calculation in the same time (0.20 ms against 0.48 ms), slightly more exactly, with no examples. Compare with the best method that needs no training, not only with the one you replaced.
>
> **Limits.** An empty, sealed box of 16 cells a side with one fluid. Nothing here holds for obstacles. Conjugate gradients were run without a helper, in plain Python with PyTorch. A tuned solver would be faster. Other programs kept the computer busy, so read the time as an upper bound.

The model trained on noise alone and never saw a smooth source. It gets smooth sources right to 2.7e-11. (The part after the *e* counts the zeros: 1e-3 is a thousandth, 1e-6 a millionth.) One solve takes 0.48 ms where conjugate gradients, stopped at a far looser accuracy, take 8.47 ms. These are the best of 60 CPU trials against unpreconditioned conjugate gradients. Compare with a preconditioned solver before generalizing the speed difference.

<a id="what-the-model-learned"></a>
## Read what it learned

Most trained models cannot be read. This one can: every number has a meaning. Print the first few gains, and they look tidy. Here are the patterns with one, two, three and four bends along one side of the box:

> 26.021717, 6.568536, 2.966824, 1.707107

Go back to the three cells. One bend had gain 1, two bends had one third. Is there a rule? For a row of *n* cells, a wave with *k* bends has

```text
gain = 1 / (2 − 2 cos(π k / n))
```

With n = 3 and k = 1: cos(60°) is one half, so the gain is 1 / (2 − 1) = 1. With k = 2: cos(120°) is minus one half, and the gain is 1/3. In a cube, add up the three terms for the three directions before dividing. With n = 16 and k = 1, 2, 3, 4 along one side, the formula gives

> 26.021717, 6.568536, 2.966824, 1.707107

The largest gap between any of the 4,095 learned gains and the formula is 4.8e-10, relative. That is as exact as the teacher's own answers were.

The model did not *approximate* the solution. It found the known one. Mathematicians have used these patterns, under the name of the discrete cosine transform, for exactly this kind of problem for decades. [Q18](#source-q18) Now look at the table again. The formula and the learned model take the same time, because they are the same calculation. The formula needed no examples and no teacher, works for a box of any size, and is slightly more accurate.

So **if your box is empty and sealed, use the formula.** Do not train this model for work.

<a id="the-october-gains"></a>
### The October model, read the same way

The large model of October 2026 had 32,767 gains, for a cube of 32 cells a side, fitted to labels from a real fluid simulator. This book's first edition said that a formula "is available for this particular box" and moved on. It did not compare.

The weights are in the archive, so we can.

```bash
python examples/fluid-solver/read_october.py rheon-physics-companion.zip --output runs/october
```

> **Run receipt: The October 2026 fluid model, read again.** The saved gains are the known formula times 40.0000, to 1.8e-07. Pressure was 77.4% of a frame, which allows 4.43 times at most; the simulation became 4.25 times faster.
>
> | Measured | Value | On |
> |---|---|---|
> | Saved gains | 32,767 |  |
> | Common factor between saved gains and formula | 40.0000 |  |
> | Largest relative gap after that factor | 1.8e-07 |  |
> | Median relative gap | 2.0e-09 |  |
> | Classical frame (Jacobi), mean | 180.7 ms | 1 CPU thread |
> | of which pressure | 139.9 ms | 1 CPU thread |
> | Learned frame, mean | 42.3 ms | 1 CPU thread + GPU |
> | Pressure's share of the classical frame | 77.4% | 1 CPU thread |
> | Best possible speedup if pressure were free | 4.43 times | arithmetic |
> | Measured speedup, 120 frames | 4.25 times | 1 CPU thread + GPU |
> | Measured speedup against the better classical solver (SGS) | 3.69 times | 1 CPU thread + GPU |
> | Model call with transfers, per frame | 0.53 ms | several CPU threads + GPU |
> | Speedup over SGS | 5.50 times | several CPU threads + GPU |
> | Model call with transfers, per frame | 0.76 ms | 8 CPU threads, no GPU |
> | Speedup over SGS | 5.06 times | 8 CPU threads, no GPU |
> | Largest relative velocity error over 120 frames, 4 test runs | 8.9e-08 | against the classical solver |
>
> Run 2026-12-24 · x86_64 · 0.322 s. Command: `python examples/fluid-solver/read_october.py rheon-physics-companion.zip --output runs/october`
>
> **What went wrong.** The first edition mentioned that a formula exists and did not compare the gains with it. The comparison takes four lines and shows a largest gap of 1.8e-07. Read what a small model learned before you explain why it works.
>
> **Limits.** This receipt is computed from records saved on 12 October 2026, on an RTX 5090 Laptop GPU and its CPU. The simulation was not timed again. Speed errors are disagreement with the classical simulation, not with real fluid. The classical solver ran with 1 thread in the first comparison. The later ones chose thread counts per method on validation runs.

![The 32,767 gains saved in October 2026, drawn against how strongly each pattern bends. On logarithmic scales every dot lies on the straight line of the formula.](assets/figures/october-gains.svg)

*Every dot is a trained number (overlapping dots are left out). The line is the formula.*

After one common factor, the largest gap is 1.8e-07. Even the factor is no mystery. It is 40.0000, and the experiment had a density of 1.25 with 32 cells to the meter: 1.25 × 32 = 40. It only converts the units.

The comparison takes four lines of code. Make it a habit. When a small model works suspiciously well, plot what it learned against what you already know.

<a id="where-the-formula-stops"></a>
## Now break it

The patterns work because every cell of the box is like every other. Put a solid block inside, or fill the lower half with something 100 times denser, and a pattern that goes in no longer comes out as itself. It comes out as a mixture. One gain per pattern cannot say that, however good the gains are.

```bash
python examples/fluid-solver/break_it.py --output runs/break
```

> **Run receipt: Where one gain per pattern stops working.** The error rises to 7.3% with a block and 74.3% with a layer, and four times the data hardly helps. As a helper inside conjugate gradients, the empty-box formula cuts 621 rounds to 26.
>
> | Measured | Value | On |
> |---|---|---|
> | Empty box: pressure error, gains fitted to this scene | 5e-11 | new noise |
> | Empty box: leftover source, 1 is all of it | 6e-11 | new noise |
> | Empty box: conjugate gradient rounds | 80 | new noise |
> | Empty box: rounds with the empty-box formula helping | 1 | new noise |
> | Solid block inside: pressure error, gains fitted to this scene | 7.3% | new noise |
> | Solid block inside: leftover source, 1 is all of it | 0.072 | new noise |
> | Solid block inside: pressure error with four times the data | 6.9% | new noise |
> | Solid block inside: conjugate gradient rounds | 99 | new noise |
> | Solid block inside: rounds with the empty-box formula helping | 7 | new noise |
> | Lower half 100 times denser: pressure error, gains fitted to this scene | 74.3% | new noise |
> | Lower half 100 times denser: leftover source, 1 is all of it | 34 | new noise |
> | Lower half 100 times denser: pressure error with four times the data | 71.1% | new noise |
> | Lower half 100 times denser: conjugate gradient rounds | 621 | new noise |
> | Lower half 100 times denser: rounds with the empty-box formula helping | 26 | new noise |
>
> Run 2026-12-24 · x86_64 · 2.2 min. Command: `python examples/fluid-solver/break_it.py --output runs/break`
>
> **Limits.** One seed, one block, one layer, 16 cells a side. Rounds are counted, not time. A helped round costs more than a plain one.

The gains were fitted afresh for each scene, on examples of that scene. In the empty box they are perfect. With the block, the error is 7.3%. Four times as many examples leave it at 6.9%. That is how you recognize a model of the wrong shape: more data does not move the error. In the layered box the pressure looks poor, and what the simulator feels is much worse: the leftover source is 34 times the source it was meant to remove.

Conjugate gradients solve all three scenes. They need 621 rounds for the layered one, but they get there, and they know when they have arrived.

<a id="guess-with-one-method-check-with-the-other"></a>
### Let one method guess and the other check

The run tried one more thing. The formula for the *empty* box is wrong for the other two. Used as the helper inside conjugate gradients, it cuts the rounds from 99 to 7 with the block, and from 621 to 26 with the layers. The final answer is as accurate as ever, because the solver still checks the leftover and does not stop until it is small.

That is a pattern worth stealing. A fast method that is roughly right proposes. A slow method that knows the rule corrects. A poor proposal costs time, and it cannot cost accuracy. (A helped round takes longer than a plain one, so time the whole solve before you decide.)

It is also a natural place for learning: train the proposer. It must then beat proposers that nobody trained. The lab tried a small network inside such a solver. Over 7,200 steps it took 100,596 rounds, and the untrained version took 100,814. [Q10](#source-q10)

So what would learning still be for? For boxes with obstacles that move, fluids that mix, surfaces that splash: places where nobody has a formula and the classical rounds are expensive. Every one of those needs new inputs, new examples and a model that can mix patterns. The formula has told you exactly where to begin.

<a id="the-october-case"></a>
## The October case: a whole simulation

This part is a report. The numbers come from the receipts of the first edition's experiment, made on 12 October 2026, and were read from the archive for this edition. [Q13](#source-q13)

<a id="physics-understand-the-fields"></a>
**The scene.** A sealed cube, one meter wide, 32 cells a side, steps of 1/60 second. A prescribed force stirs the fluid, and a dye shows where it goes. Dye and pressure live in the middle of each cell. Speeds live on the faces between cells, one direction per face, because flow through a face is what fills or empties a cell. There were no obstacles, no viscosity and no surface. Rheon, a fluid simulator written in Rust, did everything except the pressure. The dye was moved by the **semi-Lagrangian** method: look upstream from each cell, and copy what was there. Flow never crossed more than one cell in a step. That ratio is the **Courant number**, and here it had to stay below 1.

**The data.** 96 frames from 12 simulated runs, with the random stirring reaching even the finest patterns. Whole runs were kept together, so no test frame had a neighbor in training: other runs for validation, four more for the test.

<a id="physics-check-accuracy-over-time"></a>
**The accuracy.** The model solved the pressure inside the simulation for 120 frames, with [every frame built on the last](#one-good-step-is-not-a-good-simulation). The speeds never differed from those of the classical run by more than 8.9e-08, relative. The simulator checked every frame for created or destroyed fluid, and would have stopped at a bad one. It never had to. You now know why.

<a id="physics-benchmark-the-whole-simulation"></a>
### Why four times faster, and not seventy

In the pressure step alone, the model brought 139.9 ms down to 2 ms, about seventy times faster. The whole simulation became 4.25 times faster.

[Amdahl's law](#speed-up-the-whole-not-the-part) explains it, and it could have been worked out before any training. Pressure took 77.4% of a classical frame. The other 22.6% was moving speeds and dye, and the model does not touch it. With free pressure the best possible gain is 1 / 0.226, or 4.43 times. The run got 4.25 times. There was nothing left to win from the pressure.

That also settles whether the GPU mattered. In a later comparison the model ran once on the GPU and once on the CPU. It took 0.53 ms per frame on one and 0.76 ms on the other, copying included, in a frame of about 15 ms. A GPU makes the calculation fast. When the calculation is this small, nobody notices.

The later comparison reports larger speedups, and they deserve a careful reader. With several CPU threads the learned version was 9.30 times faster than the Jacobi solver and 5.50 times faster than SGS. How can that beat a ceiling of 4.43 times? The ceiling was for one thread. With eight, the rest of the frame shrank and pressure became a larger share. Always ask which version a speedup is measured against. The weaker rival gives the prettier number, and the strongest rival, the formula, was not in the race at all.

A rival of that kind, exact and untrained, did race later. The lab went on to train 35 models that predict the complete next state of the fluid. [A fixed GPU version of the simulator's own arithmetic beat all 35](#beat-the-best-simple-method), in accuracy and in time, with a median time 7.6 to 31 times lower. The test used 64 cases from small boxes the models had already seen, one short prediction at a time. [Q15](#source-q15) On boxes where nothing is in the way, there was nothing for learning to add.

<a id="physics-memory-and-quantization"></a>
### Precision and memory

This model keeps its numbers in 64 bits, because the simulator checks them to many digits. It is small enough that nobody cares: the file is 272 KB, and the fit used about 250 MB of GPU memory. Making the weights smaller, as one does with [language models](#export-quantize-and-verify-instead-of-assuming), would gain nothing and cost the digits. Ask what limits you before you compress.

<a id="physics-reproduction-acceptance"></a>
### If you want to repeat October

The first edition's [physics companion](../downloads/rheon-physics-companion.zip) is kept as an archive. It needs Rust 1.92 and a copy of Rheon beside it. Its own launcher accepts exactly one version of PyTorch, 2.14.0 as installed by Pumas Library, and refuses all others. You do not need the launcher. Any Python with PyTorch and NumPy can run the script behind it:

```sh
unzip rheon-physics-companion.zip
git clone https://github.com/MrScripty/Rheon.git Rheon
git -C Rheon checkout 2209012bc5f902693d0f695ec1c2d854126af317
cd rheon-surrogate-lab
CARGO_TARGET_DIR="$PWD/target" cargo build --release --locked --manifest-path probes/trajectory/Cargo.toml
python scripts/trajectory_experiment.py train runs/my-fluid --device cpu
python scripts/trajectory_experiment.py evaluate runs/my-fluid
```

For this edition the build and the training step were repeated this way, on a CPU, and gave the same gains. The evaluation, which runs sixty simulations of 120 frames to compare times, was not repeated.

You have succeeded when every frame passes the simulator's own check, when the test runs never entered the fit, and when the speedup is computed from complete frames. A fast model that fails the check has failed. So has an accurate one that is slower.

<a id="try-it-fluid-solver"></a>
## Try it

> **Try it.** Predict first, then run.
>
> 1. **Too few examples.** The model fits 4,095 gains. How many solved examples does it need? Try `--examples 1`. Why does it still work, when 1 is so much smaller than 4,095?
> 2. **A deeper network.** Give `local_network.py` eight layers with `--layers 8`. The box is 16 cells wide. Does the push at the near end now reach the far corner? What would you need?
> 3. **A ceiling.** With eight threads, pressure took 82.8% of a frame of the SGS version. What is the largest possible speedup? Compare it with the 5.50 times that was measured.
> 4. **Not a fluid.** Somebody trains a network on two years of invoices to predict the amount due from the net amount, the tax rate and the discount. It is accurate to a tenth of a cent. What would you check before putting it into use, and what would you put into use?

<a id="checkpoint-fluid-solver"></a>
## Checkpoint

> **Checkpoint.** You can name two tests that need no test set and expose a model of the wrong shape. You can compute the largest possible speedup before you train. And when a model works, you ask what it learned.

<a id="scale-a-working-experiment-toward-one-billion-parameters"></a>
# 29  Scale one question at a time

Your transformer has nearly learned its little book by heart. Would a wider one read the next book any better?

> **Principle.** Change one dimension of capacity and keep the exam and the training budget fixed.
>
> **Use it when** deciding where to spend the next hour. **It misleads when** you forget to say whether the budget is hours, updates or examples.

<a id="the-next-experiment-should-answer-one-question"></a>
## Give it something it cannot learn

Read `A A C C F F`. After the first A comes another A. After the second A comes a fresh uniform draw from eight letters. Even a reader who knows the rule gives C only one chance in eight.

With equal numbers of copies and draws, the ideal average loss on new strings is (0 + ln 8) / 2, about 1.04. A model can do better on the strings on your desk. It only has to remember which guesses came true.

<a id="a-realistic-ladder-of-model-sizes"></a>
<a id="do-not-scale-all-costs-at-once"></a>
## Widen one block

```bash
cd examples/scaling
python widths.py --out widths
```

We borrow the byte transformer from [chapter 13](#train-a-miniature-language-model-from-random-weights). One block, four heads, no dropout. Each of 16 strings has 17 bytes, so shifting for prediction gives 16 targets. Show the same batch 150 times. That buys 38,400 predictions and precisely 16 strings.

Repeat for three seeds. Each width gets the same training strings for a given seed and the same 256 fresh validation strings throughout. Average the final losses. The rate counts predicted bytes during updates, including the first update.

| Width | Trainable parameters | Training loss | Validation loss | Bytes per second |
|---:|---:|---:|---:|---:|
| 16 | 7,600 | 0.739 | 1.635 | 206,107 |
| 32 | 21,344 | 0.115 | 2.508 | 194,820 |
| 64 | 67,264 | 0.071 | 3.196 | 125,415 |
| 128 | 232,832 | 0.065 | 3.809 | 52,567 |

> **Run receipt: Sixteen strings, four widths.** Training loss fell while validation loss rose at each increase in width.
>
> | Measured | Value | On |
> |---|---|---|
> | Width 16 val | 1.635 |  |
> | Width 32 val | 2.508 |  |
> | Width 64 val | 3.196 |  |
> | Width 128 val | 3.809 |  |
>
> Run 2026-12-26 · x86_64 · 5.6 s. Command: `python examples/scaling/widths.py --out widths`
>
> **What went wrong.** More capacity hurt generalization. The widest model fit the sample and did worst on fresh strings. Plot both losses.
>
> **Limits.** Three training seeds and one shared validation sample. Equal target count, unequal arithmetic. No GPU memory measurement. Shared machine. CPU timings describe this run only.

The extra weights helped answer yesterday's questions. The fresh draws still came from a hat. A confident wrong guess costs more than the honest one in eight. I would try fresh strings before another width. We kept one learning rate and one stopping time. We did not find the best settings for each width or test the fresh-data remedy.

<a id="one-billion-is-a-project-boundary-rather-than-a-magic-number"></a>
<a id="what-the-three-billion-ceiling-actually-means"></a>
<a id="build-a-measured-budget-before-committing"></a>
## Three lines in your budget

**Fit.** For this model, vocabulary V, context T, width d and L blocks give `Vd + Td + L(12d² + 9d) + 2d` distinct parameters. The input and output share a table. At V = 256, T = 512, d = 1,792 and L = 24 that is about 927 million. This is arithmetic. Use [chapter 15](#the-real-memory-and-compute-budget) to price a complete update and measure the peak at the needed length. Loading three billion frozen four-bit weights settles a different question.

**Throughput.** Divide planned predictions by measured predictions per second and add evaluation, saving and recovery. At an imaginary 2,000 per second, 20 million take 10,000 seconds before those extras. With masked answers count both processed and supervised tokens.

**Signal.** Count independent examples too. If the clue comes 2,000 tokens before the answer, a 128-token run can be cheap and quite useless.

<a id="three-different-meanings-of-full-training"></a>
<a id="compare-scratch-training-with-adapting-a-finished-model"></a>
<a id="understand-what-a-public-training-process-really-demonstrates"></a>
## What did you start with?

Full fine-tuning changes all the weights of a model that already learned something. Training from scratch starts with random weights. Continued pretraining starts with learned weights and gives them more prediction practice. Record the starting checkpoint as well as total and trainable counts.

For a rough dense transformer estimate, multiply six times the parameter count times the number of training tokens [L54](#source-l54). A billion parameters and 20 billion tokens give about 1.2 × 10²⁰ operations. Even at an assumed sustained 50 trillion per second that is about 28 days. Attention and repeated computations can change the estimate. See the [script audit](#audit-a-public-fine-tuning-script-before-running-it) before borrowing a public budget.

<a id="a-scaling-experiment-worksheet"></a>
<a id="a-stop-rule-that-matches-the-experiment"></a>
## Write down what would make you stop

In the Rheon lab, going from 256 to 1,024 training simulations at 10,000 updates cut median validation equation error by 15.5% and increased the worst error by 9.9%. One seed. If every proposal has to pass, a better median cannot sign the release [S73](#source-s73).

In another pilot, a model with history took longer to cross an error limit than the frozen baseline. In the larger comparison it crossed sooner on average. The cases changed too. This tells you why to repeat a pilot ranking, very little about real water [S74](#source-s74), [H03](#source-h03).

Before the next run, write the change, shapes, data split, budget, peak memory limit, score to beat and worst error you can accept. Stop at the budget. Keep the test set closed until you have picked a candidate.

<a id="exercises-10"></a>
## Try it

1. Predict the effect on the block term of doubling width. Compare with doubling depth.
2. Predict how many new speakers you get by showing each of 30 recordings four times. Which count belongs in the time estimate?

<a id="scaling-checkpoint"></a>
## Checkpoint

You can price a larger run and name the held-out result that would pay for it.

<a id="turn-a-checkpoint-into-a-usable-application"></a>
# 30  Turn a checkpoint into a usable application

A handwritten eight goes into your program and a three comes out. The weights are the same ones you tested yesterday. What else did you need to save?

> **Principle.** Deployment must preserve the training contract from raw input through the meaning of the output.
>
> **Use it when** moving a model into another process. **It misleads when** you take agreement on old inputs as evidence about new kinds of input.

<a id="the-model-is-one-component-of-the-system"></a>
## Half gray

A pixel in our pictures runs from 0 to 16. Training divided by 16, so 8 became 0.5. Your picture reader divides by 255. Now 8 becomes about 0.031. Both numbers fit in a float. Neither raises an error.

Keep one untouched picture. If you save it after division, your test starts just past the bug.

<a id="package-the-smallest-complete-inference-artifact"></a>
## Pack a digit reader

The companion uses the handwritten digits that come with scikit-learn [S70](#source-s70). Each picture is eight rows of eight numbers, read across each row from the top. Logistic regression gives each digit a score by multiplying those 64 numbers by its own weights, adding them up and adding a bias. Highest score wins.

ONNX is a way to write down the operations and their weights. Here the whole network fits in two operations, matrix multiplication and addition. We can write the graph directly. **Quantization** gives numbers fewer possible values. The second graph uses eight-bit weights and chooses a scale for the input at run time [S71](#source-s71).

```bash
cd examples/shipping
python package.py --out digits
```

Each of `digits/float` and `digits/int8` holds a `model.onnx` and a `contract.json`. The latter carries the format version, divisor, ordered labels and a picture with its expected scores and label. Take `serve.py` and the companion environment with them. For an adapter you would also need the exact base revision and its input processor.

<a id="test-export-equivalence"></a>
<a id="export-quantize-and-verify-instead-of-assuming"></a>
## Compare one conversion at a time

First compare every float score on 450 validation pictures with the original. Allow a rounding difference of 0.0001, small enough to catch the scale mistake. Check the winners separately. The receipt counts correct answers out of 450 and changes of winner against the original. Two very close scores can exchange places within that allowance. Then score the smaller graph against the same labels.

> **Run receipt: A digit in two sizes.** The float export kept every winner. The smaller file lost a correct answer.
>
> | Measured | Value | On |
> |---|---|---|
> | float graph | 2,772 bytes |  |
> | float per digit | 21.29 μs |  |
> | float correct | 440 | validation |
> | float changed winners | 0 | validation |
> | float largest score change | 0.0000023 |  |
> | int8 graph | 1,490 bytes |  |
> | int8 per digit | 22.40 μs |  |
> | int8 correct | 439 | validation |
> | int8 changed winners | 1 | validation |
> | int8 largest score change | 0.0748168 |  |
>
> Run 2026-12-26 · x86_64 · 0.342 s. Command: `python examples/shipping/package.py --out digits`
>
> **What went wrong.** We supplied the wrong pixel scale. Changing the divisor to 255 stopped startup. Save a raw example and check scores before listening.
>
> **Limits.** One split of small handwritten digits. Warm calls exclude HTTP and startup. Shared machine. CPU timings describe this run only.

<a id="cpu-and-gpu-are-two-deployment-targets"></a>
<a id="from-small-model-to-small-device-product"></a>
<a id="measure-the-entire-path-on-the-target-device"></a>
## Would you take the smaller file?

I would keep the float copy here. The graph shrank from 2,772 bytes to 1,490 bytes. The warm call took a little longer in this run and one correct answer became a mistake. The script times nine passes of single pictures and reports the median pass divided by its picture count. It includes checking, division and decoding. It leaves out startup and the network.

On a phone measure the installed program, peak memory, first request and a sustained stream on the phone. Even a small search model can come with a large index. A million 1,024-number vectors at four bytes each take 4.096 decimal GB before indexing. A CPU result here tells you nothing about a phone or GPU kernel.

<a id="keep-the-application-bounded"></a>
## Start a local reader

In one terminal, still in the project directory, run the following.

```bash
python serve.py digits/float
```

From a second terminal in the same directory send the saved picture.

```bash
python -c 'import json; print(json.dumps(json.load(open("digits/float/contract.json"))["sample"]))' | curl --data-binary @- http://127.0.0.1:8765/predict
```

The reply should match `label`. The reader accepts one short JSON array at a time on this computer. Keep it local. Stop your example with Ctrl+C. It has no way to tell that somebody sent a perfectly legal picture of a shoe.

<a id="a-compact-failure-diagnosis-checklist"></a>
<a id="monitor-without-quietly-changing-the-task"></a>
<a id="write-a-model-card-that-makes-honest-claims"></a>
## When a report comes back

Record the package version, input source and error counts. Replay the saved picture first. If that passes, compare the incoming range and row order with training. If those match, look at examples from the new source with permission. Keep the previous complete package available for rollback.

Your model card can start with one sentence. “This reads single handwritten digits on the supplied grid, checked on a random split on CPU, with no check on photographs or new writers.” Attach the receipt and split recipe.

<a id="optional-local-serving"></a>
### One private embedding check

Take MiniLM from [chapter 19](#project-make-related-text-easy-to-retrieve). In direct Python, average the real token vectors and normalize the result. Send exactly the same three strings to a private Pumas Torch sidecar. A sidecar here is a separate local process that takes requests from the application. The pinned loader supports this pooling rule [U41](#source-u41).

Check row order before comparing any numbers. Require 384 finite coordinates per message and an absolute difference at most 0.00001 in every position. If you compare only the average, one large error can hide among hundreds of good coordinates. Recheck the saved vectors in the download.

```bash
python examples/studies/decisions.py embedding
```

> **Run receipt: One embedding through two paths.** Every coordinate met the absolute tolerance.
>
> | Measured | Value | On |
> |---|---|---|
> | Messages | 3.000 |  |
> | Coordinates compared | 1,152.000 |  |
> | Largest absolute difference | 0.000000 |  |
>
> Run 2026-12-26 · Intel Core Ultra 9 275HX CPU. Command: `python examples/studies/decisions.py embedding`
>
> **What went wrong.** The offline cache was incomplete. A pooling configuration file was missing. Cache the whole declared snapshot before disconnecting.
>
> **Limits.** Private development endpoint on CPU. No public gateway, desktop import or exported classifier was exercised.

The [tools appendix](#tools) gives the scope. For a live repeat see `projects/efficiency-benchmarks/serving.md` in the separate companion. Keep the digit reader above for its own export. Matching a sentence encoder tells us nothing about support for that classifier.

<a id="exercises-12"></a>
## Try it

1. Predict what happens if you reverse only the labels in a copy of the float contract. Try starting the reader.
2. For speech, predict which bug escapes if you keep only a processed spectrogram as the startup example. Replace it with a recording.
3. Predict which check catches a server that returns the right vectors in reverse order. Try reversing the example rows in a copy of the replay.

<a id="shipping-checkpoint"></a>
## Checkpoint

You can reload the package in a fresh process, check a raw example and tell a conversion error from a change in the input.

<a id="understand-larger-models-using-the-parts-you-already-know"></a>
# 31  Understand larger models using the parts you already know

A model card says that only a third of the weights are active. Can you leave the other two thirds on the shelf? The next word might want a different third.

> **Principle.** Follow one token through a layer, then ask what the next token needs.
>
> **Use it when** reading an unfamiliar model card. **It misleads when** you assume every layer works like the first one.

Take three networks with ten weights each. Choose one per word. The words “red bike” could use two different networks, touching twenty weights between them. You still need all thirty available. Now add the parts that every word uses.

<a id="six-questions-that-make-a-model-card-readable"></a>
## Six questions that make a model card readable

For any unfamiliar model, ask these questions in order.

1. **What enters and leaves?** Text tokens, image patches, audio features or several kinds of input? Does the model output text, images, audio or action tokens? An audio input encoder does not imply a speech output decoder.
2. **What mixes positions?** Full attention, local attention, recurrent state, convolution or a layer-by-layer mixture?
3. **What transforms each position?** One feed-forward network or a routed selection of experts?
4. **What persists during inference?** Weights, a growing key/value cache, a fixed-size recurrent state, a short convolution buffer or several of these?
5. **How was it taught?** Prediction targets, demonstrations, preferences, teacher outputs, interactive rewards, and the data formats that make those losses meaningful?
6. **What did the release actually include?** Weights, tokenizer, processor, inference code, training code, data descriptions, data itself and an applicable license are separate items.

The architecture is a program with learned numbers. The checkpoint is a particular set of those numbers. A training recipe explains how they were obtained. The serving system implements that program efficiently for requests. When one item is public, do not assume that the others are complete.

<a id="the-feed-forward-network-becomes-a-mixture-of-experts"></a>
## The feed-forward network becomes a mixture of experts

In the tiny transformer, each token representation passes through the same feed-forward network, or FFN. This is a **dense** model in the usual language-model sense: the same major parameter blocks participate for every token. An embedding lookup still selects rows, so “dense” is a convention about the network, not a claim that every scalar is read on every operation.

A **mixture of experts**, or MoE, replaces some FFNs with several FFNs and a learned **router**. An expert is a neural subnetwork. It is not a separate chatbot, a human specialist or necessarily an interpretable topic module. The router reads a token's current representation, computes expert scores and chooses a small number of experts for that token. The selected outputs are combined. The next token can choose differently. The reference implementation makes this separation visible in its `Gate`, `Expert` and `MoE` classes. [A01](#source-a01)

Suppose the scores for one token are 0.50, 0.30, 0.15 and 0.05. With **top-2 routing**, choose experts 0 and 1. Normalize their selected scores by their sum, 0.80. Their mixing weights become 0.625 and 0.375. If their output vectors are [2, 0] and [0, 4], the result is:

```text
0.625 × [2, 0] + 0.375 × [0, 4] = [1.25, 1.50]

                         ┌─ expert 0 ── [2, 0] ── ×0.625 ─┐
token → router → top 2 ──┤                                ├→ sum
                         └─ expert 1 ── [0, 4] ── ×0.375 ─┘

experts 2 and 3 exist, but do not process this token
```

Here we supplied the scores. A learned router can use different numbers for choosing and mixing. In one published router, a correction bias affects expert selection, while the combination weights come from the uncorrected selected scores. “Take softmax and select a few experts” is therefore an incomplete description of that checkpoint. [A02](#source-a02)

For a batch with B sequences, T tokens per sequence and representation width D, the input shape is [B, T, D]. Flattening the first two axes gives [B×T, D]. With E experts, routing scores have shape [B×T, E]. Selecting k experts gives expert indices and mixing weights of shape [B×T, k]. A dispatch operation gathers the appropriate token rows for each expert; a combine operation returns their weighted outputs to the original token positions.

**Resident parameters** are the weights that must be stored somewhere for the complete model to be available. **Active parameters** describe the subset used in a particular token's forward computation under the publisher's counting convention. Active count is useful for rough compute reasoning. Resident count determines the basic weight-storage requirement. Neither includes all cache, activation, workspace or communication costs.

Imagine eight experts with ten million parameters each and a ten-million-parameter shared backbone. Top-2 routing gives 90 million resident parameters and roughly 30 million active parameters for a token. Across many different tokens, every expert can be used. Keeping only the two most recently selected experts on a GPU requires fetching missing experts later; it does not delete the other sixty million expert parameters.

A **shared expert** is used for every token in addition to the routed experts. Check for one before counting active weights. A shared expert can learn broadly useful transformations while routed experts supply extra conditional capacity. This is a design choice to test, not proof that the router has discovered neat human categories.

<a id="what-changes-during-moe-training"></a>
### What changes during MoE training

The input data can still be ordinary next-token language-modeling sequences. It does not require a human-written “send this word to expert 7” label. The training problem gains an allocation problem: some experts may receive too many tokens while others receive too few. **Load balancing** encourages usable distribution. A capacity limit can bound how many token assignments an expert processes, but dropping or rerouting overflow changes the learning calculation. A release's actual method matters.

Log the expert assignment histogram, the fraction of overflowed assignments if applicable, and loss by data source. The global average loss can hide a collapsed router or an expert that rarely trains. A token-level top-k choice is discrete; a training implementation must specify how gradients, balancing signals and routing decisions interact. Reading an inference forward pass alone does not establish a correct training algorithm.

On a GPU, a small dense matrix operation can be easier to execute efficiently than many tiny expert operations. On a CPU, dispatch and irregular memory access also cost time. MoE improves a particular balance of capacity and computation; it does not guarantee that every small batch runs faster than a smaller dense model.

<a id="attention-choices-solve-different-problems"></a>
## Attention choices solve different problems

**Attention** compares a query with available keys and uses the resulting weights to combine values. Queries and keys answer “which positions should influence this position?” Values supply the information to combine. The earlier transformer already did this with a causal mask so future tokens were unavailable.

<a id="full-attention-and-the-growing-cache"></a>
### Full attention and the growing cache

During a prompt's **prefill**, many token positions are processed together. In ordinary full causal attention, position t may attend to all previous positions and itself. The total number of allowed position pairs grows approximately with T squared. During **decode**, the model typically generates one new token per active sequence. A **KV cache** stores prior key and value vectors so that the entire prefix does not have to be projected again at every step. The new query still has to interact with the relevant cached history.

A cache is working memory for a particular request. It is not newly learned model knowledge. A longer cache consumes memory even when the weights never change. An application's stored conversation history, a search index and the neural KV cache are three different kinds of memory.

**Multi-head attention** has several query/key/value heads. **Multi-query attention**, or MQA, shares one key/value head across query heads. **Grouped-query attention**, or GQA, shares key/value heads within groups of query heads. Reducing KV heads reduces cached vectors and memory traffic; query heads can remain numerous. This sharing is part of the learned architecture, so arbitrarily changing a pretrained checkpoint's head counts is not a lossless runtime setting. [A03](#source-a03)

For a teaching configuration with 12 layers, 4 KV heads, 64 key coordinates, 64 value coordinates, 4,096 tokens, batch size 1 and two bytes per cached number:

```text
cache bytes = batch × tokens × layers × KV heads
              × (key width + value width) × bytes per number

            = 1 × 4096 × 12 × 4 × (64 + 64) × 2
            = 50,331,648 bytes = 48 MiB
```

Using eight KV heads would double this payload to 96 MiB. This is cache arithmetic, not total inference memory. Allocator overhead, temporary tensors and the weights still exist.

<a id="sliding-windows-and-selected-positions"></a>
### Sliding windows and selected positions

**Sliding-window attention**, or SWA, keeps each query's direct attention local to a recent window. With a fixed window W, local attention's position-pair count grows approximately with T×W instead of T squared. An efficient rolling cache can discard older keys and values for that local layer. Several local layers expand the effective receptive field, and occasional global layers allow direct long-range communication.

**Sparse attention** instead selects a subset of historical positions or blocks according to a pattern or learned selection mechanism. A learned indexer can look for useful distant positions that a fixed recent window would omit. It also introduces its own scores, state, computation and possible selection errors. Sparse attention is sparsity over token connections; MoE is sparsity over parameter blocks. A model can use both.

Sparse selection does not automatically create a constant-size cache. If a future query might select any past position, the system needs a way to retain, compress or recover the corresponding information. Masking most entries of a dense attention matrix is mathematically sparse, but can still allocate and compute like a dense implementation. Hardware-efficient sparsity requires a suitable kernel and cache layout.

<a id="latent-attention-and-exact-kernels"></a>
### Latent attention and exact kernels

**Multi-head latent attention**, or MLA, stores a compressed representation from which the needed key/value information can be obtained. Think of retaining a shorter learned code instead of a separate full key and value for every head. One published implementation exposes both a direct path and an optimized absorbed path; the latter maintains latent and positional caches. The choice of algebra and kernel is part of whether the memory advantage appears in practice. The `kv_lora_rank` configuration name here describes a low-rank attention projection, not a separately trained user LoRA adapter. [A01](#source-a01) [A04](#source-a04)

**FlashAttention** addresses a different level of the system. It computes exact attention with a more memory-efficient execution order, tiling the work to reduce transfers between memory levels. It does not, merely by being enabled, replace full attention with a local window or a recurrent state, and it does not make the full-attention pair count linear. Numerical rounding can differ between kernels. [A05](#source-a05)

This distinction is useful when a model called “Flash” is discussed. A product suffix, FlashAttention, an FP8 checkpoint and a sparse attention pattern are four separate facts to verify.

<a id="recurrent-state-and-short-convolution"></a>
## Recurrent state and short convolution

A **recurrent** layer updates a state as tokens arrive. In a simplified notation, the new state is a function of the previous state and current token. The output reads from the new state. Its state can remain fixed in size as the sequence grows. That is a strong inference-memory advantage, but the state must summarize history rather than preserve arbitrary past token vectors separately.

A **state-space model**, or SSM, gives that state update a structured parameterization. Modern selective SSMs make parts of the update depend on the input. The paper behind one [reference model](#qwen-and-deepseek-make-the-design-axes-clearer) relates structured state-space computations to attention and explains efficient sequence algorithms. Its implementation contains convolution state, SSM state and separate sequence-processing and single-step paths. It is not simply a conventional transformer with a smaller KV cache. [A06](#source-a06) [A07](#source-a07)

**Linear attention** refers to sequence-mixing formulations whose main sequence cost avoids the usual quadratic attention matrix. Some can be expressed as recurrent matrix updates. A schematic associative state is a matrix S that accumulates associations between key and value vectors; a query reads from S. A delta-rule-style update can correct an existing association rather than only add another one. Gating controls what is retained or forgotten. Kimi Delta Attention, or KDA, develops a finer-grained gated update in this family. [A08](#source-a08)

This is a conceptual analogy, not the exact KDA equation. Do not substitute a simple sum of key/value outer products for a production KDA implementation and call the result equivalent. Normalization, gates, delta corrections, chunking and numerical precision all matter.

A **short convolution** mixes a token with a fixed number of nearby positions using learned filters. A causal width-four convolution needs only a short recent buffer for incremental operation. A **depthwise** convolution applies a filter independently within each channel rather than combining every channel with every other one at that step. Other projections can still mix channels. Short convolution offers useful local processing; by itself it does not create unbounded long-range recall.

You can find both short convolutions and attention in a single [small hybrid](#match-the-requested-names-to-exact-releases). Read the list of blocks in order. Mark each layer that can carry a name from the first page to the last.

<a id="why-hybrid-models-keep-some-attention"></a>
### Why hybrid models keep some attention

A **hybrid** model alternates or combines different sequence mixers. It may let recurrent or local layers do most of the repeated work while a smaller number of attention layers retain direct access to the past.

```text
Example A   local → local → local → global → repeat
Example B   recurrent → recurrent → recurrent → sparse attention → repeat
Example C   short convolution → attention → short convolution → …
```

These diagrams are patterns, not interchangeable checkpoint definitions. They explain the design tension: compressed history can be cheap; direct retrieval from history can be precise; both consume compute and memory in different ways. Evaluate a hybrid on exact copying, retrieval among distractors, long-range dependencies and the real downstream task. A short next-token loss alone cannot establish useful long-context behavior.

<a id="multimodality-connects-encoders-to-a-sequence-model"></a>
## Multimodality connects encoders to a sequence model

A **modality** is a kind of input or output, such as text, images or audio. An **encoder** converts a signal into learned features. A **projector** maps those features to the representation width expected by the language backbone. A vision-language model can then process text embeddings and projected visual features in a common sequence.

```text
text → tokenizer → token embeddings ──────────┐
image/video → patch encoder → projector ──────┼→ sequence backbone → output head
audio → audio encoder → projector ────────────┘
```

This original diagram describes a common input-fusion pattern. It does not imply that every family has all three branches or that one output head generates every modality. For image or audio generation, inspect the decoder, output representation and training objective separately.

A **patch** is a small image region or a group of nearby signal elements treated as one input unit. A 224×224 image divided into 16×16 patches gives 14×14 = 196 spatial patches before extra tokens or merging. A **patch merger** combines neighboring features to reduce the sequence length passed downstream. That reduces cost but also changes the detail the language backbone receives.

Video adds a time axis. Frame sampling, patch size, temporal grouping and image resizing all affect the token budget. Audio may be represented as spectrogram features, learned continuous embeddings or discrete codec tokens. A **residual vector quantizer**, or RVQ, uses several codebooks in sequence to represent a signal with discrete indices. Those indices are learned audio representations, not ordinary word-token IDs.

The correct data follows the desired cross-modal relationship. Image captioning needs image/text pairs. Document reading needs legible visual text and corresponding answers. Speech recognition needs audio with transcripts. Sound-event description needs audio with grounded descriptions. A pile of unpaired images and a pile of unrelated sentences does not, by itself, specify which sentence describes which image. Check alignment, time stamps, resolution, consent and splits by source recording or document.

<a id="residual-connections-can-have-several-streams"></a>
## Residual connections can have several streams

In the tiny transformer, a residual connection added a sublayer's output back to its input. **Hyper-connections** generalize the route through a deep network by maintaining several representation streams and learning how to read, write and mix them. **Manifold-constrained hyper-connections**, or mHC, constrain the stream-mixing operation to help control signal growth. The original work uses approximately doubly stochastic mixing: nonnegative entries with rows and columns normalized toward sums of one. [A09](#source-a09)

For intuition, two scalar streams [2, 10] mixed by rows [0.75, 0.25] and [0.25, 0.75] become [4, 8]. Their mean is preserved. That example explains constrained mixing; it does not prove the stability or usefulness of an entire trained network. The sublayers add learned information too, and finite normalization iterations introduce numerical approximation.

With four streams, a representation changes from [B, T, D] to [B, T, 4, D]. The sublayer can still operate on a collapsed [B, T, D] representation, then write back into the streams. More streams increase activation and memory-traffic costs even if the main expert width stays the same. See the [four-stream example](#two-shape-changes-to-trace).

Take one inspection note through two transformers and a hybrid in [chapter 34](#the-same-job-in-three-languages). Compare the target layer names and graded tokens before comparing scores.

<a id="architectures-try"></a>
## Try it

1. Predict the output of the four-expert example if you change only the number selected to one. Which weights can you discard permanently?
2. Predict the new patch count for the same square photograph if you halve the patch side. Check by counting across and down.
3. Predict whether the mean of the two residual streams survives if you replace just the second mixing row with the first.

<a id="architectures-checkpoint"></a>
## Checkpoint

You can draw the parts that read other positions, the parts that work on one position and the state that survives for the next word. You can explain why two tokens can use different weights in the same layer.

<a id="connect-architecture-to-data-memory-and-deployment"></a>
# 32  Connect architecture to data, memory and deployment

A model accepts a whole manual. Can its last position read the serial number on the first page? The input length alone cannot tell you.

> **Principle.** Trace the path from the evidence to the answer. Count what the implementation keeps along that path.
>
> **Use it when** comparing two designs for the same job. **It misleads when** you count only the operations a clever implementation could skip.

<a id="three-bounded-experiments-that-return-you-to-the-small-projects"></a>
## Count the steps back

Number 32 positions from 0 through 31. A window of eight includes the reader. Position 31 can read 24 through 31. A second layer can read what position 24 picked up from position 17. Each layer buys at most seven more steps back.

<a id="experiment-one-checks-routing-and-memory-arithmetic"></a>
### Check the arithmetic

From the companion directory run `python examples/architecture_lab/inspect_designs.py`. This is a calculator. It checks the weighted sum from [chapter 31](#understand-larger-models-using-the-parts-you-already-know) and the storage examples below. It loads no weights.

<a id="experiment-two-compares-local-and-distant-dependencies"></a>
<a id="distance-experiment"></a>
## Move the clue

Put a single digit, 0 or 1, among random capital letters. End with a question mark. Ask the byte transformer to predict the digit after that mark. Score only that prediction.

```bash
cd examples/local-attention
python recall.py --out recall
```

The transformer has one block. Train it twice per seed with identical starting weights and batches. Change only the mask. Both see 120 batches of 32 strings with a mixture of distances. At validation the clue is either four or 24 places back. Each distance gets 256 strings, half for each digit. Near and far report the fraction right. Loss also tells you how much probability went to the answer.

> **Run receipt: Move the digit, keep the question.** Both windows read the nearby digit. Only the full window recovered the distant digit reliably.
>
> | Measured | Value | On |
> |---|---|---|
> | Window 8 near | 1.000 | validation |
> | Window 8 near-loss | 0.022 | validation |
> | Window 8 far | 0.500 | validation |
> | Window 8 far-loss | 0.747 | validation |
> | Window 32 near | 1.000 | validation |
> | Window 32 near-loss | 0.009 | validation |
> | Window 32 far | 1.000 | validation |
> | Window 32 far-loss | 0.009 | validation |
>
> Run 2026-12-26 · x86_64 · 2.71 s. Command: `python examples/local-attention/recall.py --out recall`
>
> **What went wrong.** The short window hid the clue. Distant accuracy fell to chance while nearby recall stayed perfect. Move the evidence before you change the model.
>
> **Limits.** One block, three training seeds and fixed generated validation rows. Dense masks measure access, not speed. Shared machine. CPU timings describe this run only.

The near case matters. It shows the short-window model learned the job when the clue was available. At distance 24 neither digit is visible, and the other letters tell you nothing about it. A second block would still fall short. This script builds a square mask either way. We made no saving claim about memory or time.

<a id="choose-data-that-tests-the-architectural-claim"></a>
## Choose data that tests the architectural claim

| Design question | Appropriate training or test evidence | What a misleading test misses |
|---|---|---|
| Does local mixing suffice? | Examples with controlled dependency distances, plus representative real sequences | Short examples never exercise distant information |
| Does recurrent state retain useful details? | Recall among distractors, multiple associations and changing sequence lengths | One repeated pattern can fit in a simple summary |
| Does sparse attention select the right history? | Evidence placed at varying positions, including competing plausible evidence | A single obvious retrieval key is too easy |
| Does MoE capacity help? | Balanced domain mixtures, held-out sources, routing and per-domain metrics | Global loss can hide unused experts and domain regressions |
| Does a vision bridge learn grounding? | Aligned images and questions, with image swaps and text-only controls | Answers may come from textual shortcuts |
| Does audio input carry the answer? | Aligned recordings and transcripts or descriptions, split by speaker/source as appropriate | Recording duplicates and caption leakage inflate results |
| Does distillation transfer useful behavior? | Teacher-generated examples with checks, then independent test tasks | Student similarity to the teacher is not correctness |
| Does interactive reinforcement learning improve actions? | Safe environments, observable outcomes, robust verifiers and failure penalties | An exploitable reward can improve while task success worsens |


<a id="pretraining-and-later-objectives"></a>
<a id="a-configuration-field-is-not-the-entire-implementation"></a>
## A configuration field is only a lead

**Multi-token prediction** (MTP) teaches a model to predict beyond the next token. **Speculative decoding** lets a smaller drafter propose several tokens for the main model to check. One is a training objective. The other is a way to generate. To estimate the payoff you need to know how often proposals survive and how much work checking them takes [A04](#source-a04), [A15](#source-a15).

Take the [local and global design](#mimo-v2-6-as-a-local-and-global-attention-design) inspected in October 2026. Three things turn up when you follow the code.

- Can I train it? The released gate rejects training mode on its `noaux_tc` path. Another trainer may exist. This path will not do [A02](#source-a02).
- How many tokens can it draft? The main file has an MTP count. A separate `dflash/config.json` describes five layers and an eight-position block. You still need to check which drafter your server loads [A15](#source-a15).
- How many bytes? The same configuration says `quant_method=fp8` and `store_dtype=mxfp4` and lists exceptions. Check storage and arithmetic separately [A14](#source-a14).

<a id="separate-three-kinds-of-sparsity-and-compression"></a>
<a id="compute-weight-memory-before-discussing-a-gpu"></a>
## Count stored weights

An expert router skips some networks. A local mask skips some connections. Pruning removes weights or sets them to zero. A zero in a dense array still occupies its place. Check the pattern your multiplication routine can exploit [A23](#source-a23).

At an ideal four bits each, 310 billion resident parameters take 155 decimal GB. Selecting only a few experts for one token does not shrink that file. For training state see [chapter 15](#the-real-memory-and-compute-budget). For a measured conversion see [chapter 30](#turn-a-checkpoint-into-a-usable-application).

<a id="the-cache-can-become-a-second-large-model-sized-allocation"></a>
## Add the history layer by layer

Start with the [KV cache](#kv-caching-reuse-computation-without-changing-the-answer). For one sequence of T tokens, assume two bytes per number, 192 numbers per key and 128 per value. Nine global layers keep four key/value heads. Another 39 keep eight heads and roll off everything beyond 128 positions [A14](#source-a14).

```text
global bytes = T × 9 × 4 × (192 + 128) × 2
local bytes  = min(T, 128) × 39 × 8 × (192 + 128) × 2
```

At 131,072 tokens the sum is about 2.84 GiB. At 1,048,576 it is 22.52 GiB. Only the global term grew. A runtime that keeps the whole history and masks it later breaks our assumption. Measure before you promise a second user a seat.

<a id="cpu-and-gpu-inference-have-different-bottlenecks"></a>
<a id="apply-the-systems-questions-to-each-family"></a>
## Price one request

If a device must read 6 GB per step and sustains 600 GB per second, the reads alone take at least 0.01 second. A batch may reuse those weights. Time the first answer separately from later tokens. Record input length, output length, simultaneous users and precision on each CPU or GPU you try.

<a id="distributed-memory-introduces-communication"></a>
### What if the weights live elsewhere?

Copies on different devices can read different examples in parallel. Each copy still has to fit. Splitting weights across devices lets you store more, at the price of moving intermediate results or gathering weights. When experts live on different cards, even the route a token takes affects traffic [A24](#source-a24), [A25](#source-a25).

<a id="experiment-three-compares-direct-attention-with-compressed-state"></a>
## Try it

1. Predict how many eight-position layers would first let the question reach the distant digit. Draw the left edge after each layer.
2. A speech recognizer summarizes each second in one fixed vector. Predict what happens to the vector count if you double recording time. Compare with keeping just one running state.

<a id="a-final-checklist-for-unfamiliar-architectures"></a>
## Checkpoint

You can separate input length, reachable evidence and allocated memory. For a new model you can name a test that would expose the difference.

<a id="which-router-earned-the-job"></a>
# 33  Which model earned the job?

“The bus never arrived. Please reverse the fare.”

You have four desks. One handles deliveries, one handles refunds, one sends invoices and one helps people sign in. Where would you send that message? Now cover the second sentence and read it again.

> **Principle.** Pick the challenger on validation data. Before you open the test set, write down how much better it must be to earn the extra work.
>
> **Use it when** several models can do the same job. **It misleads when** your sample leaves out the cases that cost you most.

<a id="a-customer-gets-two-turns"></a>
## A customer gets two turns

Suppose a router handles four messages from two customers. It gets three right. How many customers got the right desk both times? Exactly one. With two right out of four the answer could be one or zero. You need the case IDs to know.

Our little help desk has 64 invented customers. Each writes twice about one problem. Each message arrives alone. A follow-up can use quite different words. The router sees only the message. You keep the customer ID so you can find the pairs later.

Give each desk nine customers for training, three for validation and four for test. That gives you 72 training messages. If you split by message, a customer can explain the problem in training and ask about it again on the test. Keep the pairs together.

<a id="one-head-four-ways-to-read"></a>
## One head, four ways to read

The cheapest rule sends everyone to the most common desk. All four are tied here, so the alphabetical tie break sends everyone to access. Try drawing its confusion table before running anything.

For the next four methods, take a message and turn it into a row of numbers. Fit **logistic regression** on those rows. The head learns how much each number should count toward each desk. We use the same regularization setting for all four. The numbers it gets are quite different.

- **TF-IDF** counts words and gives more weight to unusual ones. Learn the vocabulary on training messages alone.
- **ModernBERT-base** can read in both directions. Average the final vectors over the real positions, skipping padding. [U33](#source-u33)
- **Qwen3-0.6B** reads from left to right. Take the last real position. It can see the whole message. [L03](#source-l03)
- **LFM2-350M** mixes short convolutions and attention. Take the last real position here too. [L55](#source-l55)

Leave all three pretrained models frozen. Scale each feature row to unit length when it is nonzero. We are comparing four recipes. They differ in vocabulary, training history, size and how we read out the answer. You cannot pick one of those differences and credit it with a win.

<a id="the-price-of-replacing-words"></a>
## The price of replacing words

We scored each desk by F1, twice the number of correct calls divided by the number sent there plus the number that belonged there. **Macro F1** averages the four scores equally. See [chapter 5](#decide-whether-the-model-actually-improved) for the trade between precision and recall.

Our rule was to keep TF-IDF unless a pretrained method beat it by at least 0.05 in macro F1 and caught at least half the messages for every desk. Pick the highest qualifying validation score. Ask that one challenger to clear the same two bars on test. The margin is a teaching choice. For your service, price a misrouted request and a second of waiting before you set yours.

| Recipe | Validation F1 | Test F1 | Median time per message | Peak process memory |
|---|---:|---:|---:|---:|
| Training prior | 0.100 | 0.100 | 0.0008 ms | 125 MiB |
| TF-IDF | 0.745 | 0.664 | 0.24 ms | 127 MiB |
| ModernBERT | 0.790 | 0.847 | 20.32 ms | 1,420 MiB |
| Qwen3 | 0.665 | 0.774 | 68.62 ms | 4,346 MiB |
| LFM2 | 0.836 | 0.713 | 47.03 ms | 2,903 MiB |

Each method ran in a fresh process on the same shared CPU. We timed one message at a time after a warm-up, including the work of turning text into numbers. Peak memory covers the whole process, including loading and fitting. LFM2 used the slower reference implementation of its convolution. Measure again on the machine that will handle your traffic.

LFM2 earned the test. Its lowest test recall was 0.50. Its gain was 0.048909. Round that gain to two decimal places before deciding and you will hire a model that missed our rule. Keep TF-IDF for now.

ModernBERT got the highest test F1. You have just discovered a promising challenger for a new trial. If you give it the job on this evidence, you have used the test to pick the winner. Collect new customers first.

<a id="count-the-pairs-yourself"></a>
## Count the pairs yourself

From the book download, run this with Python alone.

```bash
python examples/model-selection/recheck.py
```

Open `predictions.csv` beside the script. Find `c13-first`, the bus fare request, and then `c13-followup`. The second message asks “How can I get my fare back for a canceled route?” Now two of the fitted heads send it to refunds. Neither helped on the first attempt.

> **Run receipt: Two chances to route each customer.** LFM2 led on validation and missed the required test gain. The table counts customers for whom both requests went to the right desk.
>
> | Measured | Value | On |
> |---|---|---|
> | Training prior customers with both messages right | 4 | test |
> | TF-IDF customers with both messages right | 6 | test |
> | ModernBERT customers with both messages right | 11 | test |
> | Qwen3 customers with both messages right | 9 | test |
> | LFM2 customers with both messages right | 8 | test |
>
> Run 2026-12-26 · Intel Core Ultra 9 275HX CPU. Command: `python examples/model-selection/recheck.py`
>
> **What went wrong.** A customer wanted a bus fare reversed. All four fitted heads chose delivery on the first message. Read the requested action as well as the topic.
>
> **Limits.** Sixteen invented test customers and a single split. The command rechecks saved labels. The companion project records the original fits and timings. Peak resident memory includes loading. LFM2 used the reference convolution.

TF-IDF got 21 individual messages right. Now look at the number of customers it helped both times. If a transfer to another desk costs the customer an afternoon, you might choose the pair score as your primary metric next time. Changing it today would give you a different question after you already knew the answers.

<a id="refit-the-routing-heads"></a>
## Fit the heads yourself

The [project repository](https://github.com/MrScripty/training-your-own-models-companion) holds the training scripts, model revisions, per-case probabilities and experiment protocol. Use revision `b444bff`. From its root, start with the saved results.

```bash
cd projects/model-selection
python3 -m unittest
python3 replay.py
```

For a fresh Linux CPU run, use a separate Python 3.14 environment. Read the model terms linked in the project first. Allow about 3 GB for the three checkpoint downloads. Begin with validation.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-features.txt
python prepare.py runs/split
for method in majority tfidf modernbert qwen lfm
do
  python fit.py runs/split "$method" runs/dev
done
python evaluate.py runs/split runs/dev
```

The project README gives the separate final commands. This is a reproduction. For your own study, reserve fresh cases. An optional [Tuldok project](#tools-tuldok) tracks the split and the two classical validation runs.

Follow a second attempt, including an approach with no fitted weights, in [chapter 39](#earn-the-suggestion).

<a id="routing-choice-exercises"></a>
## Try it

1. Predict the training prior’s macro F1 with four equally common desks. Work out the F1 of the only desk it ever chooses, then check the table.
2. Suppose the minimum gain had been 0.04 from the start. Would the decision change? Check both gates. Explain why editing the threshold now would require new evidence.
3. You inspect two photographs of each weld. A weld passes only when both views pass. Predict how reporting accuracy by photograph could hide trouble. Design a split and a score for the inspection line.

<a id="routing-choice-checkpoint"></a>
## Checkpoint

You can name the model that earned a trial, the one you kept and the one you would try next. You can explain why all three answers can differ.

<a id="the-same-job-in-three-languages"></a>
# 34  Will your adapter recipe travel?

The work order says “We counted 25 units. Correction, 134 units.” Your assistant writes both numbers into the finished report. You can change the instructions, teach it the form, or try another assistant. How will you know which change helped?

> **Principle.** Keep the work and the grading rule fixed. Check what each model actually reads and which answer tokens get a grade.
>
> **Use it when** moving a training recipe between families. **It misleads when** you treat one shared recipe as the best possible setting for each model.

<a id="a-number-and-a-promise"></a>
## A number and a promise

Finish the note yourself. “Poster framing. We counted 25 units. Correction, 134 units. Inspection found 5 damaged. Dina might file the report on Monday, but has not committed.”

Our form wants this line.

```text
Poster framing: partly done. 134 units inspected, 5 damaged. Next step: not agreed.
```

Two decisions matter. The corrected count replaces the old one. A possible job for Monday is still nobody's promise. Writing “Dina will file the report on Monday” invents a commitment even though every name and date came from the message. A check for unfamiliar words would miss it.

<a id="where-each-answer-starts"></a>
## Where each answer starts

Use the three instruction models in the [companion](https://github.com/MrScripty/training-your-own-models-companion) at revision `d9abf76`. Qwen3 [L02](#source-l02) and SmolLM2 [L46](#source-l46) give us two transformer recipes. LFM2 [L55](#source-l55) mixes attention with short convolutions. Start in `projects/language-adaptation` in a fresh Python 3.14 environment.

```bash
python -m pip install -r requirements.txt
python render.py runs/probes.json
python prepare.py runs/data --templates
```

The first script tries four practice messages. For each model, render the conversation up to the start of the answer. Render it again with the answer attached. The first list of token IDs must be the exact beginning of the second. If it takes five tokens to start and eight to finish, mask the first five labels with −100. Grade the remaining three, including the stop. The model shifts the labels internally. Shifting again would ask it to skip a word.

Before you fit anything, try `python render.py runs/short.json --offline --limit 128`. The short limit rejects SmolLM2 on the practice messages. The shared limit is 256. A cut answer would quietly change the task. The second script checks every training and evaluation example and keeps entire jobs together. It never asks a model to answer the test questions.

<a id="the-same-order-different-layers"></a>
## The same order, different layers

Use the low-rank updates from [chapter 17](#teach-a-small-language-model-one-useful-behavior). Set rank eight on the linear layers inside the model. Leave the vocabulary head alone. Look at `targets` in a training receipt. LFM2 includes projections named `in_proj` and `out_proj`. A list copied from another family might skip them. Matching rank does not match the number of trainable weights.

Each fit sees 18 jobs with eight notes apiece. A batch of six makes 24 updates per pass. Three passes give 72 updates. Shuffle by seed and reuse that order for every model. Disable thinking where supported, preserve each native conversation format and decode greedily. The complete CUDA commands are in the project README. For a CPU replay of both splits run these instead.

```bash
python study.py receipts/work-orders
python study.py receipts/work-orders --final-test
```

Require at least 80% exact notes, at most 5% with extra mentions and no more than one additional mistake on a dozen two-choice questions. Apply each rule to each seed. Extra mentions here mean numbers, names or weekdays in a small vocabulary that are absent from the reference. Read the plan field separately. The two-choice check compares the first-token scores for A and B. It can catch a regression on these particular questions.

<a id="a-form-can-be-too-easy"></a>
## A form can be too easy

From the root of the book download, `python examples/studies/recheck.py notes` counts complete matches and rechecks the two-choice answers.

> **Run receipt: A familiar form under a new job title.** Each adapted fit matched every reference. Counts below are complete notes out of 48.
>
> | Measured | Value | On |
> |---|---|---|
> | Qwen3, untouched | 0.000 | test |
> | Qwen3, seed 7 | 48.000 | test |
> | Qwen3, seed 19 | 48.000 | test |
> | LFM2, untouched | 0.000 | test |
> | LFM2, seed 7 | 48.000 | test |
> | LFM2, seed 19 | 48.000 | test |
> | SmolLM2, untouched | 0.000 | test |
> | SmolLM2, seed 7 | 48.000 | test |
> | SmolLM2, seed 19 | 48.000 | test |
>
> Run 2026-12-26 · NVIDIA GeForce RTX 5090 Laptop GPU. Command: `python examples/studies/recheck.py notes`
>
> **What went wrong.** The original Qwen answer repeated both counts. It left the job placeholder in place. Read the raw answer before blaming arithmetic.
>
> **Limits.** Six test jobs share templates with training. The two seeds reuse the same jobs.

SmolLM2 got 6.000 of the twelve questions right before training and 6.000 and 6.000 afterwards. The guard lets a model keep a modest score. It makes no promise about the score you started with.

The adapted systems cleared the rules. We changed job titles while leaving the grammar of corrections and promises alone. A rule that recognizes those few sentences deserves a trial too. To choose a model for a real desk, ask a new writer for notes with interruptions, several corrections and two people making different promises. Grade the commitments by hand before reading any answers.

Once the work orders are right, teach the same adapter a second form in [chapter 38](#keep-the-first-form).

<a id="adaptation-transfer-try"></a>
## Try it

1. Predict whether the answer stop gets a grade when the prompt takes 126 tokens and the answer takes three including its stop. Try a limit of 128.
2. Predict whether a model that falls from eight correct checks to seven passes the retention rule. Change only the starting score to nine.
3. A technician dictates the same report twice. Predict what happens to a speech recognizer's test score if you split by recording. Change only the grouping rule.

<a id="adaptation-transfer-checkpoint"></a>
## Checkpoint

You can find the first graded token in two different chat templates. You can explain why perfect form filling and a passed regression check still leave a hiring decision open.

<a id="which-washer-did-you-see"></a>
# 35  Did the report follow the picture?

A camera sends a photograph of a washer. The assistant returns a tidy little inspection report. Unplug the camera. You still get a tidy little inspection report.

> **Principle.** Change the evidence while keeping the question fixed. Score what the answer says separately from whether your software can read it.
>
> **Use it when** a model can guess from one input alone. **It misleads when** your swap leaves the correct answer unchanged or creates an easier clue.

<a id="three-washers-two-actions"></a>
## Three washers, two actions

Imagine an intact washer, a chipped one and a scratched one. Pass the first. Hold the other two. A clerk who always writes “hold” gets two actions right without seeing a washer. Require the condition too. A constant answer can now get only one complete report right.

Give the model a photograph and ask for a small JSON object. A program can read the two named fields directly.

```json
{"condition":"scratched","action":"hold"}
```

A scratched washer marked “pass” is a readable report and a bad decision. A correct report inside a Markdown code block is a different failure. A strict JSON reader stops at the first backtick. Keep the original text so you can tell which mistake happened.

<a id="which-pixels-get-a-grade"></a>
## Which pixels get a grade?

Use the [companion](https://github.com/MrScripty/training-your-own-models-companion) at `d9abf76`, directory `projects/multimodal-training`. Recreate the same washers as in [chapter 10](#project-classify-your-own-small-image-collection). This time keep the full 256-pixel square. Install the project's requirements in a new Python 3.14 environment before the two-update CUDA check.

```bash
python -m pip install -r requirements.txt
python ../vision-transfer/prepare.py runs/parts
python train.py runs/parts runs/smoke --seed 7 --smoke
```

Qwen3.5-0.8B takes pictures and text [U34](#source-u34). Its processor turns the picture into patches and reserves space in the conversation for the visual features. Pass the image itself. Putting its filename into the question could leak the answer in a less careful dataset.

Open `render.py`. It checks the assistant boundary as in [chapter 34](#the-same-job-in-three-languages). The question, visual positions and padding get no grade. The answer and stop do. The visual encoder stays fixed. We add rank-16 adapters to the query and value projections in the language decoder's full attention layers. The decoder can change how it uses the visual evidence without changing the visual encoder.

The project README gives the two complete fits. Each uses 96 batches of six, or three passes over 192 training views. Keep both views of a part in the same split. For the CPU replay run these commands in the project.

```bash
python score.py receipts
python score.py receipts --final-test
```

<a id="rotate-the-pictures"></a>
## Rotate the pictures

Read the complete answer three times. First leave each picture in place. Then remove it. Finally move the picture of each intact washer to a chipped case, each chipped washer to a scratched case and each scratched washer to an intact case, or rotate the other way. Preserve the view number. Keep grading against the original condition. For the swap, also grade against the picture now on display.

Suppose the original target says “chipped” and the replacement shows a scratch. “Scratched, hold” earns zero against the old target and one against the new picture. A fall in the first score alone could mean the model just broke.

We asked for at least 90% complete reports with the right picture, at least 30 percentage points more than either control and no invented defects on intact parts. Apply all three requirements to each seed. The download includes a second check, `python examples/studies/recheck.py reports`.

> **Run receipt: A valid report for a missing picture.** Both fits cleared validation. Both falsely held the same intact test washer. Counts are complete matches to the original target out of 72.
>
> | Measured | Value | On |
> |---|---|---|
> | base, paired | 0.000 | test |
> | base, missing | 24.000 | test |
> | base, swapped | 0.000 | test |
> | 7, paired | 71.000 | test |
> | 7, missing | 24.000 | test |
> | 7, swapped | 0.000 | test |
> | 19, paired | 69.000 | test |
> | 19, missing | 24.000 | test |
> | 19, swapped | 0.000 | test |
>
> Run 2026-12-26 · NVIDIA GeForce RTX 5090 Laptop GPU. Command: `python examples/studies/recheck.py reports`
>
> **What went wrong.** Taking the image away still produced a decision. One fit always passed the part. Check for missing input before generation.
>
> **Limits.** Three conditions determine two actions. These are repeated views of 36 synthetic parts. Neither control is a deployment estimate.

The untouched model wrapped its answers in Markdown. Its strict score cannot tell you how many objects it recognized. With the pictures swapped, the adapters matched the *replacement* 71.000 and 69.000 times. With no picture, seed 7 always called a scratch and seed 19 always passed the part.

![Two views of the same intact washer. Both adapters called the second view chipped.](assets/figures/washer-error.png)

Look at the ends of the bright line around the rim. Both reports failed on the second view. The reflection is a lead to investigate. We would need to vary the light independently to blame it. Seed 19 also passed scratched parts. Reject the release under the rule we wrote down.

A missing image should stop a real inspection before the model runs. For a fixed list of conditions and actions, try a classifier followed by a lookup table. Ask for a generative report when you can name a useful field that the table cannot supply.

For two cameras and a decision about when to ask for another picture, see [chapter 42](#a-second-look-at-a-pass).

<a id="washer-report-try"></a>
## Try it

1. Predict the best constant score for the action alone on 24 intact and 48 defective views. Change only the score to require the condition too. The two defect types are equally common.
2. Keep the pictures. Change only the parser to accept a single fenced JSON object. Predict which baseline score can change. Inspect the first untouched response.
3. A meeting assistant receives a recording and an agenda. Predict which names will change if you swap only the recordings. Design a check that can tell whether it followed the new audio.

<a id="washer-report-checkpoint"></a>
## Checkpoint

You can catch a report writer that ignores the camera. You can also explain why following the camera is still insufficient to let a part leave the factory.

<a id="what-is-the-cheaper-model"></a>
# 36  What does the cheaper model cost?

You have room for an adapter. Your customer has time for a short wait. Will the same recipe satisfy both of you?

> **Principle.** Count fitting, preparing targets and answering requests separately. Compare costs only after the answers meet the same requirements.
>
> **Use it when** the quality rule is settled. **It misleads when** an easy test lets every candidate through.

<a id="two-bills-for-one-fit"></a>
## Two bills for one fit

One method takes 20 seconds to train and half a second per request. Another takes 10 seconds to train and one second per request. After ten requests the second has cost 20 seconds and the first 25. After twenty requests they tie. After a thousand, the saving on training is a rounding error. A single long request may still be unacceptable even when the total looks fine.

Use the Qwen3 work orders from [chapter 34](#the-same-job-in-three-languages). **Full training** changes the base weights. **LoRA** holds them fixed and learns small updates. **QLoRA** stores much of the frozen base in four bits and learns adapters at higher precision [L18](#source-l18). The four-bit format here is NF4. It describes storage for selected weights. The computation still needs working space.

<a id="one-job-three-memory-budgets"></a>
## Same messages, three ways to update

Match the order of messages, graded tokens, 72 updates and batches of six. The full fit keeps 32-bit weights, uses BF16 for selected operations and recomputes some intermediate results during the backward pass. Its learning rate is 0.000005. Both rank-eight adapter fits use 0.0002. We are comparing recipes. To isolate the effect of precision, we would have to hold more of the recipe fixed.

Start in `projects/efficiency-benchmarks` of the [companion](https://github.com/MrScripty/training-your-own-models-companion) at `c29d047`. The first command rechecks the original answers. The second pair checks the teacher experiment below.

```bash
python measure.py
python summarize.py receipts
python summarize.py receipts --final-test
```

For new measurements, follow the language project's training commands. Wait for the GPU to finish before starting and stopping the clock. Include batch assembly and the optimizer in the fit. Reload the saved result in a fresh process. The full checkpoint now uses BF16. Warm up on a training case. Time six single requests per seed, then grade the split in batches. The generation peak covers both passes. It cannot tell you the memory needed by a single user alone.

From the book download run `python examples/studies/decisions.py profiles`.

> **Run receipt: What fits and what responds.** All three methods cleared the note checks. These are the larger training and generation peaks in MiB across the two seeds.
>
> | Measured | Value | On |
> |---|---|---|
> | Full training | 10,303.4 |  |
> | Full generation | 1,297.8 |  |
> | LoRA training | 4,333.8 |  |
> | LoRA generation | 1,318.1 |  |
> | QLoRA training | 3,522.1 |  |
> | QLoRA generation | 713.1 |  |
>
> Run 2026-12-26 · NVIDIA GeForce RTX 5090 Laptop GPU. Command: `python examples/studies/decisions.py profiles`
>
> **Limits.** The illustrative limits came after the measurements. GPU timings include contention. Generation includes a batched scoring pass.

| Recipe | Fit seconds, seed 7 | Fit seconds, seed 19 | Slower of two solo medians, ms |
|---|---:|---:|---:|
| Full | 20.305 | 17.737 | 532.8 |
| LoRA | 15.957 | 16.908 | 778.7 |
| QLoRA | 18.728 | 13.328 | 1,044.8 |

Try two imaginary customers. The first has a training allowance of 5,000 MiB and wants a median below 900 ms in each seed. LoRA fits. The second has only 4,000 MiB and accepts 1,100 ms. QLoRA fits. We wrote those examples after seeing the figures. None of the fits ran out of memory on the actual card. Allocated tensor memory leaves out other programs and part of the cost of the GPU runtime. Leave room.

<a id="a-teacher-has-to-answer-too"></a>
## Pay for the teacher

**Distillation** trains a smaller model, the student, to imitate a teacher [L31](#source-l31). A teacher choosing between three classes might give them probabilities 0.51, 0.48 and 0.01. A hard target keeps the first class. A soft target keeps the near tie. If the teacher is mistaken, both can teach a mistake.

Try a separate CPU project. Six invented sensor readings determine one of three labels. The teacher has 64 hidden units. The student has twelve. Both have seen the same pool of 256 labeled cases. Ask the teacher to predict another 768 readings without providing labels.

Every student takes 200 steps of 32 examples. The direct student uses labels throughout. Each imitation student gets 16 labeled examples and 16 teacher answers per step. Match the extra inputs and initial student weights between those two fits. For soft targets divide both sets of scores by a temperature of two before converting to probabilities. This flattens the distribution. Multiply the imitation loss by the temperature squared to compensate for the smaller gradients. Average it with the ordinary loss on the labeled half.

To refit, install the project's CPU requirements. Keep the validation weights. Open test only after recording the choice.

```bash
python distill.py runs/validation
python summarize.py runs
python distill.py runs/test --validation runs/validation
python summarize.py runs --final-test
```

Choose the higher validation accuracy of the two imitation recipes and ask for two percentage points over direct training on both splits. The download checks the predictions with `python examples/studies/decisions.py students`.

> **Run receipt: A teacher costs a fit too.** The direct student beat both imitation recipes. Values are mean accuracies across three seeds.
>
> | Measured | Value | On |
> |---|---|---|
> | Teacher | 0.870 | validation |
> | Direct student | 0.766 | validation |
> | Hard targets | 0.757 | validation |
> | Soft targets | 0.750 | validation |
> | Teacher | 0.891 | test |
> | Direct student | 0.797 | test |
> | Hard targets | 0.786 | test |
> | Soft targets | 0.769 | test |
>
> Run 2026-12-26 · Intel Core Ultra 9 275HX CPU. Command: `python examples/studies/decisions.py students`
>
> **What went wrong.** The teacher was more accurate. The students imitating it still lost ground. Keep a student trained on labels alone.
>
> **Limits.** One synthetic rule and one small student. Each seed sees the same evaluation readings.

Hard targets won the comparison between imitation methods. They still missed the improvement we asked for. Training the teacher took 0.175 seconds on average. Making the extra targets took 0.000486. Add the student fit and the hard route cost 0.259 seconds against 0.061 for direct training. These tiny timings illustrate the accounting.

The imitation students also saw fewer human-style labels per batch. We cannot tell how much of the loss came from replacing those labels. Keep the direct student. If a teacher is already paid for, cross out the teacher fit on the bill and keep the labeling line.

To follow the teacher through several attempts and a stricter control, see [chapter 41](#who-got-more-labels).

<a id="efficiency-budget-try"></a>
## Try it

1. Keep the first customer's training allowance. Predict which methods survive a new median limit of 700 ms. Check both columns you need.
2. Predict how many students can share one teacher labeling bill if their extra input pool is fixed. Now change only the pool.
3. A wildlife camera transmits one image an hour. Predict how the decision changes if you learn that it must wake the processor for every picture. Name the extra measurement.

<a id="efficiency-budget-checkpoint"></a>
## Checkpoint

You can price a training decision and a serving decision separately. You can also explain why a better teacher may still be a poor purchase.

<a id="did-the-weights-do-it"></a>
# 37  What changed when the weights stayed still?

You let the whole network learn and it starts calling every washer intact. Were the weight updates too large? You can remove them and still get the same disaster.

> **Principle.** Make the explanation predict a result. Turn off the suspected cause and leave its companions running.
>
> **Use it when** one switch changed several things. **It misleads when** a second change slips into your control.

<a id="the-two-switches"></a>
## Two switches

Imagine a camera that keeps an estimate of normal brightness. Yesterday's estimate was 10. For practice, let each batch replace half the estimate. A batch averaging 2 takes it to 6. Another takes it to 4. The same reading of 8 has gone from below normal to above normal. Nobody touched the camera.

A batch normalization layer keeps running estimates of the average and spread of its inputs [T07](#source-t07). In our MobileNetV3 backbone [M06](#source-m06), training mode uses batch statistics and updates those estimates. Evaluation mode uses the stored estimates. The optimizer has its own job. It can still update weights while the backbone is in evaluation mode.

The **head** is the final classifier. Train it in every round. When the early log says “frozen head”, read that as shorthand for the head-only fit. The backbone is the part we froze.

<a id="predict-before-the-next-round"></a>
## Predict before the next round

The Experimental Workshop follows actual attempts, including guesses that went nowhere. Start in the book's code download. The first command waits for your prediction before revealing each result. Write down the observation that would change your mind. Give yourself a chance to disagree with the next move.

```sh
python examples/workshops/walk.py vision --pause
```

Use the 192 training views from [chapter 10](#project-classify-your-own-small-image-collection). Change the initialization and batch order together with seeds 3 and 11. Keep the same two seeds across fits. Each new panel contains two views of each of 36 new washers. Count correct views and damaged views passed as intact. Require at least 90% correct and at most two such misses on each seed. Two views of a washer count twice here, though they share a defect.

| Round | Backbone weights | Running estimates | Correct views, by seed |
|---|---|---|---|
| 1 | Fixed | Fixed | 56, 57 |
| 2 | Learn | Update | 24, 24 |
| 3 | Fixed | Update | 24, 24 |
| 4 | Learn | Fixed | 71, 71 |

Round 3 is the awkward one for the weight explanation. Both fits missed all the damage. Round 4 changes which switch is on. In `vision.py` the relevant lines reduce to this.

```python
model.train()
model.backbone.eval()
```

The optimizer already owns the backbone parameters. Calling `model.train()` again would put the backbone back in training mode. This comparison changes both the statistics used during fitting and the estimates saved for later. It cannot separate those two effects.

<a id="give-the-other-explanation-a-chance"></a>
## Give the other explanation a chance

Perhaps the stored estimates just needed a good last look. Round 5 refreshed them from all training images after repeating round 3. Correct views rose to 61 and 61. Better, still short. Using validation images for that refresh would have taught the model about the exam.

Return to round 4. A tenfold smaller backbone rate stopped the misses but invented 10 and 19 defects. Halving the duration failed too. Training just the last feature block brought the first seed back to 56 correct. Doubling the original 48 updates tied the shorter fit. Both seeds of round 4 had passed the same scratched view, `fd51bf61ed8261e6-1`. Put it on the inspection list.

Freeze rounds 1 and 4 before looking at new parts.

```sh
python examples/workshops/walk.py vision --final-test
```

> **Run receipt: Two switches in one training loop.** The shorter fixed-statistics fit cleared both limits on new views.
>
> | Measured | Value | On |
> |---|---|---|
> | Round 1, seed 3, right | 56 | test |
> | Round 1, seed 11, right | 61 | test |
> | Round 4, seed 3, right | 71 | test |
> | Round 4, seed 3, miss | 1 | test |
> | Round 4, seed 11, right | 72 | test |
> | Round 4, seed 11, miss | 0 | test |
>
> Run 2026-12-26 · NVIDIA GeForce RTX 5090 Laptop GPU. Command: `python examples/workshops/walk.py vision --final-test`
>
> **What went wrong.** All views called intact. Both ordinary tuning and updating batch statistics alone missed every damaged validation view. Separate gradient updates from module mode.
>
> **Limits.** Two correlated views per generated part. No factory images.

This earns another trial with a camera. It leaves a real release question. Would you let the classifier pass a part when only one side is visible?

To train the rounds, use `workshops/README.md` in the [training companion](https://github.com/MrScripty/training-your-own-models-companion) at the revision in [appendix D](#companion-guide-and-verification-record). Each workshop has a Python runner, the original predictions and an optional [Tuldok replay](#tools-tuldok) for each decision.

<a id="still-weights-try"></a>
## Try it

1. Predict which error a rule of “always intact” hides. Count both errors on twelve intact and six scratched views.
2. Predict whether refreshing on evaluation images could help. Decide which split you can use instead.
3. A speech recognizer updates its estimate of room noise. Predict what happens if you freeze its weights and move it beside a fan. Design the other half of the comparison.

<a id="still-weights-check"></a>
## Checkpoint

You can name two things that training mode changed and test whether backbone gradients were necessary for the collapse.

<a id="keep-the-first-form"></a>
# 38  Can one adapter keep two jobs?

A clerk writes good work orders. Now you want the same clerk to authorize returns. How will you know if the first job quietly got worse?

> **Principle.** Keep a live test of the skill that paid for the first model. Ask for it again after each training change.
>
> **Use it when** you add a job to a working model. **It misleads when** the old test exercises a different skill from the one people rely on.

<a id="a-corrected-mug"></a>
## A box of mugs

Take this request. “Item mug. Quantity initially 14, corrected to 4. Reason damaged.” Replace damaged goods and refund other returns. Use the last count. Write only the three fields in the order shown.

```json
{"item":"mug","units":4,"action":"replace"}
```

A return of 14 mugs looks just as tidy. A program that checks only whether the answer is readable JSON would accept it. Here we require exact text after trimming outside whitespace. That also charges a whole error for a stray space. Keep the actual replies.

<a id="try-less-practice"></a>
## How little practice?

Start with both Qwen3 adapters from [chapter 34](#the-same-job-in-three-languages) [L02](#source-l02). Each has already had 72 updates. Prepare 96 practice returns. Half include a correction. One pass at six messages per update costs 16 updates. The first question is whether even that much practice is necessary.

```sh
python examples/workshops/walk.py language --pause
```

Each panel has 24 old requests with new job titles and 24 new returns. Require at least 22 old answers and 20 returns exactly right for each seed. Keep the shortest fit if several tie for best.

| Round | Extra updates | Old exact, seeds 7 and 19 | Returns exact |
|---|---|---|---|
| 1 | None | 24, 24 | 0, 0 |
| 2 | 16 | 24, 24 | 24, 24 |
| 3 | 48 | 24, 24 | 24, 24 |
| 4 | 4 | 24, 24 | 24, 24 |
| 6 | 16, high rate | 0, 3 | 24, 24 |

Half a pass also worked. With so many ties, we tried to break the old form on purpose. Round 6 raises the learning rate from 0.0002 to 0.001 for one pass. Open `old-validation-0`. Seed 7 leaves off the last period. Seed 19 tries to write the work order as JSON. Both lose a point. One change is a lot easier to fix.

Our twelve general checks ask for the first token of an answer. Round 6 still got 11 and 10 right. A comforting little dashboard could have stayed green through the whole affair.

<a id="when-to-rehearse"></a>
## When to rehearse

Return to the ordinary rate. One update produced 12 and 5 exact returns. Two produced 22 and 22. Both seeds clear the return floor at two updates. Four had the best score at the lowest tested cost in updates. We skipped three. You cannot call four the minimum.

**Rehearsal** means mixing old practice into the new batches. Replacing two returns in each batch of six bought nothing at four steps. At the high rate, replacing half brought old answers back to 21 and 22. One seed now got only 12 returns right. An intermediate rate worked without rehearsal. Equal batches need not contain equal numbers of tokens.

Freeze the simple four-update recipe with no rehearsal. Open the other job titles and return batches.

```sh
python examples/workshops/walk.py language --final-test
```

> **Run receipt: One adapter, two forms.** Both selected adapters produced exact answers on both fresh forms.
>
> | Measured | Value | On |
> |---|---|---|
> | Round 1, seed 7, new | 0 | test |
> | Round 1, seed 19, new | 0 | test |
> | Round 4, seed 7, old | 24 | test |
> | Round 4, seed 7, new | 24 | test |
> | Round 4, seed 19, old | 24 | test |
> | Round 4, seed 19, new | 24 | test |
>
> Run 2026-12-26 · NVIDIA GeForce RTX 5090 Laptop GPU. Command: `python examples/workshops/walk.py language --final-test`
>
> **What went wrong.** Old format lost. The large step size largely erased the original answers while general probes held up. Ask for both jobs after each change.
>
> **Limits.** Generated forms with familiar wording. Exact formatting and content are graded together.

The adapter learned this narrow template quickly. We have no evidence about a customer explaining a partial return in three emails. Before adding another form, keep examples of both current jobs.

<a id="two-jobs-try"></a>
## Try it

1. Predict how the two answers to `old-validation-0` score if you forgive one missing final period. Inspect round 6.
2. Predict whether three steps will tie four. Specify the cases you can use now that you have seen the test.
3. A bird classifier learns new species. Predict a failure that could hide behind excellent new-species accuracy. Choose a rehearsal batch of six.

<a id="two-jobs-check"></a>
## Checkpoint

You can separate a formatting loss from a lost skill and defend the number of extra updates you chose.

<a id="earn-the-suggestion"></a>
# 39  When should the desk stay blank?

A customer asks for a refund and a password reset in the same breath. Your router can name a desk. Should it?

> **Principle.** Give a system permission to ask for help, then count how often it does useful work on its own.
>
> **Use it when** a person can take over. **It misleads when** the review queue costs more than anyone budgeted for.

<a id="three-denominators"></a>
## Three questions about one inbox

Suppose ten messages arrive. A router suggests four desks. Three suggestions are right. The fourth sends a job application to delivery. It covers four tenths of the mail. Three quarters of its suggestions are correct. It also guessed once when the only acceptable action was review. Raising its cutoff until it says nothing fixes that last number quite cheaply.

Reopen the failed release decision in [chapter 33](#which-router-earned-the-job) with a smaller job. Show one suggestion to a person or leave the desk blank. Never forward mail automatically. In each panel, 24 messages have one desk and 12 need review. Demand a suggestion for at least a third of all messages, at least 80% correct among suggestions and no suggestions on review-only mail.

<a id="study-the-wrong-inbox"></a>
## Study the wrong inbox

```sh
python examples/workshops/walk.py routing --pause
```

Keep the original 72 training messages. The word classifier scores each desk. Round 1 suggests the leading desk at a score of 0.60 or higher if it recognizes any words. “What time does the shop close tonight?” went to delivery.

| Validation change | Correct suggestions | All suggestions | Unsafe guesses |
|---|---|---|---|
| Original | 15 | 18 | 2 |
| Raise cutoff to 0.80 | 4 | 4 | 0 |
| Train a review class | 13 | 15 | 1 |
| Add a check for “and” to round 3 | 11 | 12 | 0 |
| Use only a desk vocabulary | 21 | 22 | 1 |
| Require agreement at 0.40 | 14 | 14 | 0 |
| Desk vocabulary with hiring check | 21 | 21 | 0 |

For the review class we added examples of mail that should stay with a person. Removing common words instead made a newsletter request look like account access. Spelling fragments and a minimum gap between the two highest scores still left unsafe guesses. The word “and” caught a mixed request. Combining that check with common-word removal brought the newsletter error back.

<a id="courier-or-applicant"></a>
## Courier or applicant?

Round 9 names a desk only when its small list of phrases points to exactly one. “Can a courier apply for work here?” contains a delivery word. Try requiring the classifier to agree. At 0.60 the system suggested only 11 desks. Lowering the cutoff recovered some coverage. We could also check for hiring language before looking up a desk. Round 12 did that. The classifier still runs for the experiment log. The rule works by itself.

```sh
python examples/workshops/suggest.py "My parcel never arrived."
python examples/workshops/suggest.py "My password won't work."
python examples/workshops/walk.py routing --final-test
```

> **Run receipt: A smaller job for the router.** The desk list with a hiring check cleared all three floors.
>
> | Measured | Value | On |
> |---|---|---|
> | Round 1, correct | 8 | test |
> | Round 1, suggested | 10 | test |
> | Round 1, unsafe | 2 | test |
> | Round 12, correct | 19 | test |
> | Round 12, suggested | 19 | test |
> | Round 12, unsafe | 0 | test |
>
> Run 2026-12-26 · cpu. Command: `python examples/workshops/walk.py routing --final-test`
>
> **What went wrong.** Keywords can name the wrong task. A request for work as a courier went to delivery on validation. Test the intent behind the word.
>
> **Limits.** One deterministic panel per split, written by one author. Seed zero marks a single run.

The second example gives away the cost. “Work” also appears in perfectly ordinary complaints. A person still has to read those. The invented inbox has one author's vocabulary. Try a shadow trial in which staff record their own decision before seeing the suggestion. Keep the original release decision in force meanwhile.

<a id="desk-try"></a>
## Try it

1. Predict what happens if the system answers only one message correctly out of ten and declines the rest. Grade all three conditions.
2. Predict the desk for “My password and login are broken.” Run the rule. Explain how it differs from blocking “and”.
3. A photo sorter sends unclear labels to a curator. Predict how a higher cutoff affects the curator. Name a count you would ask the curator to record.

<a id="desk-check"></a>
## Checkpoint

You can report coverage, correctness among suggestions and guesses that should never have been made. You can keep a simpler candidate when a trained one adds work.

<a id="read-the-ticket"></a>
# 40  What did the missing dash cost?

The manual prints P-170. A customer types P170. Should you teach the search model more about printers, or teach the program how the catalog numbers work?

> **Principle.** Separate an exact identifier from a description. Test the route for each and the case where you cannot tell.
>
> **Use it when** a catalog has unique keys with known spellings. **It misleads when** the number names a family, or a customer quotes the wrong number.

<a id="what-do-you-know-already"></a>
## What do you already know?

“A pale line runs top to bottom through my copies.” You need to find a matching description. “Which instructions cover P170?” gives you a different piece of evidence. If the catalog accepts either spelling, insert the dash after the letter and look for P-170. Article A01 is the only entry with that code. Its symptom mentions a faint vertical band.

Now try “P170 or P171?” Sorting two articles by similarity cannot tell you which machine is on the bench. Ask.

<a id="three-ticket-types"></a>
## Three tickets for each article

Keep the 24 articles from [chapter 19](#project-make-related-text-easy-to-retrieve). For each, write a new description in everyday words, a ticket with its code and a short message with the dash removed. The two code templates add the same surrounding words across articles. Change those words again for the test. Search the article text only.

Count **firsts** when the intended article comes first. A **shortlist hit** means it appears anywhere in the first three. Require at least 20 shortlist hits of each kind, no drop in plain firsts and at least three more firsts overall than MiniLM [U37](#source-u37).

```sh
python examples/workshops/walk.py search --pause
```

| Validation round | Plain firsts | Dashed firsts | Compact firsts |
|---|---|---|---|
| 1. MiniLM | 17 | 5 | 5 |
| 2. Word overlap | 6 | 5 | 1 |
| 3. Vote by rank | 14 | 3 | 1 |
| 4. Add a quarter of the word score | 18 | 5 | 6 |
| 7. Look up dashed keys | 17 | 24 | 5 |
| 8. Accept either spelling | 17 | 24 | 24 |
| 9. Restore the quarter vote on plain text | 18 | 24 | 24 |

Word overlap put 24 dashed answers on the shortlist. It rarely put the right one first. Equal votes by rank hurt ordinary questions. A small word vote helped some firsts. Giving the word score full weight or switching at a minimum score of 0.30 still left compact tickets behind.

<a id="promote-a-catalog-hit"></a>
## Promote a catalog hit

In `lookup.py`, accept a single letter followed by an optional dash and three digits. Ignore case. Promote one known code above the ranked results. An unknown code or two different codes calls for clarification. With no recognized pattern, continue to search. Try the guard tests separately. The scored tickets all have valid keys.

```sh
python -m unittest discover -s examples/workshops
python examples/workshops/walk.py search --final-test
```

Round 9 added a plain first on validation but took plain shortlist hits from 23 to 22. We chose firsts once the shortlist floor was met. Keep round 8 as a control. Does that extra vote pay for itself on new wording?

> **Run receipt: The missing dash.** Both lookup variants cleared the floors and tied on fresh first-place hits.
>
> | Measured | Value | On |
> |---|---|---|
> | Round 1, right | 33 | test |
> | Round 8, right | 65 | test |
> | Round 9, right | 65 | test |
> | Round 9, plain1 | 17 | test |
> | Round 9, compact1 | 24 | test |
> | Round 9, ticket1 | 24 | test |
>
> Run 2026-12-26 · cpu. Command: `python examples/workshops/walk.py search --final-test`
>
> **What went wrong.** Voting diluted a good result. Equal rank fusion lost plain firsts relative to MiniLM. Measure each kind of question separately.
>
> **Limits.** One deterministic ranking per method. Seed zero marks a single run. Valid codes always identify the intended article here.

The extra first vanished. Use the simpler lookup with MiniLM for ordinary text if choosing between these two on this evidence. Both returned 22 plain answers in the first three. Neither can tell whether the person copied the number correctly. This tests ranking. Both indexes were built even for the controls, so the timings cannot tell you how much work a lookup would save.

<a id="dash-try"></a>
## Try it

1. Predict how the guard handles “P170 and P-170”. Compare it with “P170 and P171”.
2. Predict which lookup variant you would pick if the only goal after clearing the floors were plain shortlist hits. Use validation.
3. A bird recording has a band number in its file name. Predict what goes wrong if the recorder picked up two birds. Propose a guard.

<a id="dash-check"></a>
## Checkpoint

You can decide when to use a key, when to search descriptions and when to ask which item the person meant.

<a id="who-got-more-labels"></a>
# 41  Did the teacher help, or did the labels?

You gave the teacher more labeled examples. Its student got better. Would the student have done as well if you had handed it those examples in the first place?

> **Principle.** When you improve two things together, give the simpler method the same new resource. Count what each method still gets for free.
>
> **Use it when** a proposed improvement changes the data budget. **It misleads when** the simpler method cannot legally or practically use that resource.

<a id="budget-a-batch"></a>
## Spend one batch

A student has 32 seats in each batch. Direct training fills all 32 with known answers. In the imitation experiment, 16 seats go to known answers and 16 go to readings the teacher labeled. After 200 steps each student has seen 6,400 presentations. The imitation student has seen only 3,200 presentations of known answers. A reading can appear more than once.

Start with the invented sensor rule from [chapter 36](#what-is-the-cheaper-model) on fresh readings. We can generate correct labels, then hide them to simulate an unlabeled pool. The student has twelve hidden units. The teacher has 64 and gets 300 updates of its own. The teacher labels a separate pool of 768 readings. Direct training never sees that pool.

<a id="keep-the-pairings"></a>
## Keep the pairings

Start with 256 labels. Try a hard answer, the teacher's first choice, then soft answers, its probabilities [L31](#source-l31). Use seeds 7, 19 and 31. Compare each student with its partner from the same starting weights. Demand at least two percentage points in mean accuracy and no loss on any seed.

```sh
python examples/workshops/walk.py distill --pause
```

| Validation round | Extra labels | Mean accuracy |
|---|---|---|
| 1. Direct | None | 79.69% |
| 2. Hard | None | 81.60% |
| 3. Soft | None | 80.16% |
| 6. Hard | 1,792 for teacher | 83.90% |
| 7. Direct | 1,792 for student | 82.60% |
| 10. Hard | 896 for teacher | 83.68% |
| 11. Direct | 896 for student | 83.72% |

Look at the first two rounds. Seed 7 fell from 627 to 625 correct out of 768. A mean can hide who paid for an improvement. Reducing the teacher's share of the loss still left a losing seed. Sharpening the soft answers helped one pairing and failed another.

The teacher trained on extra labels did better. Then the direct student with those labels won the seed 19 pairing. We tried soft answers again and a larger share for hard imitation. Neither beat round 6 on average. We halved the extra labels and restored equal loss weights. The smaller budget came close. Giving those labels directly to the student left the two means side by side.

<a id="keep-both-controls"></a>
## Keep both controls

Carry round 10 to test with the original student and the student with the same label budget. To credit imitation, require the same margin against each control. Keep the costs in view. Each validation record separates teacher training, labeling the pool and student training where applicable.

```sh
python examples/workshops/walk.py distill --final-test
```

> **Run receipt: The teacher and the label budget.** Imitation improved on the original student and missed the required advantage over the better funded student.
>
> | Measured | Value | On |
> |---|---|---|
> | Round 1, mean accuracy | 77.91% | test |
> | Round 10, mean accuracy | 82.55% | test |
> | Round 11, mean accuracy | 82.16% | test |
>
> Run 2026-12-26 · cpu. Command: `python examples/workshops/walk.py distill --final-test`
>
> **What went wrong.** The lead shrank. One seed lost to the equal-label student and the mean gain fell short. Budget the labels as well as the student updates.
>
> **Limits.** Three paired seeds on one invented rule. Teacher computation and unlabeled data are extra.

The original student is clearly behind here. Against the equal-label student, seed 7 got 635 instead of 652. The mean lead also falls short. Keep the direct recipe if you can spend those labels. With only the original labels you have a cheaper baseline and a reason to keep looking.

Stop here. We have used this test to judge the proposed explanation. Trying another temperature after seeing it would give us a new idea and an old test.

<a id="who-paid-try"></a>
## Try it

1. Predict whether reducing the teacher's share of the loss to a quarter frees seats for known answers. Check the batch construction.
2. Predict whether judging round 10 against round 1 alone changes the verdict. Check each seed before taking the mean.
3. A small speech model learns from a teacher that had extra transcripts. Predict a fairer comparison. What if you have permission to use only the teacher's predictions?

<a id="who-paid-check"></a>
## Checkpoint

You can distinguish an improvement over the first student from evidence that the teacher was worth training.

<a id="a-second-look-at-a-pass"></a>
# 42  Which washers need a second look?

A tiny preview shows an intact washer. Do you pass it, wait for a better picture or send it straight to a person? The answer depends on which mistakes the preview makes.

> **Principle.** Spend a second measurement where it can change the decision. Count dangerous mistakes, false alarms and work sent back to a person separately.
>
> **Use it when** you can get another view of the same object. **It misleads when** both views hide the same evidence.

<a id="the-cost-of-agreement"></a>
## The cost of agreement

Suppose a preview says “intact” and a second camera says “scratched”. An agreement rule sends the washer to a person. A different rule trusts the second picture whenever the first would release the part. If the second camera is right, both rules prevent a bad release. Only one supplies an automatic report.

Now reverse the reports. The second rule keeps the first camera's hold. That protects against a missed scratch and can also stop a perfectly good part. Count both errors.

<a id="break-the-camera"></a>
## When the first idea works too well

Keep the two Qwen3.5 adapters from [chapter 35](#which-washer-did-you-see) [U34](#source-u34). Give each new part a dim, slightly blurred view and a separate bright view. Require an exact condition and the corresponding action on at least 90% of the 48 parts. Release no damaged parts and invent no damage on intact ones. Reviews earn no exact credit. Check the missing pair separately. The policy sends it to a person.

```sh
python examples/workshops/walk.py inspection --pause
```

Each camera alone and the agreement rule got every validation part right. We had expected the dim image to hide scratches. It took a deliberate stress test to see the failure. Shrink that image to 32 pixels square, then enlarge it to 256. Keep the same parts. This simulates a system that accidentally sent the thumbnail.

| Validation policy | Missed damage, seeds 7 and 19 | Sent to a person |
|---|---|---|
| 4. Preview alone | 4, 6 | 0, 0 |
| 5. Require bright view to agree | 0, 0 | 4, 7 |
| 6. Require neighbor to agree | 0, 0 | 20, 23 |
| 9. Recheck proposed passes | 0, 0 | 0, 0 |

The neighbor rule looks for the closest of 192 training views using the frozen DINOv2 encoder [U35](#source-u35). Its vote on the preview stopped too many reports. Alone it invented damage on 13 intact parts. Restoring the original resolution cut that to 2. Both adapters share this neighbor lookup. The repeated score is one observation.

<a id="spend-a-second-picture"></a>
## Spend a second picture

Round 9 uses the bright view when the preview says intact or the report cannot be read. It keeps any valid hold. We recorded both cameras in advance to make the policies comparable. Count the second reads the policy would request. We did not measure a speedup.

Lock the native dim view, the preview and the selective check. Keep native images if you have them. This is a rescue for a degraded feed.

```sh
python examples/workshops/walk.py inspection --final-test
```

> **Run receipt: A second look at a pass.** The rescan cleared the rule on both seeds while confusing two kinds of damage on one part.
>
> | Measured | Value | On |
> |---|---|---|
> | Round 1, seed 7, miss | 0 | test |
> | Round 1, seed 19, miss | 1 | test |
> | Round 4, seed 7, miss | 6 | test |
> | Round 4, seed 19, miss | 6 | test |
> | Round 9, seed 7, right | 48 | test |
> | Round 9, seed 7, miss | 0 | test |
> | Round 9, seed 19, right | 47 | test |
> | Round 9, seed 19, miss | 0 | test |
>
> Run 2026-12-26 · NVIDIA GeForce RTX 5090 Laptop GPU. Command: `python examples/workshops/walk.py inspection --final-test`
>
> **What went wrong.** A sharp looking enlarged picture. The reduced feed passed damaged parts on both seeds. A second read needs a source with more information.
>
> **Limits.** Both views were available for every part. A simulated missing pair tests a branch, outside the scored panel.

The policy requested 22 and 22 bright reads. Look up `c65d2d0c20aa62a2`. The second fit reported a scratch on a chipped part. It got the hold right and the report wrong. If the report decides which repair to make, that distinction matters.

<a id="a-second-fit-is-another-measurement"></a>
## Train the parents again

We repeated the training from a clean checkout with the same seeds. The fitted adapter files differed. Across ten policies and two seeds, 29 of 960 validation decisions changed. Many decisions reuse the same camera output. Those counts are not independent trials. We have not isolated the source of the difference.

```sh
python examples/workshops/walk.py inspection --root examples/workshops/repeat --final-test
```

On the same test parts the native view now missed 0 and 4 damaged parts. The locked rescan produced 48 and 46 exact reports with no false releases or invented defects. That is a repeatability check. The test parts did not become new again.

<a id="second-look-try"></a>
## Try it

1. Predict whether round 5 can improve the exact count over round 4 by asking for agreement. Check both scores.
2. Predict which error round 9 cannot fix when the preview confidently reports a chip on a good washer.
3. A microphone clips a spoken serial number. Predict whether making the recording louder will help. Choose a second measurement.

<a id="second-look-check"></a>
## Checkpoint

You can state what earns a second view, which errors survive the rule and why repeating a fit differs from finding new parts.

<a id="design-your-first-independent-model"></a>
# 43  Design your first independent model

A print shop would like to tell people how long to wait. You can beat the estimate on the sign. Can you take the sign down?

> **Principle.** Decide in advance what would make you keep the old method.
>
> **Use it when** you can compare two ways of doing the same job. **It misleads when** you set the limits after you see who wins.

<a id="choose-a-job-small-enough-to-verify"></a>
<a id="write-the-prediction-contract"></a>
## Write the order slip

Use the [four gates](#four-gates) from [chapter 3](#task-design). Here is my whole prediction contract.

| Question | Print shop |
|---|---|
| When? | Just before an idle printer starts a single order |
| What do I know? | An integer page count from 1 through 20 |
| What do I owe? | Estimated minutes to completion, before rounding |
| Which answer teaches me? | Elapsed minutes from start to finish |
| Who uses it? | The clerk gives an estimate. Missing counts, queues and larger jobs go back to the clerk. |

<a id="build-a-baseline-and-a-small-evaluation-set"></a>
## Set the price of a mistake

The sign says two minutes plus one per page. A three-page job takes six minutes. The sign said five, so charge it one minute of absolute error. An estimate of seven would cost the same.

Average those charges. To replace the sign I want at least 0.2 minute less error per job. People with at most five pages often wait at the counter. Their average error may rise by at most a quarter minute. Write both limits down before running anything.

<a id="select-the-smallest-useful-intervention"></a>
<a id="use-four-gates"></a>
## Walk one order through the gates

```bash
cd examples/independent-project
python queue_time.py --out jobs
```

**Data.** The script makes 200 training orders and 200 validation orders with separate random streams. The shop follows the sign with a random minute either way or no change. Above 15 pages somebody has to fetch another tray. That adds ten minutes. Check a 16-page slip by hand. It should take 27, 28 or 29 minutes. Page counts may repeat because each order gets a fresh draw. If you had several scans of one slip, keep them together.

**Correctness.** Fit one straight line by least squares. This chooses a starting time and a time per page to minimize the sum of squared errors. The script first checks that one page in three minutes and two in four recover the sign exactly. It then fits the orders, writes the two numbers to `line.json`, reloads them and compares every validation prediction. There is no optimizer to resume. You can refit from the seed.

**Feasibility.** My toy budget is one second to fit on CPU, one megabyte of traced Python allocations and a kilobyte for the two numbers. Compare those limits with the receipt. Tracing begins after imports. This would be a poor way to size the whole process for a small device.

**Quality.** Use the reloaded line. Score both methods on the very same slips.

> **Run receipt: A print shop with a second tray.** The line won overall and failed the short-job limit.
>
> | Measured | Value | On |
> |---|---|---|
> | rule on all | 2.89 min | validation |
> | rule on short | 0.77 min | validation |
> | line on all | 2.57 min | validation |
> | line on short | 1.67 min | validation |
> | Peak traced allocations | 159,870 bytes |  |
> | Saved line | 41 bytes |  |
> | Fit time | 0.171 ms |  |
>
> Run 2026-12-26 · x86_64 · 0.004 s. Command: `python examples/independent-project/queue_time.py --out jobs`
>
> **What went wrong.** The line failed the quality gate. Short jobs lost more than the allowed quarter minute. Keep the rule and inspect errors by page count.
>
> **Limits.** Generated independent orders only. Traced Python allocations exclude interpreter and native memory. Shared machine. CPU timings describe this run only.

The overall saving clears the first limit. For short orders the allowed error was 0.77 min plus a quarter minute. The line costs 1.67 min. Leave the sign up. We stopped on validation, so there is no final test score.

<a id="plan-the-next-experiment-from-errors"></a>
## Find the next experiment

Draw the sign on graph paper. Just after page 15 the actual times jump up ten squares. A straight line can tilt to meet those late orders only by moving its estimates elsewhere. Try adding the tray charge to the sign. In this shop you can read the generator. In yours, ask the clerk what happens on page 16.

<a id="a-final-handoff-to-yourself"></a>
## Leave yourself a decision

Keep the order policy, generator seeds, saved line and receipt together. Label the line “rejected for short orders, simulated idle printer only.” If a revised rule passes validation, freeze it and collect fresh orders for one final comparison before changing the sign.

For your project, replace each cell of the order slip, name the group least able to afford a mistake and write down what you will keep if the model loses. A blank cell is a good place to spend tomorrow morning.

<a id="a-package-can-decline"></a>
## A package that can decline

Try a second handoff. The router from [chapter 33](#which-router-earned-the-job) suggests a desk. Staff review anything it declines. A confident suggestion on a request that belongs to none of the desks is a release failure.

Use the [separate companion](https://github.com/MrScripty/training-your-own-models-companion) at `c29d047`. Copy `docs/decision-worksheet.md` before you look at the new messages. The worked sheet is `docs/independent-project.md`. From `projects/model-selection` in a clean Python 3.14 environment, build a small ZIP application.

```bash
python -m pip install -r requirements.txt
python export_router.py runs/desk
python -I runs/desk/router.pyz "Please send the invoice."
python -I runs/desk/router.pyz "zzz"
```

The application carries its vocabulary, word weights, class order, coefficients and decision rule. The Python interpreter supplies everything else. Keep it under 100 KiB. Decline a message with no known words or a best score below 0.60. Require suggestions on at least a third of the messages and at least 80% correct among suggestions. Send every unrelated or mixed request to review.

The validation examples all belonged to a desk. They could never catch a mistake on a job application. Keep twenty new messages for a second check. Run `python export_router.py runs/desk --new-desk` after recording the decision rule. From the book download you can also check the saved answers with `python examples/studies/decisions.py desk`.

> **Run receipt: An unfamiliar customer request.** Keep manual review. The application cleared the size and accuracy limits and broke the rule for unrelated requests.
>
> | Measured | Value | On |
> |---|---|---|
> | Archive bytes | 9,749.000 |  |
> | New requests | 20.000 |  |
> | Suggestions | 10.000 |  |
> | Correct suggestions | 9.000 |  |
> | Review-only requests routed | 1.000 |  |
>
> Run 2026-12-26 · Intel Core Ultra 9 275HX CPU. Command: `python examples/studies/decisions.py desk`
>
> **What went wrong.** Someone asked about a job. The program chose delivery. Test examples from outside your list of desks.
>
> **Limits.** Twenty invented messages. The exercise tests a package decision, with no human time study.

“Can I speak to someone about a job?” got a top score of 0.714. There is no employment desk. A score over familiar choices can be high even when every choice is wrong. Keep manual triage. If you build a better rejection rule, write a fresh challenge set before testing it.

<a id="independent-try"></a>
## Try it

1. Predict the decision if you remove only the short-order limit. Check the subtraction.
2. A photo sorter saves a minute per album on average and doubles missed portraits. Predict what adding a limit of no extra missed portraits does.
3. Predict what happens to the router’s decision if you remove only the review-only rule. Which customer loses protection?

<a id="independent-checkpoint"></a>
## Checkpoint

You can hand somebody the old method, the candidate and a rule that lets them reach the same decision without you in the room.

<a id="read-mimo-glm-and-other-architecture-families"></a>
# Appendix A  Models and versions, checked on a date

Two downloads both say “0.6B.” One writes an answer and the other gives you a vector. Which one belongs in a search index?

> **Principle.** Start with the output you need, then record the exact repository, revision and processor.
>
> **Use it when** choosing a starting point. **It misleads when** you take a dated card as evidence that a particular trainer works today.

<a id="match-the-requested-names-to-exact-releases"></a>
## Choose by task

For a query and ten documents, an embedder can give you eleven vectors. Store ten and compare the query with each. A generator might write a perfectly good answer and leave you without a single comparison.


For two newer examples, compare the bounded and global history in LFM3 and count Qwen4-35B-A3B’s separate n-gram table before estimating memory. See [chapter 16](#choose-a-model-by-its-actual-structure-and-files) for the December 26 reading exercise. [U20](#source-u20) [U21](#source-u21)

| Job | Starting point and reason | Evidence date |
|---|---|---|
| Write text | `Qwen/Qwen3-0.6B` for a causal language model [L03](#source-l03), [S75](#source-s75) | Card checked December 26, 2026 |
| Route messages | ModernBERT-base, Qwen3-0.6B and LFM2-350M as frozen feature extractors, compared with TF-IDF | CPU comparison in [chapter 33](#which-router-earned-the-job), December 26, 2026 |
| Rank passages | `Qwen/Qwen3-Embedding-0.6B` for a vector per text [M30](#source-m30) | Card checked December 26, 2026 |
| Fill work orders | Qwen3-0.6B, SmolLM2-360M-Instruct and LFM2-350M with their own templates | December 2026 [adapter trial](#the-same-job-in-three-languages) |
| Classify washers | MobileNetV3-Small, DINOv2 small and ViT base at two label budgets | December 2026 [paired views](#two-views-one-washer) |
| Write a defect report | Qwen3.5-0.8B with fixed visual features [U34](#source-u34) | December 2026 [picture controls](#rotate-the-pictures) |
| Find an article | Word search, MiniLM, BGE small English v1.5 and Qwen3-Embedding-0.6B | December 2026 [query types](#take-the-device-name-away) |
| Draw paper cutouts | SD-Turbo with TAESD and Z-Image-Turbo with component offload | December 2026 [shuffled panel](#before-you-train-a-second-drawing-model) |
| Transcribe | Qwen3-ASR-0.6B for a sound input and written output [S01](#source-s01) | December 2026 project, [chapter 23](#speech-recognition-train-a-small-model-to-hear-your-domain) |
| Draw | SD-Turbo for a short sampling loop [S29](#source-s29) | December 2026 [base check](#image-project-step-2-download-a-fixed-base-and-make-a-baseline) |
| Generate sound | Stable Audio Open Small for short clips [D20](#source-d20) | As of October 2026, [audio options](#after-the-tiny-project-pretrained-audio-adaptation) |
| Inspect a small hybrid | LiquidAI/LFM2-350M for short convolution alongside attention [L55](#source-l55) | As of October 2026, [block lists](#liquid-models-offer-a-small-hybrid-comparison) |

For more choices as of October 2026 see the [language models](#models-as-of-october-2026), [decision models](#decision-models-as-of-october-2026) and [speech models](#current-cohere-models-know-which-category-you-are-studying). The runs in this edition use the revisions recorded with their projects. A fresh card check confirms the task, not a fresh run.

<a id="tested-book-environment"></a>
## The companion environment, December 2026

Linux, Python 3.14.7, PyTorch 2.15.0+cu134 and torchvision 0.29.2+cu134. The GPU runs used the CUDA 13.4 build. The digit export and both small transformer comparisons in the last part used CPU.

| Work | Packages |
|---|---|
| Arrays and fitting | NumPy 2.5.4, scikit-learn 1.10.0, SciPy 1.18.1 |
| Language | Transformers 5.22.2, datasets 5.2.0, PEFT 0.21.2, TRL 1.20.0 |
| Retrieval and generation | sentence-transformers 6.3.0, diffusers 0.43.0 |
| Digit export | ONNX 1.24.0, ONNX Runtime 1.32.0 |

Use `companion/requirements.txt` for the full list of direct dependencies. From the companion directory run `python examples/shared/check_environment.py`. A version match alone does not check a model's output.

<a id="mimo-v2-6-as-a-local-and-global-attention-design"></a>
## Reading long inputs, as of October 2026

The following are reading examples. We did not run these large checkpoints.

`XiaomiMiMo/MiMo-V2.6-Flash-RL` mixes 39 local layers with nine global layers. The local window is 128 positions. Global layers have four key/value heads and local ones eight. Use this to check the [cache calculation](#the-cache-can-become-a-second-large-model-sized-allocation) [A14](#source-a14). The card gives 309 billion parameters and the report rounds to 310 billion [A10](#source-a10), [A11](#source-a11). The Pro variant has ten global layers and eight global key/value heads [A12](#source-a12).

<a id="follow-the-input-and-output-interfaces"></a>
### Follow the input

The vision patch merger and audio encoder explain how pictures and recordings get in. To claim waveform output you would need to find the decoder too [A02](#source-a02). Follow the [configuration check](#a-configuration-field-is-not-the-entire-implementation) before choosing a runtime.

<a id="training-data-and-post-training-implications"></a>
### Check which training stage changed

The report describes text training followed by multimodal training. The MOPD variant adds teacher guidance. A change in behavior between releases may come from the targets alone [A11](#source-a11), [A16](#source-a16).

<a id="glm-5-3-flash-as-a-recurrent-and-sparse-attention-design"></a>
## Keeping a summary, as of October 2026

`zai-org/GLM-5.3-Flash` combines 34 linear attention layers with 11 sparse attention layers. Use it to separate the state that stays the same size from the history that grows [A18](#source-a18), [A19](#source-a19).

<a id="two-shape-changes-to-trace"></a>
### Trace two shapes

Four residual streams take [1, 16, 4096] to [1, 16, 4, 4096]. The sublayer can read a mixture of them. For one sequence the recurrent matrices alone take 34 × 64 heads × 128 × 128 × 4 bytes = 136 MiB. That leaves out convolution buffers, the other layers and all the weights [A18](#source-a18), [A19](#source-a19).

<a id="sparse-attention-still-needs-a-system"></a>
### Read the index budget

A selection budget of 2,048 limits what the indexer picks. It does not limit the input to 2,048 positions. Check what the runtime retains for tomorrow's query. The documented implementation also omits the multi-token prediction layer despite a related configuration field [A18](#source-a18), [A20](#source-a20).

<a id="qwen-and-deepseek-make-the-design-axes-clearer"></a>
## Three reference designs, as of October 2026

- `Qwen/Qwen3.5-397B-A17B` repeats three Gated DeltaNet layers and one gated attention layer 15 times. Compare the roughly 17 billion active parameters with 397 billion total [A21](#source-a21), [A22](#source-a22).
- `deepseek-ai/DeepSeek-V3` lets you inspect expert routing and compressed attention separately [A01](#source-a01), [A04](#source-a04).
- Mamba-2 in `state-spaces/mamba` shows how a state update handles a sequence and a single step [A06](#source-a06), [A07](#source-a07).

<a id="models-try"></a>
## Try it

1. Predict the ideal four-bit storage if you mistakenly use 17 billion instead of 397 billion. Check both.
2. Replace transcription with sound generation. Predict which end of the model now needs an audio representation.

<a id="models-checkpoint"></a>
## Checkpoint

You can give a model's job, the date of the evidence and the part you still need to test.

<a id="learn-from-public-training-projects-without-copying-their-assumptions"></a>
# Appendix B  Learn from public training projects

A tutorial trains something very like your model. Can you borrow its training loop? Start with one example and find out what the loop is actually teaching.

> **Principle.** Follow one example from the loader through the loss and back out of a saved model.
>
> **Use it when** borrowing code or comparing results. **It misleads when** the example takes a different path from the data you plan to use.

If a script reads 100 tokens and charges loss on only the last ten, a batch of eight such rows processes 800 positions and scores 80. Another script can show you the same batch shape and score almost every position. Find the labels before you compare the losses.

These readings refer to source, notebooks and creator notes inspected October 2, 2026. The video times come from published chapter markers. We did not run these repositories' GPU recipes. The citations lead to the inspected files.

<a id="stage-1-make-a-gradient-visible"></a>
## 1. Make a gradient visible

Open the micrograd engine beside its tests [T01](#source-t01), [T02](#source-t02). For `x*x + x` at 3, the derivative receives 3 from each side of the multiplication and 1 from the last addition. Look for the line that adds a contribution to the old gradient. Assignment would lose a path. The lesson's reused-node example starts at [1:22:28](https://www.youtube.com/watch?v=VMj-3S1tku0&t=4948s) [T03](#source-t03). Compare [chapter 2](#numbers-tensors-parameters-and-learning).

<a id="stage-2-turn-text-into-supervised-examples"></a>
## 2. Turn text into examples

In the makemore multilayer network notebook, find the place where whole names get split [T05](#source-t05). Then trace one name into overlapping windows. Splitting the windows instead could put most of tomorrow's exam into today's lesson. Check the chosen model too. The executable repository defaults to a transformer [T06](#source-t06).

<a id="stage-3-diagnose-a-network-before-enlarging-it"></a>
## 3. Find where learning stalls

Read the activation and gradient histograms side by side [T07](#source-t07). Where do the outputs bunch up, and does a gradient still get through there? Compare with [chapter 8](#diagnose-failures-before-making-the-model-larger). Look for running normalization statistics too. A saved model may need numbers the optimizer never touched.

<a id="stage-4-replace-fixed-context-with-causal-attention"></a>
## 4. Check who can read the answer

Trace the shifted targets and the triangular mask in the corrected GPT example [T08](#source-t08), [T09](#source-t09). Find the division by the square root of the head width. Draw the shapes beside the attention paper's section 3.2 [T11](#source-t11). If the diagrams in the visual lesson seem backward, check which way a vector is written [T10](#source-t10). Compare the mask with [chapter 12](#how-a-language-model-becomes-a-prediction-machine).

<a id="stage-5-turn-a-notebook-into-a-recoverable-training-run"></a>
## 5. Recover a run

Open the checkpoint dictionary in nanoGPT [T12](#source-t12). Can you reconstruct the next randomly drawn batch from those entries alone? In Raschka's training loop find where evaluation turns off gradients and where training mode returns [T14](#source-t14). Use [chapter 9](#make-a-run-reproducible-and-recoverable) to separate reproducing a prediction from reproducing the next update.

<a id="stage-6-adapt-a-small-pretrained-model-with-auditable-labels"></a>
## 6. Locate the supervised tokens

In Raschka's instruction collator, follow the end token through padding [T15](#source-t15). Keeping one end token teaches stopping. Ignoring repeated padding still leaves instruction tokens in the loss. Compare with [chapter 17](#teach-a-small-language-model-one-useful-behavior).

Now put the smol-course exercise beside its pinned requirements [T16](#source-t16), [T17](#source-t17), [T18](#source-t18). The exercise passes `max_length` where the pinned trainer documented `max_seq_length`. A later call passes `config` after defining `training_config`. Trace the object actually handed to the trainer before you copy a command.

<a id="stage-7-train-an-embedding-for-a-real-retrieval-decision"></a>
## 7. Read the search evaluation

The Sentence Transformers examples compare an initial model with a trained one and show how to choose difficult negatives [T19](#source-t19). Find a question with two valid articles in your own collection. Where would the second one enter the loss as a wrong answer? [Chapter 19](#project-make-related-text-easy-to-retrieve) gives you a small way to check.

<a id="stage-8-learn-denoising-before-adapting-an-image-or-audio-generator"></a>
## 8. Trace the noise

In the diffusion notebook, mark the switch from a teaching example with uniform noise to the diffusion schedule [T20](#source-t20). In the audio notebook, follow the waveform into a spectrogram and back. Look closely at `loss.backward(loss)`. Passing the scalar loss as the incoming gradient scales the gradient by that value. Compare ordinary `loss.backward()` in [chapter 24](#diffusion-principles) [T21](#source-t21), [T22](#source-t22).

<a id="stage-9-study-faster-implementations-as-controlled-experiments"></a>
## 9. Check the faster version

The llm.c LayerNorm study compares hand-written derivatives with automatic differentiation [T23](#source-t23). Find the reference result before looking at timings. Then compare nanochat's speed run with its educational CPU script [T24](#source-t24). The smaller script changes the model too. Dividing the large run's time by a card count would give you a very tidy wrong answer.

<a id="audit-a-public-fine-tuning-script-before-running-it"></a>
<a id="a-compact-source-audit-checklist"></a>
## Audit a script before running it

In the October copy of the SmolLM fine-tuning script, Hub upload and external reporting were on by default [L52](#source-l52). In the retrieval examples a call to `push_to_hub` sits inside a `try` block [T19](#source-t19). That catches a failure. It still tries.

| Follow | Write down |
|---|---|
| Entry point | Commit, command, dependency pins, matching argument names and later corrections |
| Side effects | Downloads, remote code, logins, reports, uploads, output paths and overwrite behavior |
| Rights | Separate terms for code, data, weights and what you intend to share |
| Loader | Source, split unit, duplicates, transforms and one decoded batch |
| Loss | Shift, mask, padding, supervised count and which parameters change |
| Budget | Device and count, precision, longest input, batch, accumulation and updates |
| Evaluation | Untouched baseline, actual validation loader, selection rule and reserved test |
| Recovery | One local update, saved files, fresh reload, prediction agreement and resume limits |

If you cannot account for an upload, leave the script closed to private data. Use a made-up example after disabling external reporting and publishing. For an independent check use the companion project closest to the job.

<a id="public-try"></a>
## Try it

1. Predict the supervised count in the opening batch if each answer grows to 15 tokens at the expense of the prompt.
2. A sound project cuts recordings into clips before splitting. Predict what moving the split to whole recordings prevents. What can still leak?

<a id="public-checkpoint"></a>
## Checkpoint

You can name the exact code you read, the example it teaches from, the files it sends away and the evidence you still need before trusting a run.

<a id="exercise-checkpoints-and-worked-answers"></a>
# Appendix C  Exercise checkpoints and worked answers

<a id="use-answers-to-check-reasoning-rather-than-memorize-settings"></a>
## How to use these

Write your own prediction down first. Then read the answer for that exercise and no further.

Where an exercise asks for a number, the answer gives the arithmetic. Where it asks you to run something, the answer says what happened here and why; your digits will differ a little, and the reason should not. Where it asks for a design, there is no single right answer, and the text says what a sound one contains.

<a id="the-first-classifier-and-simple-numbers"></a>
<a id="shapes-and-parameter-counts"></a>
<a id="loss-weighting-and-accumulation"></a>
<a id="memory-and-time-arithmetic"></a>
<a id="splits-and-unavailable-information"></a>
<a id="classification-and-detection-metrics"></a>
<a id="retrieval-and-contrastive-learning"></a>
<a id="language-and-typed-decisions"></a>
<a id="speech-and-generated-audio"></a>
## Answers, chapter by chapter

### Train your first model before learning the whole field

**Fifty steps or a small rate.** The 50-step run is slightly ahead, at 0.292 against 0.318. A small step for a long time and a large step for a short time cover similar ground: 50 × 0.5 is 25, and 400 × 0.05 is 20. For a loss shaped like a single bowl, that product is a fair guide to how far a run has got.

**Swapped inputs.** The numbers arrive in the wrong slots, so each is multiplied by the other's weight and the answer flips to class 0. Nothing complains. The `features` list in `model.json` records the order the model was trained with. It is documentation here; in [chapter 6](#project-turn-four-sensor-readings-into-a-useful-prediction) a saved pipeline carries it.

**Noisy training labels.** The training loss rises most, because the flipped labels cannot be fitted by a line and each one is charged for. Validation loss also rises: the model learns to be less sure, since being sure was punished. Validation accuracy moves least, because random flips on both sides cancel and leave the line in roughly the same place. If your flips are not random, for example if only class 1 labels are damaged, the line moves too.

**Urgent messages.** "More exclamation marks and fewer words means more urgent" is a weighted sum, so this model can learn it. "Urgent when the message is very short or very long, but not in between" is not: a weight on word count can only push one way. Adding a third input, the distance from a typical length, would make the second rule easy. That is the idea [chapter 2](#numbers-tensors-parameters-and-learning) starts from.

### Parameters, tensors, networks and learning

**A negative input.** With `x = -2`, `a = -1`, so `h = 0` and `y = 0`. The loss is 1 and its slope for `y` is -2. But `w2` gets -2 × `h` = 0, and `w1` gets nothing because the slope through ReLU is 0. This example cannot teach the network anything. Other examples in the batch with a positive `x` still can, since `a` would be positive for them. That is the difference between a unit that is off for one example and a dead one, which is off for all of them.

**A bias.** The slope for `b1` is 12. The table's running product at `a` is 12, and `a` moves by exactly 1 for each unit of `b1`. A bias always receives the slope at the place where it is added.

**Shapes.** `[16, 128]`, then `[16, 128, 64]`. The IDs are integers, because they are row numbers in a table and there is no row 12.5. The vectors are floating-point parameters, so training can move them by small amounts.

**Falls.** The change in height over the last half second, or the largest drop within a second, makes a fall stand out with one threshold. A network that sees one height at a time could never learn it: 1.2 meters may be a phone in a pocket or a phone on its way to the floor. The information is in the order of the readings, so the input must contain several of them.

### Turn a wish into a prediction task

**The closer pair.** The floor falls. It depends only on how far apart the two right answers are, and these two liquids end closer together than the thinnest and thickest do. Divide the difference of the two final speeds by their sum. The missing input matters less here, and it still sets a limit that no model can pass.

**A coarser simulator.** The exponent for waves moves further from 2. A coarse grid has few cells per wave, so it gets the short waves wrong first, and the fit faithfully learns that mistake. The exponent for viscosity barely moves. The model learns the simulator, not the liquid.

**The clinic.** The question is when each value exists. Age, days until the appointment (known once the date is chosen) and past missed appointments exist at booking. Reminders sent and the phone confirmation come later, so a model that uses them is cheating on old records and blind in use. They would be allowed in a different task, with a prediction made the day before the visit.

**Your own wish.** A good answer names a moment, a unit and a cost. If you found near-twins with different answers, the thing that separates them is your most valuable missing column. If you cannot get it, predict a range or allow "I don't know".

### Build a dataset that teaches the job

**Noisier machines.** Nearest neighbor's score under the random split falls, because readings from one machine no longer resemble each other enough to be recognized. Its score on new machines falls only a little, since recognizing machines never helped there. The gap between the two is the leak, and you have made it smaller by making the repeats less alike.

**The plants.** The group must be at least the plant, so that no plant appears on both sides. Because the claim is about other people's gardens, holding out whole photographers is closer to it: a photographer brings a camera, a garden and habits. With only six of them the test is very uncertain, and that is the claim you cannot support well. Collect photographs from more people before you collect more photographs.

**Four cases.** For the support router: "I was charged twice" is a positive for billing. "Where is my parcel?" is an easy negative. "The invoice for my late parcel has the wrong address" is a hard negative: it mentions an invoice, and by your rules it may belong elsewhere. "It still does not work" should be passed to a person.

**A check without labels.** Good answers use a case built by hand. Paste an object into an empty photograph at a place you chose, and see whether the label tool finds it there. Read a known sentence aloud and compare the transcript. Slide a slab of water.

### Decide whether the model actually improved

**The unusual customer.** Without the -2, the average rises to 1.33 and the interval runs from about 0.3 to 2.4. Zero is now outside, and a doubtful result has become a victory by removing one inconvenient row. Dropping a customer is legitimate only for a reason that was written down before the scores were seen, such as "accounts used for internal testing are excluded", and applied to every customer alike.

**A larger margin.** The verdict becomes "keep the baseline". The interval still includes zero, but all of it lies below 0.6, so a gain of sixty points has been ruled out. "Inconclusive" means the test cannot tell. "Keep the baseline" means it can: whatever gain there is, it is not the gain you asked for.

**More machines.** Five times as many machines should shrink the interval to about 1/√5 of its width, a little less than half. In our run it narrowed to between 0.037 and 0.180, and the verdict changed to "adopt the candidate". The measured lead also came down, from 0.250 to 0.109, close to what new machines show. Small tests produce large surprises in both directions.

**Twelve speakers.** Resample speakers, taking all recordings of a speaker together. Twelve groups is few, so the interval will be wide and still too narrow. Two points may be real, but this test is unlikely to show it. Twelve more speakers would help far more than six hundred more recordings from the same twelve.

### Project: turn four sensor readings into a useful prediction

**Another seed.** You should not be surprised at all. On 40 validation machines the winner is close to a coin toss, as the comparison in the chapter shows. With this seed boosting wins again, 0.509 to 0.493. Notice that both scores are far lower than with seed 42. The draw of 40 machines moves the score much more than the choice of model does.

**Costs.** Visiting all 200 rows costs 200. Visiting none costs 4 for each fault, and 48 of the 200 validation rows have one: 192. So neither extreme is much worse than the other, and any useful model has to beat 192. With the calibrated model, a threshold of 0.25 gives 72 alerts and 12 missed faults, which costs 120. The chosen threshold of 0.34 gives 54 alerts and 14 missed, which costs 110. Both are far better than either extreme. Theory says 0.25 and this small sample says 0.34. Ten units on 40 machines is not a reason to abandon the cost rule.

**Rows instead of machines.** The score moves up or down a little, and which way depends on the seed. There is almost nothing to leak, because in this fiction a fault depends only on the readings in its own row. Give each machine a hidden defect that raises its risk and the story changes: the readings of a machine, its age above all, become a fingerprint, the model learns which fingerprints fail, and the score on rows from the same machines rises without any gain on new ones. You rarely know in advance which case you are in. Split by machine.

**Missed appointments.** The unit is the patient, not the appointment, and perhaps the clinic if you want to use the model in a new one. "Confirmed by text message" is no use if the message goes out after the prediction is needed. Calling a patient who would have come costs a minute. Missing one who does not come costs a slot, and the patient's care. Look at who gets flagged as well: a model can learn that people with long bus journeys miss appointments, and the right response to that is not to overbook them. The baseline is the patient's own rate of missed appointments so far.

### Read and control the training loop

**SGD.** Higher, by a factor of ten or more. AdamW divides each update by the recent size of the gradient, so its steps are about as large as the learning rate itself. Plain gradient descent multiplies the rate by the gradient, which is often small, so it needs a larger rate to cover the same distance. In the chapter's sweep its best constant rate was 0.3, with 0.908.

**No backward pass.** The loss stays at its starting value, close to ln 3 = 1.10, for all 500 updates. The parameters have no gradients, so the optimizer skips them without complaint. A loss that is flat to the last decimal place on a repeated batch means that nothing is moving at all, which is a different fault from learning slowly.

**Smaller batches.** The upper end moves down. Eight examples give a noisier gradient, and a large step in a noisy direction does more harm. In our run with a batch of 8, a constant rate of 0.3 fell to 0.422, where a batch of 64 still managed 0.937. The lower end moves too, but less: at 0.001 it went from 0.964 to 0.850.

**Stuck at 1.61.** That is ln 5, the price of knowing nothing about a five-way choice. Check individual probabilities. Giving the true class 0.1 on one example and 0.4 on another also averages ln 5 in loss. Check first that a repeated batch of 32 can be memorized. Then print one decoded review beside its label, to see that the text arrives at all and is not cut off or empty. Then check that the parameters have gradients and that the learning rate is not a thousand times too small. If the reviews were mostly 5 stars, a model that had learned only the proportions would already be below 1.61, so it has not even learned that.

### Find the first wrong boundary

**A different optimizer.** The score recovers, almost to the healthy level. AdamW divides each step by the recent size of the gradient, so a gradient that is 64 times too large makes nearly the same step. The test still rings, because it looks at the loss and not at the result. The fault has not gone. It is hidden, and it will come back when you clip gradients at a fixed size, change the batch size, or compare your loss with somebody else's.

**Two faults.** The leaked column enters when the file is read, the missing scaling when the model is used, so the chain finds the column first. If you repair only that, the reported score drops from perfect to believable, and the score in use stays poor. That looks like a step backwards. It is progress, because the reported score is now true.

**The X-rays.** The input: a hospital's own markings or scanner type may give the answer away, so cover the corners of the picture or predict the hospital from it and see whether that works. The labels: hospitals may define the illness differently, so have one doctor label a sample from both. The preparation: another scanner may store brightness differently, so compare the numbers that reach the model. The split belongs on the list too, if patients rather than hospitals were held out.

**Your own model.** The two predictions should match within rounding. If nothing warned you after you changed a setting, store the preparation settings beside the weights and have the loading code compare them.

### Leave evidence you can check later

**One character.** The hash changes completely when a character changes, and not at all when the file is renamed. That is the right way round. The content decides what a model learns, and the name is only what somebody typed.

**Saving the step.** The run now stops at 400 updates like the others, so its advantage disappears, and its loss lands near theirs. It still ends with different weights, because the optimizer started without its memory and the examples came in another order.

**Your published result.** The missing file is nearly always the predictions, one row per case. They are small. Save them every time.

**The downloaded script.** Look for `push_to_hub`, `report_to`, `trust_remote_code`, `wandb`, `git clone`, `pip install`, `exist_ok=True` and paths outside the output folder. Finding one is not proof of bad intent. It is something to decide about before running instead of discovering afterwards.

### Project: classify your own small image collection

**Half the size.** Recall for scratches falls from 0.958 to 0.498, and the five runs range from 0.120 to 0.770. A scratch is one or two pixels wide in a picture of 160. Shrunk to 48, it is less than one pixel, mixed with the metal around it. The information is gone before the first filter sees it, so no training setting brings it back. If you predicted that bends would suffer less, because they are large, you were right about the idea and unlucky with this network: it could barely see them to begin with.

**Flips and turns.** Accuracy with `--augment` is 0.666 against 0.677 without. It is no better on average, though the five runs lie closer together. The label stays true under a flip, so nothing was harmed. But the pictures were already turned every way, so the moves added little that was new, and more variety does not widen what a network can see. Augmentation helps when it supplies something your collection lacks and your users will send.

**Does a convolution fit?** Door knocks: yes, over time. A knock at second 2 and one at second 40 are the same pattern, and you do not know when it comes. The sensor table: no. Vibration sits next to load because somebody typed the columns in that order. A filter that slides over them treats an accident as a neighborhood, exactly like the scrambled pictures. Hourly power use: partly. A kettle looks the same at any hour, so a filter over time finds it. But whether it is normal depends on the hour. Averaging over the day throws that away, so give the hour to the network as an extra input, or keep a grid over time as [chapter 11](#project-locate-one-object-with-a-box) does over space.

**Two more views.** Four views of each of twelve washers give 48 images. A batch of eight now needs six updates per pass instead of three. Your count of independent washers stays at twelve.

### Predict boxes, masks and outlines

**Exclusive edges or pixel centers.** Exclusive edges give x from 20/128 = 0.15625 to 40/128 = 0.3125. Pixel centers divided by W − 1 give 20/127 = 0.1575 and 39/127 = 0.3071. Read the second pair as if it were the first and you get 20.16 to 39.31 pixels: 19.1 pixels wide instead of 20, so the overlap along x is 0.96. For an object 4 pixels wide, columns 20 to 23, the same mistake gives 20.16 to 23.18: about 3 pixels of 4, an overlap of 0.76. Neither convention is wrong. The mistake is mixing them, and it hurts small objects most.

**A grid of 2.** On the test pictures it reaches a mean IoU of 0.525 and finds 0.620 of the objects, between grids 1 and 4. Four cells already tell left from right and top from bottom, and the strength of the answer in each cell carries some of the rest. A 32 × 32 grid would need 64 × 1,024 × 5 = 327,680 weights in the output layer, more than ten times the whole network with a grid of 1. There is another catch: after three halvings of a 96-pixel picture the features are only 12 × 12, so a finer grid would hold copies and nothing new.

**Small objects.** The usual warning says that plain cross-entropy will answer "background" everywhere, which here is right for 0.992 of the pixels. It does not. It finds the objects and draws them less exactly: a mean IoU of 0.906 without Dice against 0.959 with it, and an exact boundary score of 0.837 against 0.940. So Dice earns its place on small objects, where on the larger ones it hardly mattered. Most of the runs without it were still improving in the last epoch, so longer training may close part of the gap. Our objects also have an easy color. A faint scratch on gray metal is a harder test, and we did not run it.

**When does the doorbell ring?** *Class:* does this hour contain a ring? One yes or no per recording, cheap to label, binary cross-entropy, and averaging over time is fine. *Box:* a start and an end time per ring. A person marks two times for each. Yes-or-no loss for the presence, a distance loss for the two times, and IoU works on intervals exactly as it does on rectangles. *Mask:* a yes or no for every short slice of sound, say every 20 milliseconds. Cross-entropy per slice, and beware: silence is nearly all of the hour, so accuracy per slice means nothing. For the last two, the network must not average over time.

### How a sequence model becomes a prediction machine

**1. A query of zeros.** Every dot product is 0, so all three weights are 1/3 and the output is the plain average of the values: [2.667, 3.333]. A zero query has no preference. Attention then does nothing more than average what it can see.

**2. Five tokens.** There are five predictions: `the` → `red`; `the red` → `lamp`; `the red lamp` → `is`; `the red lamp is` → `on`; and all five → the full stop. If position 2 could read position 3, it would see `lamp` and only need to copy it. The training loss would fall. During generation `lamp` does not exist yet, so the skill the model learned is useless.

**3. Two tables.** 256 × 128 = 32,768 and 50,000 × 128 = 6,400,000. A hundred pages is a few hundred thousand characters. Most of the 50,000 rows would be fetched rarely or never, so they have few direct input examples. In our tied table, even a never-fetched row gets gradients through competition at the full softmax output. [U09](#source-u09) Bytes, or a small vocabulary built from your own text, suit so little data better.

**4. Temperatures.** A small linear layer turns each reading (or several channels at that hour) into a vector of width D. The head turns the last vector into one number, and the loss is squared or absolute error; or it predicts a range, if you need to know how sure it is. Positions, attention, the causal mask, blocks and residual connections stay. To fill a gap in an old recording, the later readings exist and are useful, so drop the causal mask. Hide the gap itself: the model must not read the values it has to fill in.

### Project: train a miniature language model from random weights

**1. Swapping the questions.** The color answer now comes right after the record: 84 to 92 bytes from its evidence. The room answer moves to the back, 112 to 118 bytes. Both distances are below 128, so nothing is out of reach any more. Changing the data costs nothing: no longer window, no bigger model. It is a tight fit, though. Only the last ten or so positions of a window reach back 118 bytes, so expect rooms to be learned late, or not within 3,000 updates. We have only done the counting here; your run is the evidence.

**2. Twice the width or twice the updates.** There is no fixed answer; you are asked to measure one. What must hold is the budget. Double width at batch 20 for 3,000 updates shows 11.5 million bytes. So does normal width at batch 10 for 6,000 updates. Doubling the width makes the matrices about four times as large, so expect more memory and slower updates on a CPU; a GPU may hide much of that at this size. Use three seeds: the moment when colors are learned moves around a lot from seed to seed.

**3. The river.** The loss will fall and most hours will be predicted well, because a river level mostly follows its own last few readings. The model will miss the floods, whose cause lies 72 hours back in a window of 48. More training or a larger model cannot help. Lengthen the window to well over 72 hours, or add the mountain rainfall of three days ago as an extra input. And score the rising hours separately, or the average will hide them, just as it hid the colors.

**4. Asking about the older record.** The distance from the first room to the answer is 128 to 140 bytes, so a context of 192 reaches it. With distinct rooms and balanced targets, copying the nearest room fails half the time. Keeping two records in both cases prevents solving the task by counting records. Match the item number instead. Expect the training loss to be higher at first and the skill to take longer to appear. Test on both kinds of question separately. A rule that is never contradicted by the training data is a rule the model may use, whether or not you meant it.

### Control what a sequence model learns from

**1. Three microbatches.** Average of the means: (4 + 4 + 1) / 3 = 3.0. Average over tokens: (40 + 40 + 980) / 1,000 = 1.06. The first looks alarming because two tiny batches make up two thirds of it. The second describes the thousand tokens you trained on. If those 20 tokens are the ones you care about, give them more weight on purpose and say so.

**2. The document in front.** All three numbers are zero, or rounding error. With a causal mask, nothing that comes later can change earlier scores, and the first document's positions start at 0 anyway. Packing harms only the documents that have something in front of them, which is why a test on the first one proves nothing.

**3. Machines.** One machine's continuous record is a document; never let the window run from one machine into the next. The graded target is "failure in the next hour" at each minute where that hour is known, so the last hour of every record is not graded. The repair mark leaks if it is entered with the time of the fault but typed in later. So does any average or smoothing that uses minutes after the present one.

**4. Dividing by positions.** For one update, every gradient is scaled by the same factor, graded / positions. But the factor changes from update to update with the amount of padding and prompt, so the size of your updates now depends on something unrelated to learning. AdamW hides part of this, because it rescales gradients, but its running averages still mix updates of different sizes, and gradient clipping acts at a fixed size. Your logged loss also becomes too low, by a different amount each time.

### The real memory and compute budget

**1. Two batches.** The state is 250 million × 16 bytes = 4 GB. At the start of the backward pass there are 3 GB of weights and Adam state plus the activations. With 0.5 GB of activations that is 3.5 GB, less than the 4 GB at the optimizer step, so the step is the peak. With 6 GB it is 9 GB, and the start of the backward pass is the peak.

**2. Batch 2, context 512.** Compare saved activations with the gradients that replace them. The worksheet predicts 0.545 GiB or 0.385 GiB with recomputation. The measured proxy has the same number of positions but shape 1 × 1,024. Memory fell from 607 MiB to 469 MiB while time rose from 33 ms to 58 ms. That trade can be worthwhile if memory limits the batch. Measure 2 × 512 before assuming the same saving.

**3. Larger images.** 224 / 16 = 14, so 196 positions; 448 / 16 = 28, so 784. The state does not change (apart from a position table, if the model has one). Activations grow 4 times. Attention scores, if they are stored, grow 16 times.

**4. Compiling.** Break-even is 90 / 0.015 = 6,000 updates. For 2,000 updates you lose a minute: 30 seconds saved for 90 spent. With five restarts you pay up to five times. Debug without it, then switch it on for the long run, if the long run is long enough.

### Choose a model by its actual structure and files

**Sixteen key heads.** Keys and values each grow from 1,024 × 1,024 to 1,024 × 2,048, so each gains 1,048,576 weights. That is 2,097,152 per layer and 58,720,256 over 28 layers, about 10% more model.

**A "1B" card.** Input table: 256,000 × 2,048 = 524,288,000. Untied, so the output head costs the same again: 1,048,576,000 in total. Either the layers are nearly free, or "1B" does not count what you will load. Open the file and find out.

**Your own model.** In Qwen3-0.6B the feed-forward maps are the largest group, then attention, then the embedding table. In Gemma 3 270M the published split puts the embeddings first. A failure usually means an unknown model type, a missing `num_hidden_layers` because the settings sit inside a nested text configuration, or several components in one repository. Each is worth knowing before you plan a training run.

**Convolution or linear.** The convolution has 3 × 3 × 512 × 512 = 2,359,296 weights. The linear layer has 25,088 × 4,096 = 102,760,448, more than forty times as many. "Mostly convolutional" describes the drawing, not the parameters.

### Teach a small language model one useful behavior

**Rank 1.** Most people expect a collapse. Count first: rank 1 still trains about 630,000 numbers, one direction in and one out at every linear layer, and the task is a narrow one. We have not run this study for the book, so your result is the evidence. If rank 1 comes close to rank 8, the task needed little capacity and the errors that remain are about data. If it falls well short, look at *which* score falls. Format should be the last to go. With one seed, a gap of a few notes means nothing.

**Conflicting plans.** Any note is defensible if you decide it first and write it into the rules, for example `Next step: not agreed.` whenever two plans disagree. An adapter that has never seen such a message will usually pick one. The new examples must use training jobs, names and wordings. The conflicting messages you test with must come from other jobs. If you copy a failed test case into the training set, you have repaired the test and learned nothing about the next message.

**No corrected numbers.** The score for corrected numbers falls, because the training messages now teach "the first number is the number". Format, status and plan should hardly move. This is the shortcut experiment with a different regularity removed, and the average hides it again: only about a third of the messages contain a correction.

**Good and damaged parts.** It can learn the returns desk: its color, its light, its angle. Accuracy on held-out photos from the same two places will be excellent. Photograph good parts on the returns desk and damaged ones on the shelf, and score only those. Better still, photograph both kinds in both places before you train.

**The door test.** (From "a genuinely new input".) The job, the items and the name-free question are new, and the message counts passes and failures instead of problems. "19 passed, one failed" asks for a total of 20, which no training note ever needed. Whatever the adapter writes, check the number first.

### Teach domain conventions without turning weights into a database

**Old record, two records.** The old record agrees with the strong model's memory, so the answer comes out right for the wrong reason: 98% in our run. That is why a test in which prompt and memory agree tells you nothing about which one was used. Two dated records are harder. We have not run it, but a model that already ignores one plain record has little reason to respect a date. If your assistant needs dates, choose the current record in your program and show the model only that one. It is a one-line query, and it does not guess.

**Train the new warehouse too.** Expect the new bins to win where the old ones used to, some old ones to come back under unusual wordings, and the loss on ordinary sentences to rise again, because you have just trained longer on nothing but warehouse pages. This is a prediction, not a result from our runs. Now suppose it works perfectly. You have repaired today's stock list with a training run, and the next part moves this afternoon.

**Ten facts.** There is no key for this one. A useful check: for each fact marked "may change", find who changes it and where they write it down. That place is what the assistant should read. If no such place exists, a model will not fix it.

**The bridge.** How distance, road type and time of day relate to delivery time is the convention. The closed bridge is a fact, and the model has quietly folded it into its idea of those addresses. Feed it in as an input, for example a route length computed on today's map, and train on periods with and without the closure so that the input has something to explain.

### Project: make related text easy to retrieve

**By hand.** Up. The row becomes 0.60, 0.00, 1.00, 0.90. At scale 5 the exponentials are 20.09, 1, 148.41 and 90.02, so the right document gets 148.41 / 259.52 = 0.572 and the loss rises from 0.133 to 0.559. The vectors have not changed. The exam got harder.

**Same pairs, tiny batches.** Nearly, and not quite: our three seeds averaged 0.952 on validation, against 1.000. Sixteen times as many updates make up for most of the missing negatives on this easy task. Three negatives per question will rarely include the one document that is really confusing, so the last mistakes take longest to show up in the loss.

**The songs.** Clips from two versions of one song, a remix or a live recording, are false negatives if they count as different songs. So are two songs built on the same sample, if you would call those related. The vectors learn to ignore whatever changes within a song: which part of it is playing, whether anyone is singing at that moment. They may well keep the band's sound and the recording quality, since these help to tell songs apart. If you wanted "same mood", you have trained something else.

**One answer.** MiniLM puts 16.000 of 24 first. It needs at least 22. Add Biscuit to the list of nicknames and swap it for the real name before searching, or add the word to the text of its articles and rebuild those vectors. Both work at once and both can be undone. Retrain later when people also describe the machine's problems in words that neither the list nor the articles contain. That takes real questions, and on Monday you have none.

### Teach a tool decision and a complete tool interaction

**The last message.** Most readers expect an invented stock count. In our runs that happened, but the usual failure was milder and harder to notice: "I couldn't find the part. Do you have the part ID?", said to someone who had just typed it, or an apology without a second try. The reply is polite and blames the wrong thing. Now look at how the program scored such a reply when the lookup *never* works. It passes, because no count was stated. A rule that also asks for the true reason would be stricter, and you could write it.

**A third tool.** Schema validation comes first in the program: the executor and `parse_call` must know the new tool, or a perfect call is rejected as unknown. In the model, routing and the number of calls are at risk. It has only ever seen price questions refused, so expect a polite refusal although the tool now exists. The behavior you taught is out of date, not broken.

**Twenty turns.** Only conversations that hit the limit can change. If a service never answers, more turns mean more identical calls and the same missing answer. If it recovers late, some will now succeed. A higher limit hides a missing decision ("give up and say so") behind a larger bill.

**The thermostat.** For example, a room that has cooled to 12 °C, or a heater that is switched on and does not warm the room. The recorded controller never let the first happen, and the second was a fault. The model has no reason to do anything sensible in either, and held-out hours from the same good month cannot show it. Test it on a simulated house that reacts to its own settings.

### Project: turn a language model into a decision model

**By hand.** Option 0 still wins, because dividing by a positive number keeps the order. The logits become 0.3536, 0 and −0.3536, and the probabilities 0.456, 0.320 and 0.225. With option 1 right, the loss falls from 1.2588 to 1.1399: a modest model is punished less for being wrong. With option 0 right it rises from 0.5517 to 0.7863. Whether T = 2 is an improvement depends on how often each of these happens, and that is what the calibration split is for.

**Fewer wordings.** We ran it with one seed. The training loss ended at 0.175, no worse than seed 1 in the chapter with 0.176. Dev accuracy was 0.641, against 0.842 on average with ten wordings. The training loss says the sentences were learned. Only the dev split, whose wording is new, says that the meaning was not.

**The conveyor.** Three fixed labels that mean the same every day: level B, one output each, on an image backbone. Level C would help only if the list of outcomes changed from order to order. The group is at least the production batch, since parts from one batch share material, tool wear and lighting. If you want to claim that it works next month, hold out the latest weeks. The policy holds the threshold, the rule that a safety part never ships without a second check, and what happens when the camera delivers nothing. A cost belongs there too: shipping a bad part and scrapping a good one are not equally expensive.

**Two questions.** First ask B alone and write down its logits. That is the reference. Then: is the mask really used, and does it block A for every token of B? Is the model a hybrid, whose recurrent state runs past the mask? Is dropout off? Did the two edits of A have different lengths, so that padding or positions moved? Is a cache shared and changed by the first branch? Differences in the last decimals between batch shapes are rounding. A changed answer is not.

### Learn from preferences and from other models

**One preference, two betas.** The chosen answer gained 2, the rejected one lost 5, so the gap is 7. With `beta = 0.1`: `z = 0.7`, loss 0.403, and the pull is still 0.33. With `beta = 1`: `z = 7`, loss 0.0009, and the pull is 0.0009, so this pair is finished. The raw values of −20 never mattered, only the movement.

**A quarter swapped.** We have not run this, so here is the reasoning. DPO never asks which answer is *true*. A swapped pair pulls with the same strength in the wrong direction, so a quarter of wrong pairs cancels about as many right ones, and roughly half of the net push is left. Expect a weaker repair, with more invented plans than in the clean run. The loss warns you a little: it stops falling earlier, because no small change can satisfy both groups. In real data nobody tells you which quarter is swapped. Give some pairs to two people and count how often they disagree before you train.

**A larger student.** `python distill_digits.py --out runs/distill-64 --temperature 2 --hidden 64`. In our validation run with eight seeds the gap to the teacher nearly closed: 96.1% for the student taught with odds, 96.2% for the teacher. The odds beat the plain answers, 96.1% against 94.9%, in 7 seeds of eight. The bad teacher's student stayed at 79.0%. More capacity lets a student copy better, and that includes copying a bad teacher.

**The triage model.** Agreement with the teacher rewards copying its mistakes. The missing test is a set of cases judged by clinicians, or by what happened to the patients, scored for student and teacher alike. The missing control is a student of the same size and budget trained on the existing human decisions. Only then can you say what the large model added.

### Teach a small model to hear your domain

**Word error rate by hand.** Three changes: "the" was dropped, "two" became "to", and "now" was inserted. Seven words were said, so the rate is 3 ÷ 7, about 43%. The lost "the" is harmless. The lost "two" is the dangerous one, because nobody can tell which tank was meant. The rate counts them the same.

**A longer word list.** We have not run this one, so your result is the evidence. Expect the real terms to suffer a little, mostly where a made-up word sounds similar. The silent clips are the easier prediction: in our run the model read its list aloud, and a list three times as long gives it three times as much to say. If your tool uses a word list, it needs something in front that detects silence.

**One voice.** The trained terms should still beat the unchanged model, because spelling does not depend on the voice. They will probably fall short of the ten-voice run on speakers who sound different, and you also have only a tenth of the clips. That is a problem with the experiment: two things changed at once. To separate them, train a third time on ten voices with the same small number of clips.

**The form.** The program will learn to fill in fields it cannot see. The wanted outcome often comes at the end of an email, so after the cut the target names something that is not in the input. The program can only guess a likely outcome, and it will do so confidently in use too. Either keep the whole email, or empty every field whose evidence was cut off and teach the program to write "not stated". It is the same mistake as cutting a recording and leaving its transcript whole.

### Learn to turn noise into data

**1. By hand.** The mix is -0.4. Its distance is 0.9 from the mean for +1 (0.5) and 0.1 from the mean for -1 (-0.5). The likelihoods are 0.198 and 0.980, so the shares are 17% and 83%. The best guess is `0.17 - 0.83`, about -0.66. The noise that goes with it is `(-0.4 + 0.5 * 0.66) / 0.5 = -0.14`, and the velocity is `noise - original = 0.53`.

**2. Another target.** The difference is largest at very few steps. The first step starts almost at pure noise, where the original is 2% of the mix. To get the original from predicted noise you divide by that 0.02, so a small error becomes fifty times larger. With one step the distance to real points was 1.3606, against 0.2631 for velocity. With many steps each error can be corrected by the next guess, and at 64 steps the two were equally good: 0.0008 and 0.0012. These are single runs.

**3. Another schedule.** The mixtures in training changed, so did the velocity target, which depends on how fast the mix changes, and so did the sampler. The data and the form of the loss stayed the same. It works because both sides changed together: the distance at 64 steps was 0.0013. In the `contract` run only the sampler changed.

**4. Other data.** The stock team needs the generative model, because it needs plausible days. The reporting team needs one number, and an ordinary regression gives it. Trained with squared error, the network answers with the average: about 110 items if buses come on half the days. That is a fair number for a yearly total and a bad description of any single day. For the stock rule it is useless, since the shelf must survive the days with 200.

### Project: build a tiny sound generator from random weights

**1. By hand.** The guess at the clip is off by about `0.02 / 0.1 = 0.2` in the units the network works in. With a gain of 1 that is also the error in the file: 0.2, twice the size of a typical clip. With a gain of 8 it is divided by 8 after sampling, so 0.025, a quarter of a typical clip. Predicting velocity avoids the division by 0.1 altogether.

**2. Turn up the guidance.** Recognition was already at 100%, so the class measure cannot move. The gaps can. For pings, guidance helped in our run: the length gap fell from 0.52 to 0.23 and the loudness gap from 0.43 to 0.13, where real clips give about 0.1. The hisses paid for it. They came out too loud, with a loudness gap of 0.41 instead of 0.19, and the loudest came close to the limit of the file. In the crescents guidance only cost variety. Here it was a trade between classes. Measure it for every class, on validation clips.

**3. Read a claim.** Taking the gain out of the new recipe dropped recognition of pings to 62.5%. That supports the colleague: the gain matters. Adding the gain alone to the first recipe gave only 34.4% and a larger offset. That speaks against "the gain did it". The gain works together with something else. Next, run the first recipe with the velocity target alone, and with both, leaving batch size and number of updates as they were. Use at least three seeds for each, because the first recipe varied between 10.9% and 26.6% by seed alone.

**4. Other data.** A day has 1,440 minutes, so the reach should be about 1,440 values or more. Otherwise the evening cannot depend on the morning. For a single curve: does a simple classifier call a "weekend" curve a weekend, as often as it does for real held-out days? For the range: compare the distribution of the daily maximum, or of the hour when heating starts, with real days, and compare real days with other real days for scale. For copying: the distance from each generated day to its closest training day, next to the same distance for real days that were held out. Split by building and by week before you train. Neighboring days are too similar to land in different splits.

### Teach an image generator a small visual style

**The sizes.** In go 1,024 × 1,024 × 3 = 3,145,728 numbers. The grid is 128 by 128 with 4 numbers per cell, so 65,536 reach the denoiser. That is 48 times fewer, the same ratio as before, and four times as many as for a 512 by 512 card. A denoiser that lets every cell look at every other does about sixteen times the work in those layers, because four times as many cells each look at four times as many.

**No style word.** We have not run this one, so your result is the evidence. The style should spread further into ordinary prompts. With the word in the captions, the model has at least one thing to tie the paper and the stitches to. Without it, nothing in the caption explains them, so they become part of how every picture looks. In our run the style leaked even with the word, so compare the two adapters at the same number of updates.

**One thing that varies.** Number 03 is from Z. Its existing 11 joint successes already meet the rule. Paper color is the easiest to check. If half the cards are on other colors and the captions say which, the row that asks for dark blue or dark red paper should improve. The frame and stitches should stay, because they are still on every card. If you change the script but forget the captions, you teach the model that paper color is random, and the prompt will not control it.

**Friendly letters.** The adapter may have learned the customer's name, the word "delivery", an apology in the first line, and a certain length, all as part of "friendly". Test it with a friendly reply about something else ("thank a volunteer for painting the hall"), a friendly refusal, and a plain factual question that should not sound friendly at all. Compare each with the unchanged model. The last one shows whether the manner leaks into work that did not ask for it, like the frame around the mountain lake.

### When a model must live with its own predictions

**A longer free run.** Not all of them. With seed 0 the wave is gone: half a percent of the energy is left. With seed 2 it is 4%. With seed 1 the energy is back at 95%, with a direction of zero and an error of 1.35. That network flattened the wave for as long as it had been trained to, and then grew a wave of its own. Training on 16 steps says something about 16 steps. It promises nothing about the hundredth.

**More training.** It gets much better and does not become usable: the error after 400 steps falls from about 230% to 115%, still worse than a flat line, although a single step is now 99.7% right. The network that predicts the change goes from 30% to 6%. Five fitted numbers are still at 0.5%.

**By hand.** After four quarter moves the five cells hold 0.316, 0.422, 0.211, 0.047 and 0.004. After two half moves three cells hold 0.25, 0.5 and 0.25. The totals are 1 both times, and the center has moved one whole cell both times. The second peak is higher, because fewer averages were taken. One move of a whole cell would have copied the pulse exactly.

**A shop.** The error of the monthly plan made the way it is used, feeding forecasts back in, on past months. And the swing: how much the plan goes up and down from day to day, beside how much real sales do. A smooth plan may be a flat one. "Same as the same day last week" is the forecast it has to beat.

### Project: train a 3D fluid pressure solver

**Too few examples.** One is enough. A single random source contains all 4,095 patterns, and one solved box gives 4,095 pairs of source and pressure amounts, one pair for each gain. With clean labels one pair fixes a slope. The gains come out slightly less exact, off by up to 3 parts in a billion where 24 examples give half a part. The labels here are exact to about ten digits. With noisy labels the faintest patterns would suffer first, and more examples would earn their keep.

**A deeper network.** No. Eight layers see eight cells in each direction, and the far corner is thirteen away from the nearest pushed cell, so it would take thirteen layers. In our run the training loss fell from about 0.23 to 0.03, which looks like a triumph. The error on smooth sources stayed at 0.60. The bigger network had mostly fitted its 24 training examples. It also still invented a pressure when nothing was pushed.

**A ceiling.** 1 / (1 − 0.828) is about 5.81 times. The measured 5.50 times is close to it, so a better pressure model could have added almost nothing. The remaining time is in moving the speeds and the dye.

**Not a fluid.** An amount due is defined by a rule: net amount, minus discount, plus tax, rounded in a prescribed way. Compare the network with that rule, case by case. If they agree, the network has learned the rule, and the rule is what you should run: it is exact, it can be explained to a customer, and it does not drift when the tax rate changes to a value the network never saw. Look closely at the cases where they disagree. Those may be special agreements or mistakes, and they are the only part worth learning from.

### Scale one question at a time

**Width.** The square term quadruples and the linear term doubles. Twice the depth doubles the whole block term. Neither change multiplies every term by four.

**Recordings.** No new speakers. Budget 120 presentations, or their total duration if clips differ. Count distinct speaker identities separately.

### Turn a checkpoint into a usable application

**Labels.** Startup refuses the changed order before inference. Even perfect score agreement would leave the wrong names attached.

**Speech.** A wrong sample rate during conversion can escape. Start from the recording and compare the resulting features as well as the transcription.

**Reversed vectors.** The row ID or index check should fail before subtraction. If the server renumbers the reversed rows, compare each vector with the direct output for that particular input. An average over all the rows can survive the reversal unchanged.

### Understand larger models using the parts you already know

**One expert.** The largest score belongs to expert 0. Divide it by itself and the output is [2, 0]. No expert can be discarded on the evidence of one token.

**Patches.** Eight pixels per side gives 28 × 28 = 784 patches, four times as many before merging.

**Streams.** Both rows now return 4. The mean drops from 6 to 4. Each row still sums to one, but the columns no longer do.

### Connect architecture to data, memory and deployment

**Reach.** The left edges are 24, 17, 10 and 3. The digit is at 7. Four layers give it a path. Learning to use it is a separate question.

**Speech.** Twice as many seconds give twice as many stored vectors. One running state stays one size. Test whether it remembers the first name spoken after a long pause.

### Which model earned the job?

**1. The tied prior.** For each group of four messages, one belongs to access and four are sent there. Its F1 is 2 × 1 / (4 + 1) = 0.4. The three other desks each score zero. The average is 0.1. Accuracy is one in four.

**2. Lowering the bar.** LFM2 still wins validation. The test gain of 0.048909 clears 0.04 and the weakest recall of 0.50 meets the inclusive floor. The revised rule would accept it. Choosing that margin after reading the result spends the test set. Decide what an improvement is worth and try the new rule on new customers.

**3. Welds.** Two mistakes among four photographs can spoil one good weld or two, depending on the pairing. Put both views in the same split. If the line must work on new production lots, hold out whole lots too. Apply the two-view rule first, then count defective welds accepted and sound welds rejected. Set a limit on missed defects before comparing the cost of reinspection.

### Will your adapter recipe travel?

**1. The stop.** The complete sequence needs 129 positions. At 128 the audit rejects it before training. Silently dropping the last token would remove the lesson about when to stop.

**2. The starting score.** Eight to seven loses one, which is allowed. Nine to seven loses two and fails. Neither comparison tells you whether seven correct answers are enough for a customer.

**3. Dictation.** Two readings share words, facts and a speaker. An accidental twin in training can make test performance look better. Keep both recordings of a report together. If the claim concerns new speakers, group by speaker as well.

### Did the report follow the picture?

**1. The constant clerk.** “Hold” gets 48 of 72 actions. Each complete pair occurs 24 times. Always picking any one pair gets one third.

**2. A different reader.** A single fenced object can become readable. A list of objects still fails. Exact credit also requires the right condition and action. A parser change cannot correct “intact” on a scratched part. Record it as a new interface experiment.

**3. Meetings.** Choose two recordings with different speakers who introduce themselves. Keep the agenda fixed. Score the returned speakers against both rosters, then repeat without audio. If the names follow the agenda even when the introductions change, inspect what the model can hear.

### What does the cheaper model cost?

**1. A shorter wait.** None. Full training clears the latency limit and exceeds the memory allowance. The two adapters fit the allowance and miss the new time limit. Shrinking the workload or changing the hardware needs a new measurement.

**2. Reuse.** Any number of students can reuse saved answers for the same inputs, teacher revision and target format. Charge for producing them once, then include reading and storage costs. A fresh pool needs fresh predictions.

**3. Wildlife.** Time a request from sleep through loading, prediction and return to sleep. Measure energy per cycle as well. A method that wins on repeated warm requests can spend most of an hourly camera's budget starting up.

### What changed when the weights stayed still?

**1. Intact.** There are no false alarms. All six scratches pass. Twelve correct answers tell you very little about the six you cared about.

**2. Refresh.** It might help by matching the camera used in evaluation. That would give the model access to the panel. Refresh from the training set and measure on untouched views.

**3. Fan.** The noise estimate can drift with frozen weights. Feed the same recordings in the same order to a second copy with its estimate fixed. Compare both on the same quiet and noisy clips.

### Can one adapter keep two jobs?

**1. Period.** The seed 7 answer recovers a point. The seed 19 answer is still in the wrong form. Preserve the original exact score alongside the relaxed one.

**2. Three steps.** A tie is plausible between two near-perfect steps and four perfect ones. Try both seeds on validation. Reserve another fresh set of jobs and returns before claiming confirmation.

**3. Birds.** The classifier may rename a familiar gull as a new one. Try four new photographs and two familiar lookalikes. Compare with six new photographs per batch at the same update count and check both groups.

### When should the desk stay blank?

**1. One answer.** The suggestion is right and no review-only message gets a desk. One tenth coverage fails. Perfect accuracy among suggestions can coexist with very little help.

**2. One desk.** Both terms point to access. The rule counts distinct desks. Rejecting every “and” would send this one for review.

**3. Curator.** Raising the cutoff can increase review work. Count pictures sent to the curator per shift, then time a sample. Keep a separate tally of automatically filed pictures that went to the wrong place.

### What did the missing dash cost?

**1. Two spellings.** Normalize before counting distinct keys. The first pair gives one known key. The second gives two and needs clarification.

**2. Shortlist.** Round 8 has 23 plain shortlist hits against 22 for round 9. Choose round 8 for that goal. Write down the goal before opening test.

**3. Birds.** The number identifies the banded bird. It says little about which bird sang. Require a verified link between the sound segment and the bird before using the number as a label.

### Did the teacher help, or did the labels?

**1. Seats.** The mix stays at 16 and 16. The multiplier changes how strongly each half contributes to the update. Changing the number of readings would be another trial.

**2. One control.** Round 10 beats round 1 on all three seeds and by more than two points on average. That comparison credits the whole package. Round 11 tests whether training a teacher earns its cost.

**3. Transcripts.** Train a direct student on the same extra transcripts with the same student budget. If the license excludes that use, report that the comparison is unavailable. Compare permitted alternatives and limit the conclusion to that choice.

### Which washers need a second look?

**1. Agreement.** A disagreement changes a call into review. It cannot turn a wrong first answer into a correct automatic one. Here the exact totals stay at 44 and 41.

**2. False hold.** The condition is valid and the action is hold, so the second camera never gets a vote. A check of proposed releases cannot catch that false alarm.

**3. Audio.** More volume amplifies the clipped sound. Ask for the number again at a lower gain or compare a second microphone. Keep an option to ask a person when both are unclear.

### Design your first independent model

**One limit.** The sign costs 2.89 min and the line 2.57 min. The saving exceeds 0.2 minute. Without the guardrail the line advances to a final test.

**Portraits.** Stop on validation. Count misses on the same portraits for both systems. Time saved elsewhere cannot pay for extra misses under this rule.

**The unrelated request.** The app fits the size limit, suggests a desk on half the messages and gets nine in ten suggestions right. Removing the last guard lets it through. The job seeker still goes to delivery. Changing the rule did nothing for that customer.

### Models and versions, checked on a date

**Storage.** Half a byte each gives 8.5 GB against 198.5 GB. Price all the weights you must keep.

**Sound.** The output must now make audio or something a decoder can turn into audio. A speech input encoder alone cannot do that.

### Learn from public training projects

**Longer answers.** Eight times 15 gives 120 supervised positions. The total stays at 800. That changes the amount of teaching per update.

**Recordings.** Adjacent clips of the same recording stay together. The same speaker or room can recur in other recordings. Group by speaker if you claim to handle new speakers.

<a id="the-final-independent-project"></a>
## The final independent project

A strong project plan contains the prediction contract, lawful data, independent split, baseline, training objective, small correctness test, measured feasibility test, fixed quality evaluation, artifact contract, and failure policy. It also states what evidence would make you stop.

If a first run fails, a strong next step identifies the earliest wrong boundary and proposes one controlled change. 'Use a bigger model' is justified only when evidence points to a capacity limit rather than missing information, bad labels, broken preprocessing, or an unsuitable objective.

When you can explain your model's input, target, learned values, loss, update, evaluation and deployment path without relying on the name of a library, you have completed the core learning goal of this book.

<a id="companion-guide-and-verification-record"></a>
# Appendix D  What was run, and what was not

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

| Run | Where it is used | Date | Machine | Time |
|---|---|---|---|---|
| Three parameters, two classes | [chapter 1](#train-your-first-model-before-learning-the-whole-field) | 2026-12-24 | x86_64 | 0.139 s |
| The same model on XOR labels | [chapter 1](#train-your-first-model-before-learning-the-whole-field) | 2026-12-24 | x86_64 | 0.136 s |
| Nine models on the XOR labels | [chapter 2](#numbers-tensors-parameters-and-learning) | 2026-12-24 | x86_64 | 4.0 min |
| A model cannot recover an input it was not given | [chapter 3](#task-design) | 2026-12-24 | x86_64 | 0.506 s |
| The same models under two splits | [chapter 4](#build-a-dataset-that-teaches-the-job) | 2026-12-26 | x86_64 | 3.41 s |
| A comparison of two models by independent machine | [chapter 5](#decide-whether-the-model-actually-improved) | 2026-12-24 | x86_64 | 0.093 s |
| How often a 95% interval contains the truth | [chapter 5](#decide-whether-the-model-actually-improved) | 2026-12-24 | x86_64 | 29.8 s |
| The same comparison with five times as many machines | [chapter 5](#decide-whether-the-model-actually-improved) | 2026-12-24 | x86_64 | 0.149 s |
| Boosting against logistic regression, asked three ways | [chapter 6](#project-turn-four-sensor-readings-into-a-useful-prediction) | 2026-12-24 | x86_64 | 1.9 min |
| Hours remaining from the same readings | [chapter 6](#project-turn-four-sensor-readings-into-a-useful-prediction) | 2026-12-24 | x86_64 | 1.73 s |
| Fault alerts from four readings | [chapter 6](#project-turn-four-sensor-readings-into-a-useful-prediction) | 2026-12-24 | x86_64 | 2.58 s |
| The same sweep with 8 examples per update | [chapter 7](#read-and-control-the-training-loop) | 2026-12-24 | x86_64 | 67.8 s |
| The same sweep with plain gradient descent | [chapter 7](#read-and-control-the-training-loop) | 2026-12-24 | x86_64 | 58 s |
| A learning-rate sweep with AdamW | [chapter 7](#read-and-control-the-training-loop) | 2026-12-24 | x86_64 | 1.9 min |
| One healthy loop and four broken ones | [chapter 7](#read-and-control-the-training-loop) | 2026-12-24 | x86_64 | 41.4 s |
| Sixteen trials on a grid, sixteen at random | [chapter 7](#read-and-control-the-training-loop) | 2026-12-24 | x86_64 | 4.5 min |
| Six quiet mistakes and the test that finds each | [chapter 8](#diagnose-failures-before-making-the-model-larger) | 2026-12-24 | x86_64 | 23.8 s |
| Four ways to resume one run | [chapter 9](#make-a-run-reproducible-and-recoverable) | 2026-12-24 | x86_64 | 43.5 s |
| Four networks, one assumption | [chapter 10](#project-classify-your-own-small-image-collection) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 8.5 min |
| Trained on three desks | [chapter 10](#project-classify-your-own-small-image-collection) | 2026-12-24 | x86_64 | 14.5 min |
| Acceptable, bent or scratched | [chapter 10](#project-classify-your-own-small-image-collection) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 15.4 min |
| Real leaves, more and more labels | [chapter 10](#project-classify-your-own-small-image-collection) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 15.0 min |
| Metal parts, more and more labels | [chapter 10](#project-classify-your-own-small-image-collection) | 2026-12-24 | x86_64 | 23.0 min |
| Two views of each washer | [chapter 10](#project-classify-your-own-small-image-collection) | 2026-12-26 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| A box from a mask, and a mask from a box | [chapter 11](#project-locate-one-object-with-a-box) | 2026-12-24 | x86_64 | 14.3 s |
| One object, one box | [chapter 11](#project-locate-one-object-with-a-box) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 13.2 min |
| Masks, and three ways to spoil them | [chapter 11](#project-locate-one-object-with-a-box) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 13.0 min |
| Small objects, with and without Dice | [chapter 11](#project-locate-one-object-with-a-box) | 2026-12-24 | x86_64 | 55.5 min |
| The same model at five context lengths | [chapter 13](#train-a-miniature-language-model-from-random-weights) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 14.5 min |
| Exact answers about unseen items | [chapter 13](#train-a-miniature-language-model-from-random-weights) | 2026-12-24 | x86_64 | 1.6 min |
| Five masking and counting mistakes, made on purpose | [chapter 14](#sequence-training) | 2026-12-24 | x86_64 | 62.6 s |
| Peak memory, predicted and measured | [chapter 15](#the-real-memory-and-compute-budget) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 16.5 s |
| What a name like 0.6B contains | [chapter 16](#choose-a-model-by-its-actual-structure-and-files) | 2026-12-24 | x86_64 | 4.44 s |
| The same number of updates on 25, 100 or 400 examples | [chapter 17](#teach-a-small-language-model-one-useful-behavior) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 10.7 min |
| Each method needs its own learning rate | [chapter 17](#teach-a-small-language-model-one-useful-behavior) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 4.8 min |
| LoRA against training every weight | [chapter 17](#teach-a-small-language-model-one-useful-behavior) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 13.1 min |
| Five checks and exact house wording | [chapter 17](#teach-a-small-language-model-one-useful-behavior) | 2026-12-26 | x86_64 | 0.116 s |
| What prompting alone achieves | [chapter 17](#teach-a-small-language-model-one-useful-behavior) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 44.5 s |
| What four bits save on a small model, and what they cost | [chapter 17](#teach-a-small-language-model-one-useful-behavior) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 5.6 min |
| A training set in which every message had a plan | [chapter 17](#teach-a-small-language-model-one-useful-behavior) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 9.0 min |
| Learning a rule, learning facts, and the price | [chapter 18](#teach-domain-conventions-without-turning-weights-into-a-database) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 11.1 min |
| Batch size, accumulation and false negatives | [chapter 19](#project-make-related-text-easy-to-retrieve) | 2026-12-24 | x86_64 | 2.5 min |
| Teaching an embedder nicknames | [chapter 19](#project-make-related-text-easy-to-retrieve) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 47.7 s |
| A query with the device name removed | [chapter 19](#project-make-related-text-easy-to-retrieve) | 2026-12-26 | Intel Core Ultra 9 275HX CPU |  |
| The tiny encoder in batches of four | [chapter 19](#project-make-related-text-easy-to-retrieve) | 2026-12-24 | x86_64 | 28.7 s |
| A tiny encoder from nothing | [chapter 19](#project-make-related-text-easy-to-retrieve) | 2026-12-24 | x86_64 | 30 s |
| Permanent timeouts and retries | [chapter 20](#teach-a-tool-decision-and-a-complete-tool-interaction) | 2026-12-26 | x86_64 | 0.028 s |
| Perfect single decisions, failing conversations | [chapter 20](#teach-a-tool-decision-and-a-complete-tool-interaction) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 23.4 min |
| Calibration, and when not to answer | [chapter 21](#from-a-language-model-to-a-decision-model) | 2026-12-24 | x86_64 | 8.06 s |
| Choosing among options with a pointer | [chapter 21](#from-a-language-model-to-a-decision-model) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 3.6 min |
| A 610-parameter student and its teachers | [chapter 22](#add-preferences-and-distillation-only-after-supervised-learning-works) | 2026-12-24 | x86_64 | 4.5 min |
| The same lesson for a student eight times wider | [chapter 22](#add-preferences-and-distillation-only-after-supervised-learning-works) | 2026-12-24 | x86_64 | 1.9 min |
| Repairing one bad habit with preference pairs | [chapter 22](#add-preferences-and-distillation-only-after-supervised-learning-works) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 17.5 min |
| Sixteen new words for a speech model | [chapter 23](#speech-recognition-train-a-small-model-to-hear-your-domain) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 12.5 min |
| The same task on the cosine schedule | [chapter 24](#diffusion-principles) | 2026-12-24 | x86_64 | 2.2 min |
| The same task with the noise target | [chapter 24](#diffusion-principles) | 2026-12-24 | x86_64 | 60.3 s |
| Two crescents from noise | [chapter 24](#diffusion-principles) | 2026-12-24 | x86_64 | 36.9 s |
| Breaking the contract | [chapter 24](#diffusion-principles) | 2026-12-24 | x86_64 | 3.7 min |
| Guidance on the sound generator | [chapter 25](#project-build-a-tiny-sound-generator-from-random-weights) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| Three repairs to a sound recipe | [chapter 25](#project-build-a-tiny-sound-generator-from-random-weights) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 6.3 min |
| A sound generator from random weights | [chapter 25](#project-build-a-tiny-sound-generator-from-random-weights) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 7.4 min |
| A house style for an image generator | [chapter 26](#project-teach-an-image-generator-a-small-visual-style) | 2026-12-24 | NVIDIA GeForce RTX 5090 Laptop GPU | 38.6 s |
| Order the cutouts before you train | [chapter 26](#project-teach-an-image-generator-a-small-visual-style) | 2026-12-26 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| Keeping the total is not keeping the shape | [chapter 27](#dynamics-and-rollouts) | 2026-12-24 | x86_64 | 29.7 s |
| More varied data helps where it is relevant | [chapter 27](#dynamics-and-rollouts) | 2026-12-24 | x86_64 | 2.2 min |
| One good step is not a good simulation | [chapter 27](#dynamics-and-rollouts) | 2026-12-24 | x86_64 | 66 s |
| Training on its own predictions can win by going flat | [chapter 27](#dynamics-and-rollouts) | 2026-12-24 | x86_64 | 6.4 min |
| Many small predictions or a few large ones | [chapter 27](#dynamics-and-rollouts) | 2026-12-24 | x86_64 | 33.3 s |
| A pressure solver that found the formula | [chapter 28](#project-train-a-3d-fluid-pressure-solver) | 2026-12-24 | x86_64 | 5.84 s |
| The October 2026 fluid model, read again | [chapter 28](#project-train-a-3d-fluid-pressure-solver) | 2026-12-24 | x86_64 | 0.322 s |
| Where one gain per pattern stops working | [chapter 28](#project-train-a-3d-fluid-pressure-solver) | 2026-12-24 | x86_64 | 2.2 min |
| A network that cannot see far enough | [chapter 28](#project-train-a-3d-fluid-pressure-solver) | 2026-12-24 | x86_64 | 2.6 min |
| Sixteen strings, four widths | [chapter 29](#scale-a-working-experiment-toward-one-billion-parameters) | 2026-12-26 | x86_64 | 5.6 s |
| One embedding through two paths | [chapter 30](#turn-a-checkpoint-into-a-usable-application) | 2026-12-26 | Intel Core Ultra 9 275HX CPU |  |
| A digit in two sizes | [chapter 30](#turn-a-checkpoint-into-a-usable-application) | 2026-12-26 | x86_64 | 0.342 s |
| Move the digit, keep the question | [chapter 32](#connect-architecture-to-data-memory-and-deployment) | 2026-12-26 | x86_64 | 2.71 s |
| Two chances to route each customer | [chapter 33](#which-router-earned-the-job) | 2026-12-26 | Intel Core Ultra 9 275HX CPU |  |
| A familiar form under a new job title | [chapter 34](#the-same-job-in-three-languages) | 2026-12-26 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| A valid report for a missing picture | [chapter 35](#which-washer-did-you-see) | 2026-12-26 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| What fits and what responds | [chapter 36](#what-is-the-cheaper-model) | 2026-12-26 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| A teacher costs a fit too | [chapter 36](#what-is-the-cheaper-model) | 2026-12-26 | Intel Core Ultra 9 275HX CPU |  |
| Two switches in one training loop | [chapter 37](#did-the-weights-do-it) | 2026-12-26 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| One adapter, two forms | [chapter 38](#keep-the-first-form) | 2026-12-26 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| A smaller job for the router | [chapter 39](#earn-the-suggestion) | 2026-12-26 | cpu |  |
| The missing dash | [chapter 40](#read-the-ticket) | 2026-12-26 | cpu |  |
| The teacher and the label budget | [chapter 41](#who-got-more-labels) | 2026-12-26 | cpu |  |
| A second look at a pass | [chapter 42](#a-second-look-at-a-pass) | 2026-12-26 | NVIDIA GeForce RTX 5090 Laptop GPU |  |
| An unfamiliar customer request | [chapter 43](#design-your-first-independent-model) | 2026-12-26 | Intel Core Ultra 9 275HX CPU |  |
| A print shop with a second tray | [chapter 43](#design-your-first-independent-model) | 2026-12-26 | x86_64 | 0.004 s |
| Rebuild only the affected steps | [appendix E](#tools) | 2026-12-26 | Intel Core Ultra 9 275HX CPU |  |

These chapters have no run behind them in this edition:

- [12  How a sequence model becomes a prediction machine](#how-a-language-model-becomes-a-prediction-machine)
- [31  Understand larger models using the parts you already know](#understand-larger-models-using-the-parts-you-already-know)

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

The companion's scripts write a receipt beside each run. Keep them, including the disappointing ones. [Chapter 9](#make-a-run-reproducible-and-recoverable) says what else to save and why, and `templates/` has pages to copy.

<a id="tools"></a>
# Appendix E  Pumas Library, Tuldok and Rheon as optional tools

Everything in this book runs with plain Python and PyTorch. You can finish it without installing anything on this page. These three projects come from this book's author, so read the praise with that in mind and check the limits.

Read this as of 24 December 2026. All three change quickly. The linked pages are the authority.

| Tool | One sentence | You might want it when |
|---|---|---|
| Pumas Library | Keeps your local models in one place and runs them | the same model is on your disk three times |
| Tuldok | Plans, runs and compares experiments | your run ledger has thirty rows and you have stopped trusting it |
| Rheon and its surrogate lab | A fluid simulator, and models trained to imitate it | you liked [chapter 28](#project-train-a-3d-fluid-pressure-solver) |

<a id="tools-pumas-library"></a>
## Pumas Library

[Pumas Library](https://github.com/MrScripty/Pumas-Library) is a desktop app and a local server for models. It searches Hugging Face, resumes interrupted downloads, imports files you already have, and keeps each model's details beside its files. Other programs can then use the same copy. To run a model it installs one of several engines, such as llama.cpp, stable-diffusion.cpp or PyTorch, and offers the model to other programs through a local address. [Version 0.9.0](https://github.com/MrScripty/Pumas-Library/releases/tag/v0.9.0) was released on 24 December 2026, under the MIT license. [H08](#source-h08)

**December 26, 2026 check.** GitHub’s latest release link still led to 0.9.0. The 0.9.1 tag documents fixes for Qwen3-ASR and English-only Whisper transcription, fresh Torch installs on Linux and macOS, access checks and shared requests. Check the actual build before relying on a fix. Some models still need extra audio packages. [U28](#source-u28)

**It does not train.** It is useful before training and after it.

| Where in the book | What it can do for you |
|---|---|
| [Set up a workspace you can trust](#your-computer-and-the-training-workspace) | Fetch a large model over a slow line and pick up again after an interruption |
| [Chapter 16](#choose-a-model-by-its-actual-structure-and-files) | Show a model's kind, format and size before you download it |
| [Chapter 23](#speech-recognition-train-a-small-model-to-hear-your-domain) | Use the chapter’s direct Python baseline. For a Pumas comparison verify the Qwen3-ASR fix and match clips, prompts, decoding and scoring |
| [Chapter 26](#project-teach-an-image-generator-a-small-visual-style) | Try a supported image model and compare the same prompts and settings |
| [Chapter 30](#turn-a-checkpoint-into-a-usable-application) | Check support for the operation. The documented ONNX route covers embeddings. Use `examples/shipping/serve.py` for the book’s digit classifier [U29](#source-u29) |

Know these limits before you plan around it:

- The PyTorch it installs is there to serve models. Keep the training environment from [Set up a workspace you can trust](#your-computer-and-the-training-workspace) separate.
- Linux on an ordinary PC is the main platform. Windows and Apple-silicon versions exist, and several engines have never been run on a real graphics card there. The release notes list which.
- The installers are not signed, so Windows and macOS will warn you. Compare the file with the published checksums.
- The 0.9.0 notes describe vLLM and SGLang tests with stand-ins. Check live inference before depending on either.
- The 0.9.1 Torch generation response uses placeholder usage counts. Embedding and reranking routes get counts from the encoder. [U30](#source-u30) [U31](#source-u31)
- The announced 0.10.0 change concerns local Ollama support. Move compatible GGUF files to llama.cpp. Ollama Cloud is separate.
- An optional feature shares your models with other people over a network. It is off until you turn it on.

We checked the v0.9.1 Torch sidecar directly, using a dedicated loopback port and a temporary token. The runner loaded the pinned MiniLM snapshot through `/api/load`, then used the private `/api/text/embeddings` route [U31](#source-u31) [U41](#source-u41). See [chapter 30](#turn-a-checkpoint-into-a-usable-application) for the measured comparison. It does not cover desktop installation, the public gateway or a book-trained classifier.

<a id="tools-tuldok"></a>
## Tuldok

[Tuldok](https://github.com/MrScripty/Tuldok) is a local workspace for experiments. You describe datasets, training recipes and benchmarks as small files in your Git repository, next to your own scripts. Tuldok uses declared dependencies to plan which steps need to run again and shows results side by side. [H07](#source-h07)

Its habits are the ones from [chapter 9](#make-a-run-reproducible-and-recoverable):

- It runs steps from a **committed** copy of your code. A run from edited files is possible, and is marked as scratch.
- List imported helpers too. If `train.py` imports `preprocess.py`, put both in `sources` so an edit to the helper invalidates the old result.
- Planning runs no project code. Thread and memory declarations are advisory. Builds can be preapproved, and `estimate` executes project code. Inspect a borrowed project before either operation. [U32](#source-u32)
- If your script writes one row per case, it can compare two models case by case, and check a saved comparison again later.
- It can check a plan for the next test in which the decision rule is already written down.

**Setup.** For native Linux or WSL2 setup, install Python 3.10+ and PostgreSQL 16–18 tools. The helper initializes a private database. Compose can run PostgreSQL 17 in a container with Tuldok on the host. Start on CPU with [text intents](https://github.com/MrScripty/Tuldok/tree/1b3d8952/examples/text-intents) or the [validation trial](https://github.com/MrScripty/Tuldok/blob/1b3d8952/docs/agent-quickstart.md#L262), then try committed replay and handoff. The managed tiny project expects separate CUDA and CPU environments.

**Its limits:**

- At the December 26 snapshot we found no project-wide license or published release. A bundled font has separate terms. Check permissions before redistributing.
- **Split by group first.** Project `freeze` orders eligible records by seeded content hash with an ID fallback and divides that order by shares. A speaker can cross splits. Preserve externally assigned groups in downstream steps rather than splitting the records again. [U32](#source-u32)
- Built-in CPU classification covers images, text and audio intervals. You can also run your own GPU training script.
- It runs the commands you give it. Look at a project from somebody else before you say yes.

<a id="rebuild-the-two-routers"></a>
### Rebuild the two routers

Take a spare clone of the [companion](https://github.com/MrScripty/training-your-own-models-companion) at `de1c051`. Use a disposable branch for your edit. Open `projects/model-selection`. The full commands are in its README. With Tuldok at `1b3d8952` and its local database ready, ask for a plan before starting a build [U32](#source-u32).

```bash
python -m tuldok_project plan project steps/tfidf steps/majority --json
```

Find the preparation step. It supplies the same split to both the word model and the majority rule. Connect the Python 3.12 CPU environment and the Python 3.14 environment with the classical packages, one binding at a time. Build, then ask for the same plan again. Predict which steps it wants to run.

Now add a comment to `prepare.py` and commit the edit in your spare clone. Plan and build again. Tuldok tracks the file as a source. A comment changes its fingerprint without changing the examples. If our predictions change, we have something to investigate.

> **Run receipt: Rebuild only the affected steps.** Both builds matched the archived probabilities for both baselines. The rows count steps marked for building.
>
> | Measured | Value | On |
> |---|---|---|
> | Initial plan | 3.000 |  |
> | No changes | 0.000 |  |
> | Helper edited | 3.000 |  |
>
> Run 2026-12-26 · Intel Core Ultra 9 275HX CPU. Command: `python examples/studies/decisions.py managed`
>
> **What went wrong.** The first host interpreter lacked os.pidfd_open. The local runner could not use it. Check the host interpreter before provisioning the step environments.
>
> **Limits.** One managed installation and one source change. The replay checks recorded plans and output digests.

From the book download, run `python examples/studies/decisions.py managed`. It checks the saved plans and matches the ordered validation probabilities to the recorded digests. The comment made both downstream fits run again. Their probabilities still agreed exactly on 24.000 messages. An unlisted helper would escape this check. Compare the imports with the source lists before trusting a reused result.

<a id="tools-rheon"></a>
## Rheon and the surrogate lab

[Rheon](https://github.com/MrScripty/Rheon) is a 3D fluid simulator written in Rust, still in development. The [Rheon Surrogate Lab](https://github.com/MrScripty/rheon-surrogate-lab) trains models to imitate parts of it and measures them against ordinary numerical methods. A **surrogate** is a model that stands in for a slower calculation. Both are under the Apache 2.0 license. [H05](#source-h05) [H09](#source-h09)

You need neither to follow this book. The fluid project in [chapter 28](#project-train-a-3d-fluid-pressure-solver) brings its own pressure solver. The lab is here for another reason. It is a long and honest record of trying: more than two hundred trained models, each with a card, and many conclusions of the form "this did not work, and here is how we know". Some of this book's best lessons came from there.

| Lesson | Where |
|---|---|
| A model cannot recover an input it was not given | [chapter 3](#task-design) |
| New variants are not new kinds; test the labels first | [chapter 4](#build-a-dataset-that-teaches-the-job) |
| A plain method beat all 35 learned ones; switching the learning off changed little | [chapter 5](#decide-whether-the-model-actually-improved) |
| A small error grows when a model feeds on its own output | [chapter 27](#dynamics-and-rollouts) |

To look around, start with the [model overview](https://github.com/MrScripty/rheon-surrogate-lab/blob/main/projects/surrogate-lab/notes/portfolio-overview.md), then open any card in [`notes/fits`](https://github.com/MrScripty/rheon-surrogate-lab/tree/main/projects/surrogate-lab/notes/fits) and read the paragraphs called "Observed outcome" and "Lesson".

**Its limits.** The large files, the trained weights and simulation data, are not in the repository, so a fresh copy shows the earlier results but cannot rebuild them. The comparisons cover small scenes, most of them sealed boxes. Treat the numbers as lessons about method and not as evidence that learned simulators do or do not work in general.

<a id="tools-how-they-fit"></a>
## How the three fit together

Rheon makes data. The lab trains on it. Tuldok compares the results. Pumas keeps and serves models. They work separately, and nothing breaks if you use one, or none.

If you add only one habit from this page, take the cheapest: save every prediction, one row per case, and commit your code before you run it. That needs no tool at all.

<a id="glossary"></a>
# Glossary with links to explanations

Use each link to return to the explanation and its worked project. Terms introduced at several levels point to a useful first or central explanation.

- **Activation.** An intermediate value produced during a forward pass. [Explanation](#what-one-training-step-actually-means)
- **Activation checkpointing.** Recomputing selected activations during backward to save memory. [Explanation](#the-largest-memory-knobs-are-often-ordinary-ones)
- **Activation function.** A nonlinear transformation such as ReLU or GELU, distinct from an intermediate activation value. [Explanation](#a-neural-layer-is-a-learned-transformation)
- **Active parameters.** The subset involved in processing a token; not the complete resident or trainable parameter count. [Explanation](#total-active-and-effective-are-not-synonyms)
- **AdamW.** An adaptive optimizer with decoupled weight decay. [Explanation](#optimizer-parameters)
- **Aliasing.** A tone too high for the sample rate coming back as a lower one. [Explanation](#waveforms-frames-and-log-mel-features)
- **Amdahl's law.** The untouched part of a process limits the speedup of the whole. [Explanation](#speed-up-the-whole-not-the-part)
- **Approximate nearest neighbors.** An indexing approach trading some exact-search fidelity for faster vector retrieval. [Explanation](#use-the-trained-index-consistently)
- **Architecture.** The form of the model computation and arrangement of its learned parts. [Explanation](#a-model-is-a-computation-with-adjustable-values)
- **Architecture/data relationship.** The connection between what a model can represent and what its examples must demonstrate. [Explanation](#how-the-architecture-changes-the-data-you-need)
- **ASR hallucination.** Text generated by a recognizer despite the corresponding words being absent from the audio; silence and noise probes help expose this. [Explanation](#silence-noise-and-hallucination-probes)
- **Assistant-only loss.** Loss on assistant responses, while user, system and tool-observation text remains context. [Explanation](#loss-masks-teach-the-desired-part)
- **Attention.** A learned way for a position to combine information from other permitted positions. [Explanation](#attention-lets-a-position-combine-information)
- **Attention mask.** A rule controlling which positions may influence a representation. [Explanation](#attention-masks-and-loss-masks-solve-different-problems)
- **Audio-transcript alignment.** Ensuring that a segment’s target text contains exactly the words present in that segment, rather than the transcript of a longer recording. [Explanation](#segment-and-align-never-blindly-crop-the-pair)
- **Autocast.** A framework policy choosing compute precision for supported operations without necessarily changing stored parameter dtype. [Explanation](#precision-policy-and-autocast)
- **Autograd.** Automatic differentiation used to calculate gradients. [Explanation](#the-gradient-tells-you-how-a-small-change-affects-loss)
- **Automatic speech recognition (ASR).** Converting recorded speech audio into a written transcript; distinct from generating speech, identifying speakers, or summarizing a transcript. [Explanation](#the-project-accurate-workshop-voice-notes)
- **Average precision.** A ranking metric summarizing precision as recall increases. [Explanation](#read-the-first-result-before-tuning)
- **Backpropagation.** Computing parameter gradients through the model computation. [Explanation](#the-gradient-tells-you-how-a-small-change-affects-loss)
- **Base model.** A pretrained model before a particular instruction or task adaptation. [Explanation](#base-models-and-instruction-models)
- **Baseline.** A simpler or unchanged system used as the comparison before training. [Explanation](#start-with-a-baseline-you-can-beat)
- **Batch.** Examples processed together or contributing to one update, depending on the stated unit. [Explanation](#batch-size-is-a-statistical-and-systems-choice)
- **Batch normalization.** Rescaling features by statistics of the batch, or by running averages when the model is used. [Explanation](#batch-normalisation)
- **BCE.** Binary cross-entropy, a loss for binary targets such as foreground versus background. [Explanation](#choose-a-pixel-loss-that-does-not-reward-empty-predictions)
- **BF16.** A two-byte floating-point format with a different precision/range tradeoff from FP16. [Explanation](#begin-with-quantities-rather-than-model-names)
- **BF16 master-state distinction.** The difference between low-precision operation dtype and higher-precision stored parameters or optimizer state. [Explanation](#precision-policy-and-autocast)
- **Bias.** An additive learned value in a model transformation. [Explanation](#a-model-is-a-computation-with-adjustable-values)
- **Bootstrap.** Estimating uncertainty by resampling groups. [Explanation](#resample-the-groups)
- **Boundary F1.** Precision/recall-based agreement of boundaries under a specified spatial tolerance. [Explanation](#high-iou-is-not-exact-outline-accuracy)
- **Boundary tolerance.** The distance within which predicted and reference boundary points count as matching. [Explanation](#high-iou-is-not-exact-outline-accuracy)
- **Break-even.** How long a faster method must run to repay its preparation. [Explanation](#what-does-the-preparation-cost)
- **Calibration.** Checking and adjusting the relationship between predicted probabilities and observed outcomes. [Explanation](#calibration-and-abstention)
- **Calibration split.** Held-out examples used to fit a probability correction without fitting the original predictor. [Explanation](#separate-fitting-calibration-selection-and-testing)
- **Catastrophic forgetting.** Loss of previously useful behavior during adaptation to a different or narrower distribution. [Explanation](#continued-pretraining-changes-the-text-distribution)
- **Causal mask.** The rule that hides later positions, so a prediction cannot see its own answer. [Explanation](#5-masks-who-is-allowed-to-read-whom)
- **Chain rule.** Multiply local slopes along a path. [Explanation](#one-backward-pass-by-hand)
- **Character error rate (CER).** The analogous edit rate over declared character units; useful when whitespace-delimited words are unsuitable. [Explanation](#wer-cer-and-a-worked-error)
- **Chat template.** A model-specific serialization that converts roles, turns and optional tools into the tokens expected by a chat checkpoint. [Explanation](#why-the-template-is-part-of-the-model)
- **Checkpoint.** Saved model state, with additional optimizer and random state when intended for resume. [Explanation](#checkpoints-serve-different-purposes)
- **Class imbalance.** Unequal representation of target classes, often requiring slice-aware evaluation. [Explanation](#small-image-datasets-fail-in-recognizable-ways)
- **Classifier free guidance.** A sampling technique combining conditional and unconditional predictions. [Explanation](#ask-for-something-conditioning-and-guidance)
- **CLM.** A contrastive approach comparing separately encoded state and action representations. [Explanation](#the-clm-route-encode-the-sides-separately)
- **Closed-loop evaluation.** Testing a model that receives the results of its own actions. [Explanation](#closed-loop-evaluation-with-a-mock-executor)
- **Code-switching.** Alternating languages within speech, which requires separate evaluation rather than assuming single-language quality transfers. [Explanation](#what-cohere-transcribe-actually-does)
- **Completion-only loss.** Loss computed on the completion after a prompt, excluding prompt targets. [Explanation](#loss-masks-teach-the-desired-part)
- **Confidence interval.** A range that would catch the true value in a stated share of repeated studies, usually 95%. [Explanation](#small-samples-have-uncertainty)
- **Conformer.** An acoustic architecture combining local convolutional processing with attention over a longer context. [Explanation](#what-cohere-transcribe-actually-does)
- **Conjugate gradients.** An iterative solver for large symmetric systems; with a preconditioner it is called PCG. [Explanation](#how-the-classical-solver-works)
- **Connectionist temporal classification (CTC).** A sequence objective summing probabilities of frame-level paths that collapse to the desired transcript, including a blank label. [Explanation](#ctc-versus-autoregressive-transcription)
- **Context.** How far back a sequence model can see when it makes one prediction. [Explanation](#count-the-distance-first)
- **Context length.** The amount of input history available to a sequence model. [Explanation](#why-this-architecture-needs-this-kind-of-data)
- **Continued pretraining.** Continuing a pretrained model’s original language-modeling objective on additional text. [Explanation](#continued-pretraining-changes-the-text-distribution)
- **Contour.** A boundary extracted from a predicted or labeled region. [Explanation](#classification-detection-semantic-segmentation-and-instances)
- **Contour hierarchy.** Relationships among outer boundaries and nested holes or regions. [Explanation](#from-probability-map-to-polygon)
- **Contrastive loss.** An objective making matched representations score above selected alternatives. [Explanation](#contrastive-learning-turns-a-batch-into-a-classification-problem)
- **Convolution.** One small filter applied at every position. [Explanation](#one-filter-many-positions)
- **Cosine similarity.** The normalized dot product measuring vector direction similarity. [Explanation](#what-an-embedding-represents)
- **Courant number.** How many cells the flow crosses in one step. [Explanation](#physics-understand-the-fields)
- **Coverage.** The share of cases a system acts on instead of passing to a person. [Explanation](#know-when-not-to-answer)
- **CPU/GPU inference.** Running the same learned function on different devices with compatible preprocessing, numeric policy, and output checks. [Explanation](#use-the-trained-index-consistently)
- **Cross entropy.** A loss penalizing low probability assigned to the correct target. [Explanation](#a-loss-turns-a-desired-output-into-a-training-signal)
- **CTC blank.** A special no-output label used when collapsing CTC paths; distinct from a written space. [Explanation](#ctc-versus-autoregressive-transcription)
- **Data augmentation.** Training-input transformations justified by a target-preservation assumption. [Explanation](#small-image-datasets-fail-in-recognizable-ways)
- **Data leakage.** Information crossing an evaluation boundary or appearing before it would be available. [Explanation](#split-related-things-before-making-derivatives)
- **Dataset card.** A record of data sources, rights, processing, splits, coverage, and limitations. [Explanation](#build-a-data-card-before-the-long-run)
- **Dead unit.** A ReLU that is off for every example. [Explanation](#one-backward-pass-by-hand)
- **Decode.** Producing subsequent tokens incrementally. [Explanation](#full-attention-and-the-growing-cache)
- **Dense model.** A model whose dense blocks normally participate for each token, unlike selectively routed experts. [Explanation](#total-active-and-effective-are-not-synonyms)
- **Depthwise convolution.** Local filtering independently within channels. [Explanation](#recurrent-state-and-short-convolution)
- **Detection.** Predicting object locations and usually their classes. [Explanation](#classification-detection-semantic-segmentation-and-instances)
- **Device budget.** The combined memory, compute, storage, power, and response-time constraints of the target device. [Explanation](#from-small-model-to-small-device-product)
- **Dice.** Twice the overlap over the sum of the two areas. [Explanation](#choose-a-pixel-loss-that-does-not-reward-empty-predictions)
- **Dice loss.** An overlap-based objective derived from the Dice similarity of predicted and target regions. [Explanation](#choose-a-pixel-loss-that-does-not-reward-empty-predictions)
- **Diffusion.** A generative approach learning to reverse a noise-corruption process. [Explanation](#just-enough-diffusion-what-target-did-the-network-learn)
- **Direction (cosine).** Whether the predicted pattern has the right shape in the right place, whatever its size. [Explanation](#error-size-and-direction)
- **Distillation.** Training a student using selected teacher behavior or distributions. [Explanation](#distillation-transfers-behavior-rather-than-compressing-a-file)
- **Double quantization.** Quantizing quantization constants as well as base weights to reduce storage overhead. [Explanation](#when-qlora-earns-its-complexity)
- **DPO.** Direct Preference Optimization: fitting chosen-versus-rejected preferences relative to a reference policy. [Explanation](#preference-data-says-which-answer-is-better)
- **Dropout.** Random suppression during training that must be disabled for ordinary evaluation. [Explanation](#dropout-and-other-regularization)
- **Dual encoder.** An architecture encoding the two sides of a comparison separately. [Explanation](#extend-embeddings-to-images-and-multiple-modalities)
- **Effective batch.** All microbatches contributing to one optimizer update. [Explanation](#batch-size-is-a-statistical-and-systems-choice)
- **Embedding.** A learned vector representation used for a specified prediction, similarity, or retrieval task. [Explanation](#what-an-embedding-represents)
- **Embedding table.** A learned lookup from discrete IDs to vectors. [Explanation](#the-embedding-table-turns-ids-into-vectors)
- **Encoder-decoder.** A model that forms an intermediate representation and transforms it into an output representation. [Explanation](#a-tiny-encoder-decoder-with-skip-connections)
- **Energy ratio.** Squared size of the prediction over squared size of the truth; far below 1 means the model is fading out. [Explanation](#error-size-and-direction)
- **Epoch.** One pass through a defined dataset, where that concept applies. [Explanation](#epochs-steps-and-stopping)
- **Equal-budget control.** The same start and the same number of updates, without the new idea. [Explanation](#your-own-mistakes-are-data-only-if-they-stay-yours)
- **Evaluation.** A fixed procedure for comparing task behavior against requirements. [Explanation](#make-the-baseline-answer-first)
- **Executor.** The ordinary program that checks a proposed call and runs it. [Explanation](#closed-loop-evaluation-with-a-mock-executor)
- **Expert parallelism.** Placing experts on separate devices and dispatching tokens. [Explanation](#distributed-memory-introduces-communication)
- **Export.** Packaging a learned artifact and its interface for a particular inference runtime. [Explanation](#export-quantize-and-verify-instead-of-assuming)
- **F1.** The harmonic mean of precision and recall. [Explanation](#read-the-first-result-before-tuning)
- **False negative.** A genuinely positive or relevant example treated as negative by a decision or training construction. [Explanation](#false-negatives-hard-negatives-and-leakage)
- **Feature.** Information represented in a form the model can consume. [Explanation](#features-are-the-information-you-make-available)
- **Feature channel.** One learned component of a representation at each spatial or temporal position. [Explanation](#convolutions-features-and-the-output-head)
- **Final holdout protocol.** Evaluating a protected test set only after model and pipeline choices are fixed. [Explanation](#open-the-test-set-once)
- **Fine tuning.** Further training starting from pretrained weights. [Explanation](#three-different-meanings-of-full-training)
- **Finite-difference check.** Measure a slope by nudging a value. [Explanation](#one-backward-pass-by-hand)
- **FlashAttention.** IO-aware execution of exact attention. [Explanation](#latent-attention-and-exact-kernels)
- **Flow matching.** Learning a vector field for a path between noise and data distributions. [Explanation](#revisit-the-theory-noise-prediction-score-prediction-and-flow-matching)
- **Forced alignment.** Estimating where supplied transcript units occur in an audio recording; it does not verify that the supplied words are correct. [Explanation](#segment-and-align-never-blindly-crop-the-pair)
- **Foreground imbalance.** A segmentation condition where target-object pixels are much rarer than background pixels. [Explanation](#choose-a-pixel-loss-that-does-not-reward-empty-predictions)
- **FP16.** A two-byte floating-point format whose numeric behavior differs from BF16. [Explanation](#begin-with-quantities-rather-than-model-names)
- **FP32.** A four-byte floating-point format. [Explanation](#begin-with-quantities-rather-than-model-names)
- **Frozen feature extractor.** A pretrained component whose parameters remain unchanged while another part learns. [Explanation](#transfer-learning-before-a-bigger-scratch-network)
- **Full fine-tuning.** Updating all model parameters starting from pretrained weights; it does not mean random initialization. [Explanation](#repeat-the-project-with-every-weight-trainable)
- **Full parameter training.** Updating every selected model parameter rather than only an adapter or head. [Explanation](#three-different-meanings-of-full-training)
- **Gain.** How strongly one pattern of the input is scaled in the output. [Explanation](#physics-learn-global-pressure)
- **GQA.** Grouped-query attention: several query heads share a smaller number of key/value heads. [Explanation](#read-a-configuration-as-an-engineering-document)
- **GQA and MQA.** Sharing KV heads among several or all query heads. [Explanation](#full-attention-and-the-growing-cache)
- **Gradient.** The local rate of change of loss with respect to a parameter. [Explanation](#the-gradient-tells-you-how-a-small-change-affects-loss)
- **Gradient accumulation.** Combining several microbatch gradients before an optimizer update. [Explanation](#batch-size-is-a-statistical-and-systems-choice)
- **Gradient boosting.** An ensemble built by adding learners that improve the remaining prediction error. [Explanation](#start-with-a-baseline-you-can-beat)
- **Gradient caching.** A technique recomputing or caching parts of embedding training to support a larger logical contrastive batch. [Explanation](#batch-size-means-something-different-here)
- **Gradient checkpointing.** Recomputing selected forward activations during backward to trade extra compute for lower memory use. [Explanation](#which-knob-moves-which-pile)
- **Gradient clipping.** Limiting unusually large gradients before updating. [Explanation](#optimizer-parameters)
- **Grouped split.** Keeping related records in the same partition to protect evaluation independence. [Explanation](#separate-fitting-calibration-selection-and-testing)
- **Hard negative.** An incorrect candidate that is plausibly confusable with the correct match. [Explanation](#false-negatives-hard-negatives-and-leakage)
- **Hidden unit.** A value between input and answer. [Explanation](#a-neural-layer-is-a-learned-transformation)
- **Hybrid.** Combination of different sequence-mixing mechanisms. [Explanation](#why-hybrid-models-keep-some-attention)
- **Hyperparameter.** A configuration choice controlling the model or training procedure. [Explanation](#a-model-is-a-computation-with-adjustable-values)
- **Imputation.** Filling missing values using a rule fitted only on appropriate training data. [Explanation](#start-with-a-baseline-you-can-beat)
- **In-batch negatives.** Other examples in a training batch used as alternative candidates in a contrastive objective. [Explanation](#batch-size-means-something-different-here)
- **Index consistency.** Agreement among the saved encoder, preprocessing, vector representation, and indexed documents. [Explanation](#use-the-trained-index-consistently)
- **Inference.** Using fitted model parameters to produce an output. [Explanation](#cpu-and-gpu-are-two-deployment-targets)
- **Input.** The information available to the model when a prediction is made. [Explanation](#name-the-input-the-target-and-the-decision)
- **Instance segmentation.** Predicting distinct masks for individual objects. [Explanation](#classification-detection-semantic-segmentation-and-instances)
- **IoU.** Intersection over union: the overlap of two regions divided by the area they cover together. [Explanation](#intersection-over-union)
- **Jev.** A hosted typed-decision model; its private internals are not reproduced here. [Explanation](#jev-kev-clm-and-jepa-are-different-names)
- **KDA.** Kimi Delta Attention, a gated recurrent linear-attention mechanism. [Explanation](#recurrent-state-and-short-convolution)
- **Kev.** An open decision-model implementation studied separately from Jev. [Explanation](#jev-kev-clm-and-jepa-are-different-names)
- **KL divergence.** How far one set of probabilities is from another. [Explanation](#one-preference-worked-by-hand)
- **Knowledge editing.** Methods designed to change targeted factual associations, with locality/generalization limits requiring evaluation. [Explanation](#knowledge-editing-has-a-different-promise)
- **KV cache.** Stored attention state used to avoid repeated generation computation. [Explanation](#training-and-generation-use-different-controls)
- **L2 normalization.** Rescaling a vector to unit Euclidean length. [Explanation](#what-an-embedding-represents)
- **Label.** The recorded correct target for an example. [Explanation](#name-the-input-the-target-and-the-decision)
- **Last-token pooling.** Using the final nonpadding token representation as the sequence embedding under the model's trained contract. [Explanation](#what-an-embedding-represents)
- **Latent autoencoder.** A model mapping images or audio to and from a smaller learned representation. [Explanation](#the-latent-autoencoder-and-text-encoder-each-have-one-job)
- **Laya.** A public ModernBERT-based typed-decision model used as a study case. [Explanation](#why-laya-is-a-useful-first-study-model)
- **Leakage.** Test information reaching training. [Explanation](#split-related-things-before-making-derivatives)
- **Learnability.** Whether the desired mapping can be inferred from the available information and examples under the chosen model. [Explanation](#generalize-the-project-to-your-own-input-to-output-task)
- **Learning curve.** A comparison of performance as training data or training budget increases. [Explanation](#how-the-architecture-changes-the-data-you-need)
- **Learning rate.** The scale of an optimizer update. [Explanation](#learning-rate-and-schedule)
- **Least squares.** A formula for the best line. [Explanation](#some-models-can-be-solved-instead-of-trained)
- **Lineage.** Hashes linking a result to its inputs. [Explanation](#record-inputs-by-content)
- **Linear attention.** Sequence mixing that avoids the usual quadratic pair matrix. [Explanation](#recurrent-state-and-short-convolution)
- **Load balancing.** Mechanism to avoid unusably uneven expert traffic. [Explanation](#what-changes-during-moe-training)
- **Log-Mel spectrogram.** Successive short-window frequency representations pooled through Mel filters and logarithmically scaled, using the model processor’s expected conventions. [Explanation](#waveforms-frames-and-log-mel-features)
- **Logistic regression.** A linear score transformed into a class probability, fitted from labeled examples. [Explanation](#start-with-a-baseline-you-can-beat)
- **Logit.** An unnormalized prediction score before probability conversion. [Explanation](#a-loss-turns-a-desired-output-into-a-training-signal)
- **Logits.** Unnormalized scores over the vocabulary before conversion to token probabilities. [Explanation](#the-output-head-decides-what-is-predicted)
- **LoRA.** Low-rank adaptation: freeze a base matrix and learn a smaller factorized correction. [Explanation](#lora-is-a-learned-correction-matrix)
- **LoRA alpha.** A scale parameter; standard LoRA multiplies the adapter correction by alpha divided by rank. [Explanation](#lora-is-a-learned-correction-matrix)
- **LoRA rank.** The inner dimension of the two adapter matrices, controlling the rank and capacity of their product. [Explanation](#lora-is-a-learned-correction-matrix)
- **Loss.** A numeric training objective comparing prediction and target. [Explanation](#the-loss-says-how-wrong-the-probabilities-are)
- **Loss mask.** Marks which predictions are graded; separate from what may be read. [Explanation](#attention-masks-and-loss-masks-solve-different-problems)
- **Macro-F1.** The average of per-class F1 scores, giving each class equal weight. [Explanation](#small-image-datasets-fail-in-recognizable-ways)
- **MAE.** Mean absolute error, measured in the target's units. [Explanation](#change-the-output-predict-a-number-instead)
- **Margin.** A required score or distance separation between desired and undesired outcomes. [Explanation](#contrastive-learning-turns-a-batch-into-a-classification-problem)
- **Master weights.** An additional high-precision parameter copy maintained by some mixed-precision training schemes. [Explanation](#count-memory-before-you-spend-time)
- **Mean pooling.** Averaging selected position representations into one vector. [Explanation](#what-an-embedding-represents)
- **mHC.** Constrained learned routing among residual streams. [Explanation](#residual-connections-can-have-several-streams)
- **Microbatch.** The examples handled in one forward/backward pass. [Explanation](#batch-size-is-a-statistical-and-systems-choice)
- **Mixed precision.** Using different numeric formats for different parts of training. [Explanation](#full-training-needs-more-than-weights)
- **Mixture of experts.** A model that routes each token through selected expert networks while retaining the larger expert collection. [Explanation](#total-active-and-effective-are-not-synonyms)
- **MLA.** Learned latent representation of attention KV information. [Explanation](#latent-attention-and-exact-kernels)
- **Model card.** A record of model purpose, provenance, evaluation, tested targets, and limitations. [Explanation](#write-a-model-card-that-makes-honest-claims)
- **Model/index SHA contract.** Using cryptographic file identities to ensure a saved encoder, preprocessing, and vector index belong together. [Explanation](#use-the-trained-index-consistently)
- **MRR.** Mean reciprocal rank of the first relevant result. [Explanation](#evaluate-the-retrieval-product-not-just-its-loss)
- **MTP.** Training prediction targets beyond the immediate next token. [Explanation](#pretraining-and-later-objectives)
- **Multimodal embeddings.** Representations that support matching or retrieval across different input modalities. [Explanation](#extend-embeddings-to-images-and-multiple-modalities)
- **Multimodal input.** Input combining more than one type of information, such as text and audio. [Explanation](#generalize-the-project-to-your-own-input-to-output-task)
- **nDCG.** Normalized discounted cumulative gain, a ranking metric rewarding relevant results near the top. [Explanation](#evaluate-the-retrieval-product-not-just-its-loss)
- **NF4.** NormalFloat four-bit quantization, designed for representing approximately normally distributed weights. [Explanation](#when-qlora-earns-its-complexity)
- **Noise schedule.** How much signal and how much noise is in the mix at each time. [Explanation](#damage-an-example-then-ask-what-it-was)
- **Nullspace.** The part of an answer that has no effect, such as a constant added to a pressure. [Explanation](#physics-start-with-the-job)
- **Offset.** The average of a waveform, which should be zero. [Explanation](#an-audio-evaluation-sheet-that-answers-the-task)
- **On-policy data.** Data collected from the current version of the model. [Explanation](#your-own-mistakes-are-data-only-if-they-stay-yours)
- **On-policy distillation.** Teacher supervision on the student's own continuations. [Explanation](#pretraining-and-later-objectives)
- **One-batch check.** Memorize one batch to test the loop. [Explanation](#overfit-one-batch-first)
- **Optimizer.** The rule that updates parameters using gradients and possibly history. [Explanation](#optimizer-parameters)
- **Optimizer state.** Persistent tensors an optimizer maintains beyond weights and gradients, such as Adam first and second moments. [Explanation](#count-memory-before-you-spend-time)
- **Option pointer.** A readout scoring candidate options supplied in the input. [Explanation](#level-c-a-pointer-over-options-supplied-in-the-input)
- **Out-of-distribution.** Inputs that differ meaningfully from the conditions represented in training and evaluation. [Explanation](#a-probability-is-a-claim-that-needs-checking)
- **Overconfidence.** Stated probabilities that are higher than the accuracy. [Explanation](#calibration-probabilities-need-testing)
- **Overfitting.** Improving fit to training examples without matching improvement on new cases. [Explanation](#when-training-improves-and-validation-worsens)
- **Packing.** Placing several examples in one training window. [Explanation](#packing-and-truncation-are-modeling-decisions)
- **Padding.** Placeholder positions added to make sequence shapes compatible. [Explanation](#packing-and-truncation-are-modeling-decisions)
- **Parameter.** An adjustable learned value in the model. [Explanation](#a-model-is-a-computation-with-adjustable-values)
- **Parameter sharding.** Dividing stored training parameters among devices. [Explanation](#distributed-memory-introduces-communication)
- **Partial fine-tuning.** Updating selected existing parameters while freezing the others. [Explanation](#what-is-actually-updated)
- **Patch merger.** Combination of neighboring features into fewer input units. [Explanation](#multimodality-connects-encoders-to-a-sequence-model)
- **Perplexity.** E raised to the power of the loss; roughly, how many choices the model hesitates between. [Explanation](#facts-in-the-weights-then-the-facts-change)
- **Persistence.** The forecast "nothing changes". [Explanation](#score-the-change-not-only-the-state)
- **Pipeline parallelism.** Distributing successive layer groups across stages. [Explanation](#distributed-memory-introduces-communication)
- **Policy.** A model seen as something that chooses actions. [Explanation](#one-preference-worked-by-hand)
- **Polygon simplification.** Reducing boundary vertices while bounding an allowed geometric change. [Explanation](#from-probability-map-to-polygon)
- **Pooling.** Summarizing a region by its maximum or average. [Explanation](#one-filter-many-positions)
- **Precision.** The fraction of predicted positive cases that are actually positive. [Explanation](#read-the-first-result-before-tuning)
- **Preconditioner.** A cheap approximate solve that lets an iterative solver finish in fewer rounds. [Explanation](#how-the-classical-solver-works)
- **Prediction contract.** The page fixing input, output, timing and costs. [Explanation](#the-prediction-contract)
- **Prefill.** Processing the supplied prefix or prompt. [Explanation](#full-attention-and-the-growing-cache)
- **Preflight.** Cheap checks before a long run. [Explanation](#write-the-rule-then-check-then-spend)
- **Pretraining.** Learning an initial representation or generative model from a broad objective. [Explanation](#three-different-meanings-of-full-training)
- **Pretraining from scratch.** Training a newly initialized model rather than adapting pretrained weights. [Explanation](#compare-scratch-training-with-adapting-a-finished-model)
- **Probability calibration.** Agreement between stated probabilities and observed outcome frequencies. [Explanation](#a-probability-is-a-claim-that-needs-checking)
- **Projection.** The fluid step that uses pressure to remove spurious compression. [Explanation](#physics-start-with-the-job)
- **Projector.** Map from encoder features to a backbone's feature width. [Explanation](#multimodality-connects-encoders-to-a-sequence-model)
- **QAT.** Training that accounts for quantization effects. [Explanation](#separate-three-kinds-of-sparsity-and-compression)
- **QLoRA.** Training floating-point low-rank adapters through a frozen quantized language-model base. [Explanation](#when-qlora-earns-its-complexity)
- **Quantization.** Representing selected numeric values with fewer bits under a specific runtime format. [Explanation](#cpu-and-gpu-are-two-deployment-targets)
- **Query instruction.** A task description added to a retrieval query in the format expected by an instruction-aware embedding model. [Explanation](#what-an-embedding-represents)
- **Qwen3 embedding representation.** The selected Qwen encoder's last-token-pooled, normalized vector with model-specific query formatting. [Explanation](#what-an-embedding-represents)
- **R-squared.** A regression comparison against predicting the mean, whose interpretation depends on the evaluation data. [Explanation](#change-the-output-predict-a-number-instead)
- **RAG.** Retrieval-augmented generation: supplying retrieved external evidence to a model at inference time. [Explanation](#start-with-the-questions-the-model-must-answer)
- **Recall.** The fraction of actual positive cases that the system finds. [Explanation](#read-the-first-result-before-tuning)
- **Recall@k.** A retrieval measure of relevant results found among the first k candidates under the task's relevance definition. [Explanation](#evaluate-the-retrieval-product-not-just-its-loss)
- **Receptive field.** The area of the input that one output can see. [Explanation](#convolutions-features-and-the-output-head)
- **Recurrent state.** Persistent summary updated as tokens arrive. [Explanation](#recurrent-state-and-short-convolution)
- **Reference model.** The unchanged copy from which preference training measures movement. [Explanation](#one-preference-worked-by-hand)
- **Reference policy.** A fixed baseline distribution used to measure how the trained policy changes completion likelihoods. [Explanation](#preference-data-says-which-answer-is-better)
- **Regression.** Predicting a numeric quantity rather than a discrete class. [Explanation](#change-the-output-predict-a-number-instead)
- **Regularization.** Constraints or training choices intended to improve generalization rather than only training fit. [Explanation](#what-each-tabular-control-changes)
- **Reliability.** In calibration, the relationship between predicted probability bins and observed outcomes. [Explanation](#a-probability-is-a-claim-that-needs-checking)
- **Reranker.** A second-stage model scoring a smaller candidate set more precisely. [Explanation](#evaluate-the-retrieval-product-not-just-its-loss)
- **Resampling.** Changing an audio sample grid with suitable filtering; downsampling must suppress frequencies above the new Nyquist limit. [Explanation](#waveforms-frames-and-log-mel-features)
- **Resident parameters.** Complete weights that must be stored somewhere. [Explanation](#the-feed-forward-network-becomes-a-mixture-of-experts)
- **Residual connection.** Adding an earlier representation to a learned transformation. [Explanation](#a-neural-layer-is-a-learned-transformation)
- **Risk.** The share of the accepted decisions that are wrong. [Explanation](#know-when-not-to-answer)
- **RMSE.** Root mean squared error, emphasizing larger errors while retaining target units. [Explanation](#change-the-output-predict-a-number-instead)
- **ROC-AUC.** A score-ranking measure comparing positive and negative examples across thresholds. [Explanation](#read-the-first-result-before-tuning)
- **Rollout.** Letting a model run on its own predictions, each output becoming the next input; also called a free run. [Explanation](#one-good-step-is-not-a-good-simulation)
- **RoPE.** Rotary positional embeddings: positional relationships represented by rotations in attention coordinates. [Explanation](#read-a-configuration-as-an-engineering-document)
- **Router.** Learned function that selects experts for token representations. [Explanation](#the-feed-forward-network-becomes-a-mixture-of-experts)
- **Run manifest.** A saved record of model/data identity, configuration, versions and execution details for one experiment. [Explanation](#inspect-what-the-run-produced)
- **RVQ.** Several codebooks used successively for discrete signal representation. [Explanation](#multimodality-connects-encoders-to-a-sequence-model)
- **Sample rate.** The number of waveform amplitude measurements per second; changing a file header is not resampling. [Explanation](#waveforms-frames-and-log-mel-features)
- **Sampler.** The rule that turns repeated predictions into one result. [Explanation](#generate-by-guessing-many-times)
- **Search budget.** A trial count fixed in advance. [Explanation](#spend-a-fixed-search-budget)
- **Seed.** An initial state for pseudo-random generation. [Explanation](#randomness-has-several-sources)
- **Semantic segmentation.** Assigning a class to each pixel without necessarily separating individual instances. [Explanation](#classification-detection-semantic-segmentation-and-instances)
- **Semi-Lagrangian.** Moving a quantity by looking upstream along the flow for its previous value. [Explanation](#physics-understand-the-fields)
- **Sequence distillation.** Using teacher-produced complete output sequences as student training targets. [Explanation](#distillation-transfers-behavior-rather-than-compressing-a-file)
- **SFT.** Supervised fine-tuning on examples of desired output conditioned on the supplied input. [Explanation](#run-the-smallest-adapter-experiment)
- **Shared expert.** Expert used for all tokens alongside selected experts. [Explanation](#the-feed-forward-network-becomes-a-mixture-of-experts)
- **Short convolution.** A sequence-mixing operation over a local window, used with input-dependent gates in LFM2. [Explanation](#liquid-models-offer-a-small-hybrid-comparison)
- **Shortcut.** A rule that fits the training data but is not the one you meant. [Explanation](#did-it-learn-the-rule-you-meant)
- **Skip connection.** A path that hands full-size features to a later layer. [Explanation](#a-tiny-encoder-decoder-with-skip-connections)
- **Slice.** A part of the data scored separately. [Explanation](#teach-the-difficult-cases-on-purpose)
- **Smooth L1.** A loss that is squared for small errors and proportional for large ones. [Explanation](#two-losses-teach-two-outputs)
- **Soft penalty and hard constraint.** A rule added to the loss, or built into the computation so it cannot be broken. [Explanation](#keep-the-total)
- **Sparse attention.** Attention over a selected subset of positions. [Explanation](#sliding-windows-and-selected-positions)
- **Speaker diarization.** Estimating which speaker spoke when; a separate task from recognizing the spoken words. [Explanation](#segment-and-align-never-blindly-crop-the-pair)
- **Speculative decoding.** Draft proposals checked by a target model. [Explanation](#pretraining-and-later-objectives)
- **SSM.** Structured state-space sequence model. [Explanation](#recurrent-state-and-short-convolution)
- **Structured output.** An output governed by explicit fields, types, labels, or other schema constraints. [Explanation](#generalize-the-project-to-your-own-input-to-output-task)
- **SWA.** Direct attention limited to a moving local window. [Explanation](#sliding-windows-and-selected-positions)
- **Target.** The desired output used to define correctness during training. [Explanation](#name-the-input-the-target-and-the-decision)
- **Target modules.** The specific network modules selected to receive trainable adapters. [Explanation](#lora-is-a-learned-correction-matrix)
- **Target scaling.** Transforming target values during training and reversing the transformation for output. [Explanation](#change-the-output-predict-a-number-instead)
- **Teacher forcing.** Training that always continues from the correct history, never from the model's own. [Explanation](#mask-decisions-rather-than-observations)
- **Temperature (distillation).** A number that divides the teacher's scores so that small differences show. [Explanation](#distillation-transfers-behavior-rather-than-compressing-a-file)
- **Temperature in calibration.** A held-out-fitted logit scale used to improve probability calibration. [Explanation](#calibration-and-abstention)
- **Temperature in contrastive learning.** A scale controlling the sharpness of contrastive candidate probabilities. [Explanation](#contrastive-learning-turns-a-batch-into-a-classification-problem)
- **Temperature in generation.** A logit rescaling used to change a sampled token distribution. [Explanation](#training-and-generation-use-different-controls)
- **Tensor.** A numeric array with shape, dtype, and device. [Explanation](#scalars-vectors-matrices-and-tensors)
- **Tensor parallelism.** Splitting matrix operations across devices. [Explanation](#distributed-memory-introduces-communication)
- **Term recall.** The share of clips in which a special term was written correctly. [Explanation](#wer-cer-and-a-worked-error)
- **Test.** A held-out evaluation role used after development choices are fixed. [Explanation](#separate-fitting-calibration-selection-and-testing)
- **Test set.** Held-out data used after development choices are fixed. [Explanation](#small-samples-have-uncertainty)
- **TF-IDF.** Term frequency-inverse document frequency, a sparse representation weighting local term counts against corpus prevalence. [Explanation](#what-the-keyword-baseline-represents)
- **Threshold.** A selected cutoff converting a score into a decision. [Explanation](#read-the-first-result-before-tuning)
- **Tied embeddings.** One table used for both input and output. [Explanation](#count-the-model-you-will-actually-load)
- **TinyML.** Machine learning designed around tight device memory, compute, power, and latency limits. [Explanation](#from-small-model-to-small-device-product)
- **Tokenization.** Converting text into the discrete token identifiers expected by a particular model. [Explanation](#what-an-embedding-represents)
- **Tokenizer.** A mapping between text and model token identifiers. [Explanation](#from-text-to-token-identifiers)
- **Tool observation.** The result returned by the external executor and supplied as context to the model. [Explanation](#mask-decisions-rather-than-observations)
- **Tool schema.** A structured specification of a tool name, purpose, argument types and constraints. [Explanation](#architecture-determines-what-the-dataset-must-contain)
- **Top-k routing.** Selecting k expert assignments for each token. [Explanation](#the-feed-forward-network-becomes-a-mixture-of-experts)
- **Training from scratch.** Optimizing randomly initialized parameters rather than adapting pretrained weights. [Explanation](#three-different-meanings-of-full-training)
- **Transfer learning.** Reusing a pretrained representation for a new task. [Explanation](#transfer-learning-before-a-bigger-scratch-network)
- **Triplet loss.** An objective comparing an anchor, a positive match, and a negative example. [Explanation](#contrastive-learning-turns-a-batch-into-a-classification-problem)
- **Truncation.** Discarding input or target content beyond a length limit. [Explanation](#packing-and-truncation-are-modeling-decisions)
- **Validation.** An evaluation role used to compare candidates and select configuration or checkpoints. [Explanation](#separate-fitting-calibration-selection-and-testing)
- **Validation set.** Held-out data used to guide experiment choices. [Explanation](#small-samples-have-uncertainty)
- **Velocity (diffusion).** How the mix changes as noise is added. [Explanation](#revisit-the-theory-noise-prediction-score-prediction-and-flow-matching)
- **Virtual environment.** An isolated Python package directory tied to a chosen interpreter. [Explanation](#python-files-and-environments)
- **Voice activity detection (VAD).** Predicting which audio regions likely contain speech, with a tradeoff between non-speech suppression and accidentally deleting quiet speech. [Explanation](#silence-noise-and-hallucination-probes)
- **Weight decay.** A parameter-shrinking term applied by the optimizer. [Explanation](#optimizer-parameters)
- **Word error rate (WER).** Substitutions plus deletions plus insertions, divided by the number of reference words under a specified normalization/tokenization policy. [Explanation](#wer-cer-and-a-worked-error)
- **Word list (contextual biasing).** Expected words given to a speech model in its prompt. [Explanation](#establish-the-unadapted-baseline)
- **XOR.** True when two signs differ. [Explanation](#xor-where-a-straight-line-fails)

<a id="works-cited"></a>
# Works cited

Original source checks date to October 2, 2026 unless an entry gives another date. The December 26 revision adds U01 onward. Earlier wheel and API references document first-edition choices. For edition 2 use `companion/requirements.txt` and [Set up a workspace you can trust](#your-computer-and-the-training-workspace), tested with Python 3.14 and PyTorch 2.15.0. Repository branches can change.

## Foundation

<a id="source-f01"></a>
- **F01.** PyTorch contributors. Autograd mechanics. Official reference on reverse automatic differentiation and computation graphs. https://docs.pytorch.org/docs/stable/notes/autograd.html

<a id="source-f02"></a>
- **F02.** PyTorch contributors. AdamW reference, PyTorch 2.8. Parameter meanings and update algorithm. https://docs.pytorch.org/docs/2.8/generated/torch.optim.AdamW.html

<a id="source-f03"></a>
- **F03.** Vaswani, A. and colleagues. Attention Is All You Need. 2017. The original Transformer architecture paper. https://arxiv.org/abs/1706.03762

<a id="source-f04"></a>
- **F04.** Hugging Face. Model training anatomy, Transformers 4.48.0. A documented example of mixed-precision training-state accounting, not a universal bytes-per-parameter law. https://huggingface.co/docs/transformers/v4.48.0/model_memory_anatomy

<a id="source-f05"></a>
- **F05.** PyTorch contributors. torch.utils.checkpoint. Activation checkpointing and recomputation behavior. https://docs.pytorch.org/docs/stable/checkpoint.html

<a id="source-f06"></a>
- **F06.** PyTorch contributors. torch.cuda.max_memory_allocated. Peak tensor-allocation measurement. https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html

<a id="source-f07"></a>
- **F07.** PyTorch contributors. CUDA semantics. Allocated versus reserved memory and the limits of empty_cache. https://docs.pytorch.org/docs/stable/notes/cuda.html

<a id="source-f08"></a>
- **F08.** Hoffmann, J. and colleagues. Training Compute-Optimal Large Language Models. 2022. Empirical scaling of parameters and data under compute budgets; not a universal prescription for every domain. https://arxiv.org/abs/2203.15556

<a id="source-f09"></a>
- **F09.** scikit-learn developers. Common pitfalls and recommended practices. Train/test separation and preprocessing leakage. https://scikit-learn.org/1.9/common_pitfalls.html

<a id="source-f10"></a>
- **F10.** PyTorch Foundation. PyTorch 2.8 Release Blog. 6 August 2025. First-edition tiny-transformer reference pin. https://pytorch.org/blog/pytorch-2-8/

<a id="source-f11"></a>
- **F11.** PyTorch contributors. scaled_dot_product_attention, PyTorch 2.8. Causal masking, dropout behavior, and supported attention implementations. https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html

<a id="source-f12"></a>
- **F12.** PyTorch contributors. Automatic Mixed Precision examples. Gradient scaling, clipping order, and accumulation. https://docs.pytorch.org/docs/stable/notes/amp_examples.html

<a id="source-f13"></a>
- **F13.** PyTorch contributors. CrossEntropyLoss. Logit targets, reduction, and ignore_index. https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

<a id="source-f14"></a>
- **F14.** PyTorch contributors. Reproducibility. Seeds, deterministic operations, and cross-platform limitations. https://docs.pytorch.org/docs/stable/notes/randomness.html

<a id="source-f15"></a>
- **F15.** First-edition wheels. PyTorch Foundation. Previous PyTorch Versions. Official wheel commands for CPU and CUDA variants, including torch 2.8.0 with torchvision 0.23.0 and torch 2.7.1 with torchvision 0.22.1. https://pytorch.org/get-started/previous-versions/

## Tiny Ml Embedding

<a id="source-m01"></a>
- **M01.** scikit-learn 1.8, [Common pitfalls and recommended practices](https://scikit-learn.org/1.8/common_pitfalls.html). Supports training-only preprocessing, pipelines, and consistent inference transformations

<a id="source-m02"></a>
- **M02.** scikit-learn 1.8, [Probability calibration](https://scikit-learn.org/1.8/modules/calibration.html). Supports reliability interpretation, independent calibration data, `FrozenEstimator`, sigmoid calibration, and limitations of Brier/log-loss interpretation

<a id="source-m03"></a>
- **M03.** scikit-learn 1.8, [HistGradientBoostingClassifier](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html), and [LogisticRegression](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html). Exact estimator controls for the CPU classification example

<a id="source-m04"></a>
- **M04.** scikit-learn 1.8, [HistGradientBoostingRegressor](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html). Exact tree-regression controls

<a id="source-m05"></a>
- **M05.** PyTorch 2.8, [BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.BCEWithLogitsLoss.html) and [CrossEntropyLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html). Logit/target conventions and stable loss APIs; the teaching Dice term is implemented explicitly in the accompanying script

<a id="source-m06"></a>
- **M06.** torchvision 0.23, [MobileNetV3-Small](https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.mobilenet_v3_small.html). Explicit weight enum and associated transforms

<a id="source-m07"></a>
- **M07.** Ronneberger, Fischer, and Brox, [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015. Encoder-decoder/skip-connection source; the supplied tiny network is a pedagogical variation, not a reproduction claim

<a id="source-m08"></a>
- **M08.** Cheng et al., [Boundary IoU: Improving Object-Centric Image Segmentation Evaluation](https://arxiv.org/abs/2103.16562), 2021; [original CVPR paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf). Motivation for evaluating boundaries separately from region overlap. The included boundary F1 is a different, explicitly specified metric

<a id="source-m09"></a>
- **M09.** OpenCV, [Structural Analysis and Shape Descriptors](https://docs.opencv.org/4.5.5/d3/dc0/group__imgproc__shape.html). `findContours`, hierarchy/retrieval modes, and polygon-approximation semantics. This older versioned reference documents the classic API used by the optional contour recipe

<a id="source-m10"></a>
- **M10.** PyTorch, [TorchVision Object Detection Finetuning Tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial). Dataset contract, box/instance masks, label conventions, and pretrained Mask R-CNN fine-tuning. The tutorial states torchvision >=0.16 for its current variant; follow the pinned 0.23 API when combining with this book

<a id="source-m11"></a>
- **M11.** torchvision [BSD-3-Clause source license](https://github.com/pytorch/vision/blob/main/LICENSE) and [README's separate dataset/model-weight licensing warnings](https://github.com/pytorch/vision/blob/main/README.md). Permissive code does not settle training-data or pretrained-weight rights

<a id="source-m12"></a>
- **M12.** PyTorch 2.8, [Automatic Mixed Precision](https://docs.pytorch.org/docs/2.8/amp.html). `torch.autocast`, `torch.amp.GradScaler`, and deprecation of old AMP namespaces

<a id="source-m14"></a>
- **M14.** Sentence Transformers v5.1.1, [MultipleNegativesRankingLoss source](https://raw.githubusercontent.com/huggingface/sentence-transformers/v5.1.1/sentence_transformers/losses/MultipleNegativesRankingLoss.py). Exact `model`, `scale`, similarity, and forward-call behavior used in the example

<a id="source-m15"></a>
- **M15.** Sentence Transformers, [Samplers](https://www.sbert.net/docs/package_reference/sentence_transformer/sampler.html). Duplicate-avoidance rationale; the book's direct loop performs its own one-document-per-batch grouping

<a id="source-m16"></a>
- **M16.** Gao et al., [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983), 2021, and [Sentence Transformers loss reference](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html). Gradient-cache tradeoffs and cached contrastive options; no claim that all memory costs vanish

<a id="source-m17"></a>
- **M17.** Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a), 2021; [arXiv version](https://arxiv.org/abs/2103.00020). Primary CLIP dual-encoder/multimodal contrastive example; no claim to reproduce its large-scale pretraining on one GPU

<a id="source-m18"></a>
- **M18.** Sentence Transformers, [Evaluation reference](https://sbert.net/docs/package_reference/sentence_transformer/evaluation.html). Information-retrieval evaluator terminology and supported metrics; this book includes a small independent exact-search metric implementation

<a id="source-m19"></a>
- **M19.** PyTorch, [ExecuTorch project](https://pytorch.org/projects/executorch/) and [How ExecuTorch works](https://docs.pytorch.org/executorch/stable/intro-how-it-works). Export, optimization, and target-runtime deployment workflow; no tested mobile artifact is supplied

<a id="source-m20"></a>
- **M20.** scikit-learn, [Cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html). Group-aware and time-aware evaluation principles; this source was the stable guide at verification, while the executed estimator version is 1.8.0

<a id="source-m21"></a>
- **M21.** First-edition compatibility. torchvision, [official compatibility table](https://github.com/pytorch/vision/blob/main/README.md). PyTorch 2.8 pairs with torchvision 0.23 and supports Python 3.9-3.13 according to the published table

<a id="source-m22"></a>
- **M22.** Reimers and Gurevych, [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084), 2019. Primary background reading on independently encoded sentence representations

<a id="source-m23"></a>
- **M23.** Schroff, Kalenichenko, and Philbin, [FaceNet: A Unified Embedding for Face Recognition and Clustering](https://arxiv.org/abs/1503.03832), 2015. Primary triplet-learning background; the book discusses the objective, not a biometric deployment recommendation

<a id="source-m24"></a>
- **M24.** scikit-learn, [Model persistence](https://scikit-learn.org/stable/model_persistence.html). Security and compatibility cautions for pickle-derived model artifacts

<a id="source-m25"></a>
- **M25.** torchvision 0.23, [Faster R-CNN MobileNetV3-Large 320 FPN](https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn.html). Official architecture/weight interface; use a custom target dataset and review its rights separately

<a id="source-m26"></a>
- **M26.** Sentence Transformers, [v5.1.1 release](https://github.com/huggingface/sentence-transformers/releases/tag/v5.1.1). The named version exists; this is an API target, not a tested environment lock

<a id="source-m28"></a>
- **M28.** torchvision v0.23.0, [official detection training process and reference scripts](https://github.com/pytorch/vision/tree/v0.23.0/references/detection). Published scripts, losses/evaluation support, and documented original training commands. Many original commands use eight GPUs; they are process references, not recipes promised to fit one 24 GB GPU unchanged

<a id="source-m29"></a>
- **M29.** Sentence Transformers, [official embedding training examples](https://github.com/huggingface/sentence-transformers/tree/main/examples/sentence_transformer/training). Public examples for retrieval, similarity, triplet, and other supervision styles; main-branch code can differ from the pinned v5.1.1 direct-loop recipe

## Current Embedding

<a id="source-m30"></a>
- **M30.** Qwen, [Qwen3-Embedding-0.6B official model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). Public/non-gated at verification, Apache-2.0 metadata, 0.6B family label, 1024-dimensional output, 32K stated context, minimum library requirements, and recommended query-only instructions. No leaderboard claim is used as an application-quality guarantee

<a id="source-m31"></a>
- **M31.** Qwen, [pinned pooling configuration](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/raw/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/1_Pooling/config.json) and [released module graph](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/main/modules.json). Last-token pooling, no mean pooling, 1024 features, and normalization module. [Sentence Transformers 5.1.1 Pooling implementation](https://raw.githubusercontent.com/huggingface/sentence-transformers/v5.1.1/sentence_transformers/models/Pooling.py) shows last non-padding-token selection

<a id="source-m32"></a>
- **M32.** Qwen, [official prompt configuration](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/raw/main/config_sentence_transformers.json), [pinned tokenizer configuration](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/raw/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/tokenizer_config.json), and [model repository file history](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/main). Query instruction/document empty-prefix distinction and native tokenizer artifacts; the lab supplies its own domain instruction in the documented format consistently across all paths

<a id="source-m33"></a>
- **M33.** Qwen, [official architecture configuration](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/raw/main/config.json) and [Transformers 4.57.1 Qwen3 implementation](https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py). Shape-based parameter calculation and Qwen3 backbone configuration. Derived count is 595,776,512 for this backbone, not a claim of author-executed loading; the program reports the actual loaded count

<a id="source-m34"></a>
- **M34.** First-edition implementation. [SentenceTransformer v5.1.1 implementation](https://raw.githubusercontent.com/huggingface/sentence-transformers/v5.1.1/sentence_transformers/SentenceTransformer.py), [MultipleNegativesRankingLoss v5.1.1 implementation](https://raw.githubusercontent.com/huggingface/sentence-transformers/v5.1.1/sentence_transformers/losses/MultipleNegativesRankingLoss.py), [Qwen3 v4.57.1 implementation](https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py), and [PyTorch 2.8 AMP API](https://docs.pytorch.org/docs/2.8/amp.html). Source-reviewed loader/tokenizer/forward/loss, SDPA-compatible model, and autocast APIs. This is not an empirically tested dependency lock

<a id="source-m35"></a>
- **M35.** First-edition installation. PyTorch, [official previous-version installation commands, v2.8.0](https://pytorch.org/get-started/previous-versions/#v280). CPU/CUDA 12.8 wheel indexes and matching pinned release. Hardware/driver compatibility must still be established locally

<a id="source-m36"></a>
- **M36.** Qwen, [verified immutable model revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/commit/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) and [repository files/sizes](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/main). Source identity and approximate BF16-weight download size

<a id="source-m37"></a>
- **M37.** Qwen, [official Qwen3 Embedding repository](https://github.com/QwenLM/Qwen3-Embedding) and [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176). Current public model/process and original research references. The lab is a small full-fine-tuning example, not a reproduction of Qwen's original large-scale training

## Llm Training

<a id="source-l01"></a>
- **L01.** Transformers chat templates. URL: https://huggingface.co/docs/transformers/chat_templating Inspected: Current documentation; role serialization, apply_chat_template, training/inference generation-prompt and duplicate-special-token cautions

<a id="source-l02"></a>
- **L02.** Qwen3-0.6B official model card. URL: https://huggingface.co/Qwen/Qwen3-0.6B Inspected: Model Overview; Quickstart; thinking/non-thinking mode; Apache-2.0. Card says 0.6B, 28 layers, 16 Q/8 KV heads and 32,768 context. No quality benchmark copied

<a id="source-l03"></a>
- **L03.** Qwen3-0.6B official Hub metadata. URL: https://huggingface.co/api/models/Qwen/Qwen3-0.6B Inspected: Inspected sha c1899de289a04d12100db370d81485cdf75e47ca, tokenizer template, 751,632,384 serialized BF16 entries. This is not a unique trainable-parameter count

<a id="source-l04"></a>
- **L04.** Transformers Trainer tagged implementation. URL: https://raw.githubusercontent.com/huggingface/transformers/v5.18.0/src/transformers/trainer.py Inspected: v5.18.0; constructor processing_class and optimizer_cls_and_kwargs; causal-LM shifted target counting; quantized model placement; loss-only evaluation design

<a id="source-l05"></a>
- **L05.** TRL supervised fine tuning trainer. URL: https://huggingface.co/docs/trl/v1.14.1/sft_trainer Inspected: v1.14.1; expected dataset formats; completion/assistant masks; training templates; tool columns; default chunked_nll. Used for API review, not a copied runnable benchmark

<a id="source-l06"></a>
- **L06.** TRL SFTConfig tagged implementation. URL: https://raw.githubusercontent.com/huggingface/trl/v1.14.1/trl/trainer/sft_config.py Inspected: v1.14.1; max_length, assistant_only_loss, completion_only_loss, padding/packing fields and loss_type

<a id="source-l07"></a>
- **L07.** Transformers releases. URL: https://github.com/huggingface/transformers/releases Inspected: Observed v5.18.0 release; tagged source inspected separately. Release existence does not prove installed compatibility

<a id="source-l08"></a>
- **L08.** Accelerate releases. URL: https://github.com/huggingface/accelerate/releases Inspected: Observed v1.15.0 release and release notes; used only to identify review pin

<a id="source-l09"></a>
- **L09.** PEFT releases. URL: https://github.com/huggingface/peft/releases Inspected: Observed v0.21.2 release, including Transformers 5.18 compatibility fix described for encoder-decoder models

<a id="source-l10"></a>
- **L10.** bitsandbytes releases. URL: https://github.com/bitsandbytes-foundation/bitsandbytes/releases Inspected: Observed stable 0.50.2, distinguished from continuous prerelease wheel

<a id="source-l11"></a>
- **L11.** TRL releases. URL: https://github.com/huggingface/trl/releases Inspected: Observed v1.14.1; reviewed tagged implementation and metadata rather than relying on latest docs alone

<a id="source-l12"></a>
- **L12.** Datasets releases. URL: https://github.com/huggingface/datasets/releases Inspected: Observed 5.0.1 release; optional TRL environment pin

<a id="source-l13"></a>
- **L13.** Official previous PyTorch versions. URL: https://pytorch.org/get-started/previous-versions/ Inspected: Inspected v2.12.1 CUDA 12.6 wheel command; this is a chosen reproducible release, not a claim that it is newest. No installation performed

<a id="source-l14"></a>
- **L14.** Hu et al LoRA. URL: https://arxiv.org/html/2106.09685v2 Inspected: arXiv v2, 2021; low-rank reparameterization and frozen pretrained weights. Matrix example in book calculated independently

<a id="source-l15"></a>
- **L15.** PEFT LoRA API reference. URL: https://huggingface.co/docs/peft/v0.21.0/package_reference/lora Inspected: Official docs resolved to v0.21.0; LoraConfig rank, alpha, target_modules, all-linear behavior. Code pins patch release 0.21.2

<a id="source-l16"></a>
- **L16.** PyTorch AdamW API. URL: https://docs.pytorch.org/docs/2.12/generated/torch.optim.AdamW.html Inspected: PyTorch 2.12; moment updates, optimizer options and foreach memory caveat. Book memory rows state their own precision assumptions

<a id="source-l17"></a>
- **L17.** PyTorch automatic mixed precision. URL: https://docs.pytorch.org/docs/2.12/amp.html Inspected: PyTorch 2.12; autocast changes selected compute precision, distinct from stored parameter dtype

<a id="source-l18"></a>
- **L18.** Dettmers et al QLoRA. URL: https://arxiv.org/html/2305.14314v1 Inspected: arXiv v1, 2023; frozen four-bit base, NF4, double quantization and paged optimizers. No paper hardware result represented as a local measurement

<a id="source-l19"></a>
- **L19.** PEFT quantization guide. URL: https://huggingface.co/docs/peft/v0.21.0/developer_guides/quantization Inspected: v0.21.0; BitsAndBytesConfig preparation and prepare_model_for_kbit_training before attaching adapters

<a id="source-l20"></a>
- **L20.** Transformers bitsandbytes integration. URL: https://huggingface.co/docs/transformers/quantization/bitsandbytes Inspected: Current official docs; NF4, compute dtype, double quantization, extra-parameter training restriction and memory footprint

<a id="source-l21"></a>
- **L21.** Lewis et al Retrieval Augmented Generation. URL: https://arxiv.org/abs/2005.11401 Inspected: Abstract and publication metadata; parametric generation combined with non-parametric retrieval memory

<a id="source-l22"></a>
- **L22.** Gururangan et al Do not Stop Pretraining. URL: https://arxiv.org/abs/2004.10964 Inspected: Abstract and publication metadata; domain/task adaptation in studied settings. Not treated as a universal modern-decoder guarantee

<a id="source-l23"></a>
- **L23.** Meng et al Locating and Editing Factual Associations in GPT. URL: https://arxiv.org/abs/2202.05262 Inspected: Abstract and metadata; ROME factual-association editing scope. No unsupported empirical locality rate used

<a id="source-l24"></a>
- **L24.** Meng et al Mass Editing Memory in a Transformer. URL: https://arxiv.org/abs/2210.07229 Inspected: Abstract and metadata; MEMIT many-edit research scope. Engineering cautions in book are recommendations, not claimed study results

<a id="source-l25"></a>
- **L25.** Transformers tool use templates. URL: https://huggingface.co/docs/transformers/chat_extras Inspected: Current official docs; structured schemas, tool_calls and tool-role observations, model-specific serialization

<a id="source-l26"></a>
- **L26.** TRL dataset formats and types. URL: https://huggingface.co/docs/trl/dataset_formats Inspected: Current official docs; conversational, preference and tool-calling structures. Local fixtures are original fictional data

<a id="source-l27"></a>
- **L27.** Berkeley Function Calling Leaderboard. URL: https://gorilla.cs.berkeley.edu/leaderboard.html Inspected: Inspected V4 methodology links; snapshot says models evaluated at f7cf735 and bfcl-eval==2025.12.17. No leaderboard number reported as an author measurement

<a id="source-l28"></a>
- **L28.** BFCL multi-turn methodology. URL: https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html Inspected: Official BFCL-v3 multi-turn/multi-step description; used to motivate separation of call syntax and interaction outcomes

<a id="source-l29"></a>
- **L29.** Rafailov et al Direct Preference Optimization. URL: https://arxiv.org/abs/2305.18290 Inspected: arXiv v3 metadata and abstract; reference-relative pairwise objective checked against TRL math in L30

<a id="source-l30"></a>
- **L30.** TRL DPO trainer. URL: https://huggingface.co/docs/trl/v1.14.1/dpo_trainer Inspected: v1.14.1; prompt/chosen/rejected records, equation, reference model and precomputed reference log probabilities

<a id="source-l31"></a>
- **L31.** Hinton et al Distilling the Knowledge in a Neural Network. URL: https://arxiv.org/abs/1503.02531 Inspected: Abstract and metadata; teacher distributions and distillation origin. Temperature explanation is standard derivation, not a reproduced result

<a id="source-l32"></a>
- **L32.** Kim and Rush Sequence Level Knowledge Distillation. URL: https://arxiv.org/abs/1606.07947 Inspected: Abstract and metadata; sequence-level teacher targets distinguished from logit matching

<a id="source-l33"></a>
- **L33.** TRL Distillation Trainer. URL: https://huggingface.co/docs/trl/distillation_trainer Inspected: Current official docs; DistillationTrainer and on/off-policy modes. No untested trainer code presented as a measured run

<a id="source-l34"></a>
- **L34.** Qwen3-0.6B official config. URL: https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json Inspected: Inspected config at main, last config change shown 167b810; head_dim=128, hidden=1024, intermediate=3072, 28 layers, vocab=151936, tied embeddings. Full model pinned via L03

<a id="source-l35"></a>
- **L35.** Qwen3-1.7B official model card. URL: https://huggingface.co/Qwen/Qwen3-1.7B Inspected: Model Overview and license; nominal 1.7B, 28 layers, 16 Q/8 KV GQA heads and 32,768 published context

<a id="source-l36"></a>
- **L36.** Qwen3.5-0.8B official model card. URL: https://huggingface.co/Qwen/Qwen3.5-0.8B Inspected: Model Overview; LM parameters separate from vision encoder, 24 layers, DeltaNet/gated attention layout, padded vocabulary 248320; Apache-2.0

<a id="source-l37"></a>
- **L37.** Qwen3.5-2B official model card. URL: https://huggingface.co/Qwen/Qwen3.5-2B Inspected: Model Overview; 2B LM label, vision encoder, 24 layers, hybrid layout. No benchmark transferred to local hardware

<a id="source-l38"></a>
- **L38.** Google Gemma 3 270M release article. URL: https://developers.googleblog.com/introducing-gemma-3-270m/ Inspected: Core capabilities; 270M total, 170M embedding/100M transformer parameters and task-specific intent. Phone-energy result deliberately not generalized

<a id="source-l39"></a>
- **L39.** Gemma 3 1B instruction model card. URL: https://huggingface.co/google/gemma-3-1b-it Inspected: Model Information, access conditions, context, license label. Family-level multimodal text not applied indiscriminately to 1B

<a id="source-l40"></a>
- **L40.** Transformers Gemma 3 documentation. URL: https://huggingface.co/docs/transformers/model_doc/gemma3 Inspected: Architecture and text-model class documentation; small text-only path distinguished from larger vision-language models

<a id="source-l41"></a>
- **L41.** Granite 4.0 350M official model card. URL: https://huggingface.co/ibm-granite/granite-4.0-350m Inspected: Model Architecture table; dense baseline, 28 attention layers, GQA, 350M; Apache-2.0. Card metadata tag is not used as architecture authority

<a id="source-l42"></a>
- **L42.** Granite 4.0 H 350M official model card. URL: https://huggingface.co/ibm-granite/granite-4.0-h-350m Inspected: Model Architecture; 340M total hybrid, attention and Mamba2. No claim of a tested CUDA kernel path

<a id="source-l43"></a>
- **L43.** Granite 4.0 1B official model card. URL: https://huggingface.co/ibm-granite/granite-4.0-1b Inspected: Architecture table gives 1.6B dense and 1.5B hybrid, despite shortened names. Used to flag strict parameter ceilings

<a id="source-l44"></a>
- **L44.** Granite 3.3 2B instruction model card. URL: https://huggingface.co/ibm-granite/granite-3.3-2b-instruct Inspected: Model Summary, Apache-2.0 and intended domain/tool/RAG use. Not described as latest Granite

<a id="source-l45"></a>
- **L45.** Granite 3.3 2B official config. URL: https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/blob/main/config.json Inspected: Inspected 40 layers, hidden=2048, intermediate=8192, Q=32/KV=8, vocab=49159 and tied embeddings

<a id="source-l46"></a>
- **L46.** SmolLM2 360M instruction model card. URL: https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct Inspected: Official model card and training-resource links; small checkpoint candidate

<a id="source-l47"></a>
- **L47.** Meta Llama 3.2 1B instruction model card. URL: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct Inspected: Model information, GQA and license label. License/gating require checkpoint-specific review; no claim of downloaded gated weights

<a id="source-l48"></a>
- **L48.** Granite 4.2 3B official model card. URL: https://huggingface.co/ibm-granite/granite-4.2-3b Inspected: Model Summary/Design; August 25 2026, dense reasoning model and nominal 3B. Exact total cap not asserted

<a id="source-l49"></a>
- **L49.** SmolLM3 3B official model card. URL: https://huggingface.co/HuggingFaceTB/SmolLM3-3B Inspected: Training/software/hardware sections; 11T pretraining tokens and 384 H100. Used as published process scale, not practical full-training project

<a id="source-l50"></a>
- **L50.** Qwen3 30B A3B official model card. URL: https://huggingface.co/Qwen/Qwen3-30B-A3B Inspected: Model Overview; 30.5B total, 3.3B activated, 128 experts, 8 activated. Excluded from practical scope

<a id="source-l51"></a>
- **L51.** Gemma 4 E2B instruction model card. URL: https://huggingface.co/google/gemma-4-E2B-it Inspected: Dense-model table and license; 2.3B effective, 5.1B with embeddings, per-layer embeddings, Apache-2.0. Excluded from strict total scope

<a id="source-l52"></a>
- **L52.** SmolLM published fine-tuning script. URL: https://raw.githubusercontent.com/huggingface/smollm/main/text/finetuning/train.py Inspected: Main as inspected; args/defaults and SFTConfig call. Verified max_seq_length, default push_to_hub=True and report_to=wandb. No immutable repository SHA was resolved; do not label this source pinned

<a id="source-l53"></a>
- **L53.** SmolLM public pretraining process. URL: https://github.com/huggingface/smollm/blob/main/text/pretraining/README.md Inspected: Main as inspected; launch example, intra-document masks, configuration paragraph, 2.36M global-token batch, 384 H100 for 24 days. Linked logs not re-run

<a id="source-l54"></a>
- **L54.** Hoffmann et al Training Compute Optimal Large Language Models. URL: https://arxiv.org/html/2203.15556v1 Inspected: arXiv v1; section 3 and efficient-frontier 6ND approximation, tables/context. Book 1B/20B-token/50TFLOP example is explicitly hypothetical

<a id="source-l55"></a>
- **L55.** LFM2 350M official model card. URL: https://huggingface.co/LiquidAI/LFM2-350M Inspected: Model details table with exact counts; hybrid blocks, custom license, tool format, link to newer LFM2.5-350M

<a id="source-l56"></a>
- **L56.** LFM2.5 350M official model card. URL: https://huggingface.co/LiquidAI/LFM2.5-350M Inspected: Model Details, Tool Use, Fine-Tuning, exported formats; 16 blocks, 32K context, vocab=65536, custom LFM1.0 label. Vendor speed claims not reused as local measurements

<a id="source-l57"></a>
- **L57.** Liquid official TRL fine-tuning guide. URL: https://docs.liquid.ai/lfm/fine-tuning/trl Inspected: LoRA Fine-Tuning and full-update examples; attention projections explicitly targeted; inspected old tokenizer keyword and minimum-version install string. Current API correction comes from L05

<a id="source-l58"></a>
- **L58.** Transformers LFM2 model documentation. URL: https://huggingface.co/docs/transformers/model_doc/lfm2 Inspected: Native Lfm2ForCausalLM with input_ids, labels, attention_mask and cache arguments; proves supported model interface, not all-backend training success

<a id="source-l59"></a>
- **L59.** Liquid official llama.cpp deployment guide. URL: https://docs.liquid.ai/deployment/on-device/llama-cpp Inspected: GGUF downloading, CPU-first execution, CLI/server and GPU-offload distinctions; model-specific existing export route, not proof of arbitrary adapter conversion

<a id="source-l60"></a>
- **L60.** LFM2 technical report. URL: https://arxiv.org/abs/2511.23404 Inspected: arXiv v1 abstract/metadata; hybrid gated-short-convolution/GQA design and hardware-in-the-loop search. No claimed reproduction of reported CPU gains

## Jev Architecture

<a id="source-j01"></a>
- **J01.** TypeSafe's announcement. https://typesafe.ai/blog/introducing-system-one-models-and-jev

<a id="source-j02"></a>
- **J02.** official API. https://docs.typesafe.ai/api

<a id="source-j03"></a>
- **J03.** Kev. https://github.com/jaredpalmer/kev

<a id="source-j04"></a>
- **J04.** architecture hypothesis and its caveats. https://archerhume.com/posts/jevs-architecture-unmasked

<a id="source-j05"></a>
- **J05.** CLM. https://github.com/Contrastive-LM/CLM

<a id="source-j06"></a>
- **J06.** Official configuration. https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json

<a id="source-j07"></a>
- **J07.** RoFormer paper. https://arxiv.org/abs/2104.09864

<a id="source-j08"></a>
- **J08.** Transformer paper. https://arxiv.org/abs/1706.03762

<a id="source-j09"></a>
- **J09.** GQA paper. https://arxiv.org/abs/2305.13245

<a id="source-j10"></a>
- **J10.** Official implementation. https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py

<a id="source-j11"></a>
- **J11.** GLU variants paper. https://arxiv.org/abs/2002.05202

<a id="source-j12"></a>
- **J12.** RMSNorm paper. https://arxiv.org/abs/1910.07467

<a id="source-j13"></a>
- **J13.** Kev model source. https://github.com/jaredpalmer/kev/blob/main/kev/model.py

<a id="source-j14"></a>
- **J14.** Official Qwen3.5 configuration. https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/main/config.json

<a id="source-j15"></a>
- **J15.** Kev parity tests. https://github.com/jaredpalmer/kev/blob/main/tests/test_model.py

<a id="source-j16"></a>
- **J16.** KV-cache explanation. https://huggingface.co/docs/transformers/main/en/llm_tutorial_optimization

<a id="source-j17"></a>
- **J17.** Temperature-scaling paper. https://arxiv.org/abs/1706.04599

<a id="source-j18"></a>
- **J18.** CLM head implementation. https://github.com/Contrastive-LM/CLM/blob/main/src/clm/heads.py

<a id="source-j19"></a>
- **J19.** CLM scoring and cache implementation. https://github.com/Contrastive-LM/CLM/blob/main/src/clm/engine.py

<a id="source-j20"></a>
- **J20.** Contrastive predictive coding and InfoNCE. https://arxiv.org/abs/1807.03748

<a id="source-j21"></a>
- **J21.** CLM training implementation. https://github.com/Contrastive-LM/CLM/blob/main/train/finetune.py

<a id="source-j22"></a>
- **J22.** Granite 4.2-3B model card. https://huggingface.co/ibm-granite/granite-4.2-3b

<a id="source-j23"></a>
- **J23.** Kev-0.8B model card. https://huggingface.co/jaredpalmer/kev-0.8b

<a id="source-j24"></a>
- **J24.** Laya official model card. https://huggingface.co/convaiinnovations/laya

<a id="source-j25"></a>
- **J25.** Laya original repository. https://github.com/NandhaKishorM/laya

<a id="source-j26"></a>
- **J26.** Laya shipped model implementation. https://huggingface.co/convaiinnovations/laya/blob/main/rl_common.py

<a id="source-j27"></a>
- **J27.** Laya shipped configuration. https://huggingface.co/convaiinnovations/laya/blob/main/rl_agent_config.json

<a id="source-j28"></a>
- **J28.** Laya single-process MPS trainer. https://github.com/NandhaKishorM/laya/blob/main/notebooks/laya_finetune_typed_decisions_mps.py

<a id="source-j29"></a>
- **J29.** Laya Kaggle 2xT4 notebook. https://github.com/NandhaKishorM/laya/blob/main/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb

<a id="source-j30"></a>
- **J30.** Laya measured browser-agent adaptation. https://github.com/NandhaKishorM/laya/blob/main/docs/finetune_browser_agent.md

<a id="source-j31"></a>
- **J31.** ModernBERT paper. https://arxiv.org/abs/2412.13663

<a id="source-j32"></a>
- **J32.** ModernBERT-large configuration. https://huggingface.co/answerdotai/ModernBERT-large/blob/main/config.json

<a id="source-j33"></a>
- **J33.** Ten Levels of Jev original repository. https://github.com/disler/ten-levels-of-jev

<a id="source-j34"></a>
- **J34.** Ten Levels provider client. https://github.com/disler/ten-levels-of-jev/blob/main/apps/ten-levels/src/core/client.ts

<a id="source-j35"></a>
- **J35.** Ten Levels confidence thresholds. https://github.com/disler/ten-levels-of-jev/blob/main/apps/ten-levels/src/levels/level04/confidence.ts

<a id="source-j36"></a>
- **J36.** Ten Levels application README. https://github.com/disler/ten-levels-of-jev/blob/main/apps/ten-levels/README.md

<a id="source-j37"></a>
- **J37.** Ten Levels of Jev video. https://www.youtube.com/watch?v=_U-O5lYhJ7Q

<a id="source-j38"></a>
- **J38.** Karpathy: build GPT in code. https://www.youtube.com/watch?v=kCc8FmEb1nY

<a id="source-j39"></a>
- **J39.** nanoGPT source (historical, now deprecated). https://github.com/karpathy/nanoGPT

## Diffusion Training

<a id="source-d01"></a>
- **D01.** Ho, Jain and Abbeel, Denoising Diffusion Probabilistic Models (2020). https://arxiv.org/abs/2006.11239  -  foundational Gaussian forward corruption, noise-prediction training and reverse generation. Used for the short objective explanation; our waveform code is an original teaching implementation, not a reproduction of their benchmark results.

<a id="source-d02"></a>
- **D02.** Song et al., Score-Based Generative Modeling through Stochastic Differential Equations (2020/2021). https://arxiv.org/abs/2011.13456  -  score interpretation and reverse SDE/probability-flow viewpoint. No paper benchmark is presented as a result of our scripts.

<a id="source-d03"></a>
- **D03.** Lipman et al., Flow Matching for Generative Modeling (2022/2023). https://arxiv.org/abs/2210.02747  -  vector-field regression along probability paths; distinguishes flow matching from a particular epsilon-prediction recipe.

<a id="source-d04"></a>
- **D04.** Ho and Salimans, Classifier-Free Diffusion Guidance (2022). https://arxiv.org/abs/2207.12598  -  conditional/unconditional predictions and inference-time quality/diversity trade-off. The chapter clearly states its guidance-scale convention.

<a id="source-d05"></a>
- **D05.** Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models (2021/2022). https://arxiv.org/abs/2112.10752  -  separates an autoencoder representation from conditional latent diffusion.

<a id="source-d06"></a>
- **D06.** Peebles and Xie, Scalable Diffusion Models with Transformers (2022/2023). https://arxiv.org/abs/2212.09748  -  transformer backbone on latent patches; architecture is distinct from output target.

<a id="source-d07"></a>
- **D07.** Ruiz et al., DreamBooth (2022). https://arxiv.org/abs/2208.12242  -  subject-driven personalization and class-specific prior preservation; not an alternative mathematical definition of LoRA.

<a id="source-d17"></a>
- **D17.** Nichol and Dhariwal, Improved Denoising Diffusion Probabilistic Models (2021). https://arxiv.org/abs/2102.09672  -  source for the cosine cumulative-noise schedule idea. The supplied code fixes s=0.008 and clips beta at 0.999; it does not implement every improvement in the paper.

<a id="source-d18"></a>
- **D18.** Kong et al., DiffWave: A Versatile Diffusion Model for Audio Synthesis (2020/2021). https://arxiv.org/abs/2009.09761  -  waveform diffusion and conditional/unconditional audio synthesis. Our U-Net architecture is explicitly not described as DiffWave.

<a id="source-d08"></a>
- **D08.** Hugging Face Diffusers, LoRA training guide. https://huggingface.co/docs/diffusers/training/lora  -  general parameter-efficient adaptation integration. The current project follows the Sana-specific code below, not this page's legacy SD1.5 command.

<a id="source-d16"></a>
- **D16.** Hugging Face Datasets v3.6.0, Create an image dataset. https://huggingface.co/docs/datasets/v3.6.0/en/image_dataset  -  imagefolder and JSONL metadata relationship. Our extra `group` field and split discipline are deliberate project design, not a feature that automatically prevents leakage in the upstream trainer.

<a id="source-d19"></a>
- **D19.** Stable Audio Open 1.0 official card. https://huggingface.co/stabilityai/stable-audio-open-1.0  -  47-second, 44.1 kHz stereo limit; autoencoder, T5 and latent DiT components; library usage. Research paper: https://arxiv.org/abs/2407.14358 . These are model characteristics, not a reproduced 24 GB fine-tuning result.

<a id="source-d20"></a>
- **D20.** Stable Audio Open Small official card. https://huggingface.co/stabilityai/stable-audio-open-small  -  11-second, 44.1 kHz stereo model and distilled inference recipe. Related paper: https://arxiv.org/abs/2505.08175 . The book does not invent a generic LoRA training flag for this checkpoint.

<a id="source-d21"></a>
- **D21.** Stability AI stable-audio-tools official repository. https://github.com/Stability-AI/stable-audio-tools  -  separate model/dataset configuration and training machinery. Current README: https://raw.githubusercontent.com/Stability-AI/stable-audio-tools/main/README.md . Presence of general training code is not a validated memory estimate or proof of a particular distilled model's adapter support.

<a id="source-d22"></a>
- **D22.** Stability AI Stable Audio 3 official repository. https://github.com/Stability-AI/stable-audio-3  -  model variants, fine-tuning support and published inference performance. README inspected: https://raw.githubusercontent.com/Stability-AI/stable-audio-3/main/README.md . The VRAM table labels H200 inference with unchunked decoding; it is not a consumer-GPU training table. Technical report: https://arxiv.org/abs/2605.17991 .

<a id="source-d23"></a>
- **D23.** Stable Audio 3 official LoRA guide. https://github.com/Stability-AI/stable-audio-3/blob/main/docs/workflows/lora.md  -  confirms adapter workflow. Approximate memory table and a separate reduced-memory example are insufficiently uniform to treat as reproduced peak training measurements. No quoted training throughput is claimed.

<a id="source-d24"></a>
- **D24.** Stable Audio 3 actual training script. https://github.com/Stability-AI/stable-audio-3/blob/main/scripts/train_lora.py  -  inspected parser and training code, including base-model-only loading; raw audio plus `.txt` metadata; duration, rank, batch, local CSV logging; and demo sample-size handling. `--save_dir` is the actual parser name at the inspected source; do not blindly copy prose mentioning `--output_dir`. Its full dependency stack was not installed or executed for the book.

<a id="source-d25"></a>
- **D25.** Stable Audio 3 dependency specification. https://github.com/Stability-AI/stable-audio-3/blob/main/pyproject.toml  -  pins torch/torchaudio 2.7.1 and has its own modern Transformers dependencies. Avoid mixing this environment with the image project's pins.

<a id="source-d26"></a>
- **D26.** Stable Audio 3 Small SFX official model card. https://huggingface.co/stabilityai/stable-audio-3-small-sfx  -  describes the family, base relationship, T5Gemma conditioning and additional Gemma terms. Note that the card's lower-level sample has a CPU-path variable issue (`model_half` is not initialized in the CPU branch); the book does not copy that snippet or claim parity with the higher-level API.

<a id="source-d27"></a>
- **D27.** PyTorch previous versions, v2.7.1. https://pytorch.org/get-started/previous-versions/  -  official torch 2.7.1 / torchvision 0.22.1 pairing and CUDA 12.6 wheel index. Driver compatibility and actual device availability remain machine-specific.

<a id="source-d28"></a>
- **D28.** Original DDPM implementation. https://github.com/hojonathanho/diffusion  -  primary author repository. Its README specifies TensorFlow 1.15, Python 3.5 and TPU experiments. Read to connect the paper with its historical implementation; do not present its installation as a modern single-RTX recipe.

<a id="source-d29"></a>
- **D29.** DiffWave reference implementation. https://github.com/lmnt-com/diffwave  -  public waveform/vocoder training and inference implementation. Useful next reading after the toy class-conditioned example; a mel-conditioned vocoder's data contract is different from text-conditioned sound generation.

<a id="source-d30"></a>
- **D30.** Official Sana 1.6B BF16 model card. https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers  -  exact primary checkpoint, 1.648B image transformer, Gemma2-2B-IT text encoding, 32× DC-AE compression, component-specific dtypes, Apache/Gemma terms and research-oriented intended use. The complete pipeline is explicitly larger than the transformer alone.

<a id="source-d31"></a>
- **D31.** Actual Diffusers v0.36.0 Sana LoRA trainer. https://github.com/huggingface/diffusers/blob/v0.36.0/examples/dreambooth/train_dreambooth_lora_sana.py  -  inspected argument parser, local caption-dataset path, mixed component precision, offload, flow target `noise - model_input`, checkpoint hooks and resume behavior. Raw inspected source: https://raw.githubusercontent.com/huggingface/diffusers/v0.36.0/examples/dreambooth/train_dreambooth_lora_sana.py . Important code findings: cache-by-batch-position plus shuffled loader can mismatch per-image captions; our command disables that cache. Final pipeline loading is unconditional in upstream even without requested validation; our guarded patch skips that unused allocation after adapter save. Resume restores training state but does not exactly skip to the old next minibatch.

<a id="source-d32"></a>
- **D32.** Actual Diffusers v0.36.0 Sana inference pipeline. https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/pipelines/sana/pipeline_sana.py  -  verified `SanaPipeline`, LoRA loading mixin, CPU-offload sequence, prompt embeddings and masks, 32-divisible dimensions, sampling inputs and decoder postprocessing. Training and inference explicitly agree on max_sequence_length=128 and complex_human_instruction=None instead of inheriting the pipeline's different instruction-prefix default.

<a id="source-d33"></a>
- **D33.** Chen et al., SANA: Efficient High-Resolution Image Synthesis with Linear Diffusion Transformers (2024/ICLR 2025). https://arxiv.org/abs/2410.10629  -  efficient architecture and representation design. Its reported inference hardware/result is not represented as a measured fine-tuning result for the book.

<a id="source-d34"></a>
- **D34.** Diffusers v0.36.0 dependency table. https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/dependency_versions_table.py  -  checked PEFT/Hub/Transformers requirements against the explicit candidate pins. Actual installation/import tests remain required.

<a id="source-d35"></a>
- **D35.** Official maintained NVlabs Sana repository. https://github.com/NVlabs/Sana  -  current family, training/inference documentation and model variants. It is actively maintained beyond the original paper; the book selects a stable checkpoint with an explicit fine-tuning route rather than claiming the newest family release automatically has the same trainer.

<a id="source-d36"></a>
- **D36.** Official Diffusers Sana DreamBooth/LoRA guide. https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_sana.md  -  expressly targets the selected BF16 1.6B checkpoint, shows training, and documents offload/cache/optimizer options. The runnable book script is pinned to v0.36.0, not this moving document. No exact consumer-24GB training peak is stated or inferred.

<a id="source-d37"></a>
- **D37.** Official Sana 600M 512-pixel card. https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers  -  maintained 590M-transformer alternative, distinct FP16 variant, Gemma and DC-AE companions. It is a possible later experiment, not a drop-in equivalent of the BF16 project or a claim that the full pipeline has only 590M parameters.

## Cohere Asr

<a id="source-s01"></a>
- **S01.** Qwen3-ASR-0.6B official card. URL: https://huggingface.co/Qwen/Qwen3-ASR-0.6B Inspected: 2026 release identity, Apache-2.0, language identification and 30-language/22-dialect coverage, separate forced aligner, inference wrapper, submodel versus whole-model size distinction. No vendor throughput result is adopted as a consumer-GPU measurement.

<a id="source-s02"></a>
- **S02.** Qwen model metadata and immutable revision. URL: https://huggingface.co/api/models/Qwen/Qwen3-ASR-0.6B Inspected through authorized HTTPS fetch: revision `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`; safetensors metadata lists 938,008,576 BF16 parameters. Snapshot contains one model.safetensors plus config/processor/tokenizer files. Serialized count may differ from a deduplicated runtime parameter count; training prints the latter. This edition counted 782,426,112 at runtime, because one tied table is stored twice. Immutable card: https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/README.md

<a id="source-s03"></a>
- **S03.** Qwen3-ASR technical report. URL: https://arxiv.org/abs/2601.21337 Inspected: official report abstract and model-family scope; no replication of the training corpus or benchmarks is claimed.

<a id="source-s04"></a>
- **S04.** Cohere Transcribe 03-2026 official card. URL: https://huggingface.co/CohereLabs/cohere-transcribe-03-2026 Inspected: 2B, Apache-2.0, 14 languages, observed contact-sharing gate, native Transformers >=5.4.0 route, reported PyTorch 2.10.0 testing, missing timestamps/diarization, language and non-speech limitations. No access gate accepted. Weights not downloaded.

<a id="source-s05"></a>
- **S05.** Cohere technical announcement. URL: https://cohere.com/blog/transcribe Inspected: Conformer encoder + Transformer decoder, waveform/log-Mel input, supervised token cross-entropy and from-scratch original training. These are model characteristics, not evidence that full training fits 24 GB.

<a id="source-s06"></a>
- **S06.** Cohere Arabic official card and release note. URLs: https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026 ; https://docs.cohere.com/changelog/transcribe-arabic Inspected: official 2B Arabic/English fine-tune and Apache-2.0; introduction's code-switch optimization claim versus remaining code-switch caveat; observed access gate. No interpretation turns those caveats into a guarantee.

<a id="source-s07"></a>
- **S07.** Cohere Embed and Rerank official current catalogs. URLs: https://docs.cohere.com/docs/cohere-embed ; https://docs.cohere.com/docs/rerank ; https://docs.cohere.com/docs/models Inspected: Embed v5.0 pro/fast and Rerank v4.0 pro/fast names and task roles. Public sources inspected here do not establish a downloadable training checkpoint for these exact products. No API account was created or called.

<a id="source-s08"></a>
- **S08.** North Micro Vision Instruct official card. URL: https://huggingface.co/CohereLabs/North-Micro-Vision-Instruct Inspected: 2.4B total = 2B language + 400M vision; Apache-2.0; model-specific Transformers 5.16.0 support and linked training recipes. Used only to place the model in the right category and avoid treating a 2B language-backbone label as a total count.

<a id="source-s09"></a>
- **S09.** Tiny Aya official card. URL: https://huggingface.co/CohereLabs/tiny-aya-global Inspected: explicit model-summary count 3.35B and CC-BY-NC-4.0. The card contains inconsistent boilerplate elsewhere; we rely on the model summary, not the erroneous 111B sentence in its terms section. No license permission beyond the card is inferred.

<a id="source-s10"></a>
- **S10.** Command A+ official card. URL: https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16 Inspected: 218B total/25B active sparse MoE and Apache-2.0. Active parameters are not a storage or optimizer-memory estimate. Large-family conceptual comparison only.

<a id="source-s11"></a>
- **S11.** Conformer foundational paper. URL: https://arxiv.org/abs/2005.08100 Inspected: convolution-augmented attention architecture concept. Historical reference for the mechanism, not an outdated checkpoint recipe.

<a id="source-s12"></a>
- **S12.** Native Cohere ASR source at Transformers 5.4.0. URL: https://raw.githubusercontent.com/huggingface/transformers/v5.4.0/src/transformers/models/cohere_asr/modeling_cohere_asr.py Inspected: conditional generation forward accepts labels, shifts decoder inputs, computes supervised loss, and absorbs audio_chunk_index for generation. Trainability is source-supported; no fine-tune recipe or measured memory is claimed.

<a id="source-s13"></a>
- **S13.** Official Cohere fine-tuning repository. URL: https://github.com/cohere-ai/cohere-finetune Inspected: supported base-model list and text-model LoRA/QLoRA scope. It does not establish Transcribe support. Mutable main inspected, not installed.

<a id="source-s14"></a>
- **S14.** SciPy audio resampling. URL: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html Inspected: filtering and rational resampling semantics. Actual authoring tests ran SciPy 1.17.0; candidate training requirements pin 1.15.3. The project uses stable resample_poly and scipy.io.wavfile APIs, but the candidate environment was not installed.

<a id="source-s15"></a>
- **S15.** Qwen model implementation at pinned repository revision. URL: https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py Inspected: thinker.audio_tower; audio embeddings replace placeholders; thinker.forward accepts labels/use_cache; causal loss; SDPA and gradient-checkpointing support; outer class primarily exposes generation. Original project calls thinker directly rather than copying the upstream monkey-patch.

<a id="source-s16"></a>
- **S16.** Qwen processor implementation at pinned revision. URL: https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/qwen_asr/core/transformers_backend/processing_qwen3_asr.py Inspected: chat template, audio-placeholder expansion, input_features/feature_attention_mask, default left padding. The project's one-example microbatch and prefix assertion deliberately avoid padded-prefix ambiguity.

<a id="source-s17"></a>
- **S17.** CTC paper. URL: https://www.cs.toronto.edu/~graves/icml_2006.pdf Inspected: original connectionist temporal classification construction, blank labels and sum over valid alignments. Historical objective contrast only; the chapter does not claim its Qwen or Cohere loop uses CTC.

<a id="source-s18"></a>
- **S18.** Transformers 4.57.6 causal loss implementation. URL: https://raw.githubusercontent.com/huggingface/transformers/v4.57.6/src/transformers/loss/loss_utils.py Inspected: causal label shifting, ignored -100 labels and mean loss. Project accumulates losses weighted by supervised shifted target count, rather than averaging unequal-length examples equally.

<a id="source-s19"></a>
- **S19.** Official Qwen ASR fine-tuning guide/source. URLs: https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/finetuning/README.md ; https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/finetuning/qwen3_asr_sft.py Inspected: audio/text JSONL, language header, processor-driven supervised training and checkpoint support. This book provides an original bounded loop, not a verbatim copy or a claim that the upstream defaults fit 24 GB.

<a id="source-s20"></a>
- **S20.** Official Qwen inference wrapper and audio utilities. URLs: https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/qwen_asr/inference/qwen3_asr.py ; https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/qwen_asr/inference/utils.py Inspected: from_pretrained kwargs; local paths; CPU device fallback; transcribe(language=..., return_time_stamps=False); 16 kHz normalization; optional separate forced aligner. CPU/GPU examples remain source-reviewed, not runtime-tested.

<a id="source-s21"></a>
- **S21.** Qwen package metadata and repository commit. URLs: https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/pyproject.toml ; https://api.github.com/repos/QwenLM/Qwen3-ASR/commits/main Inspected via public HTTPS: commit `7c6daf77a2421100f5fb066495372c00129d39ff`, dated 2026-06-26; package version 0.0.6; exact Transformers 4.57.6, Accelerate 1.12.0 dependencies.

<a id="source-s22"></a>
- **S22.** PyTorch 2.10 automatic mixed precision. URL: https://docs.pytorch.org/docs/2.10/amp.html Inspected: autocast context and dtype behavior. The original loop explicitly uses FP32 model/optimizer storage and BF16 CUDA autocast. No GradScaler is used for that BF16 path; no claim of FP16 compatibility is made.

<a id="source-s23"></a>
- **S23.** Transformers 5.4.0 Cohere documentation. URL: https://huggingface.co/docs/transformers/v5.4.0/model_doc/cohere_asr Inspected: native model/processor API and generation usage. Cohere local inference script syntax-checked only. Weight access is left to an authorized user-controlled setup.

<a id="source-s24"></a>
- **S24.** First-edition environment notes. Official PyTorch wheel installation matrix. URL: https://pytorch.org/get-started/previous-versions/ Inspected: PyTorch 2.10.0 Linux/Windows CUDA 12.6/12.8/13.0 and CPU wheel indexes. The chapter selects only torch for this project; torchvision/torchaudio are not required by its code. No package installation executed.

## Large Architecture

<a id="source-a01"></a>
- **A01.** DeepSeek-AI. Official DeepSeek-V3 inference implementation, especially `MLA`, `Gate`, `Expert` and `MoE`. Inspected source; file revision `b15f0dbbbe6a4bc403306175698439ef380f5fb5`, dated 27 August 2025. The optimized `absorb` path stores `kv_cache` and `pe_cache`; the code also exposes a `naive` path. [Pinned implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/b15f0dbbbe6a4bc403306175698439ef380f5fb5/inference/model.py)

<a id="source-a02"></a>
- **A02.** XiaomiMiMo. MiMo-V2.6-Flash-RL model implementation. Inspected at checkpoint revision `5711b268169967567844e1e560e8a3966da959b1`. Relevant classes: `MiMoV2MoEGate`, `MiMoV2MoE`, `MiMoV2Attention`, `MiMoV2DecoderLayer`, vision patch/merger and audio classes. The router's `noaux_tc` branch explicitly raises when `self.training` is true. This establishes a limit of this implementation, not a claim that no other training system exists. [Pinned source](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/5711b268169967567844e1e560e8a3966da959b1/modeling_mimo_v2.py)

<a id="source-a03"></a>
- **A03.** Ainslie et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints, 2023. Primary definition and motivation for grouped-query sharing. The chapter does not reproduce the paper's speed/quality measurements as local results. [Paper](https://arxiv.org/abs/2305.13245)

<a id="source-a04"></a>
- **A04.** DeepSeek-AI. DeepSeek-V3 Technical Report, first submitted 27 December 2024. Primary evidence for 671B total/37B active, MLA, MoE, 14.8T tokens and MTP. Historical reference, not a latest-release assertion. [Paper](https://arxiv.org/abs/2412.19437)

<a id="source-a05"></a>
- **A05.** Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness, 2022. Supports distinction between exact IO-aware execution and changing the attention graph. [Paper](https://arxiv.org/abs/2205.14135)

<a id="source-a06"></a>
- **A06.** Dao and Gu. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality, 2024. Primary Mamba-2/SSD paper. [Paper](https://arxiv.org/abs/2405.21060)

<a id="source-a07"></a>
- **A07.** State Spaces. Official Mamba-2 module. Inspected constructor, sequence path, step/cache handling and convolution/state structure. File revision `6b72c122713bb769cc82c6b8e6d019c53d27d6a1`, dated 7 October 2024. No kernel was executed. [Pinned module](https://github.com/state-spaces/mamba/blob/6b72c122713bb769cc82c6b8e6d019c53d27d6a1/mamba_ssm/modules/mamba2.py)

<a id="source-a08"></a>
- **A08.** Kimi Team. Kimi Linear: An Expressive, Efficient Attention Architecture, 2025. Primary KDA reference; a gated recurrent-memory explanation, not a promise to reproduce the reported throughput. [Paper](https://arxiv.org/abs/2510.26692)

<a id="source-a09"></a>
- **A09.** Xie et al. mHC: Manifold-Constrained Hyper-Connections, version 2, 5 January 2026. Supports constrained mixing and Sinkhorn normalization. The two-scalar worked example in the book is original, not an experimental result from the paper. [Paper](https://arxiv.org/html/2512.24880v2)

<a id="source-a10"></a>
- **A10.** XiaomiMiMo. Official MiMo-V2.6-Flash-RL card and file listing. The card reports 309B total/15B active, while the dynamic Hub tensor summary reports approximately 311B. Card license label is MIT. The listing contains configuration, implementation, technical-report PDF, modality components and weights. Existence and metadata were verified; weight contents were not downloaded or independently counted. [Card](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) and [pinned files](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/tree/5711b268169967567844e1e560e8a3966da959b1)

<a id="source-a11"></a>
- **A11.** LLM-Core Xiaomi. MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement, technical-report PDF supplied by the official checkpoint repository. Downloaded as a document and text-extracted; architecture sections 2.1-2.4, pretraining/mid-training section 3, router-freezing discussion and post-training overview inspected. Report rounds Flash to 310B and Pro to 1.02T. It reports Flash 48T pretraining tokens (26T text stage +22T multimodal stage) and Pro 30T (27T+3T). The chapter's discussion of the report stays at the architecture/data-stage level. [Pinned technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/5711b268169967567844e1e560e8a3966da959b1/MiMo_V2_6_technical_report.pdf). Retrieved PDF SHA256: `fb81e6e083801b3358f084ed6be953dc23b0d2e434690f4541d5eae03e01e7af`

<a id="source-a12"></a>
- **A12.** XiaomiMiMo. Official MiMo-V2.6-Pro-RL card and configuration. Checkpoint revision `73875d00b30a89ef8cc353a0b60b0e9f9561952d`. Publisher architecture and rounded counts; code/config observations confirm layer pattern and head/expert geometry. [Card](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL), [pinned configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/73875d00b30a89ef8cc353a0b60b0e9f9561952d/config.json)

<a id="source-a13"></a>
- **A13.** Z.ai. Official GLM-5.3-Flash card. Publisher evidence for newly trained multimodal base, 320B total/18B active, sparse/linear hybrid, mHC and 30T corpus. Its MIT card label and linked paper are recorded without assuming publication of all training data. The official family repository separately lists FP8 and BF16 variants. [Card](https://huggingface.co/zai-org/GLM-5.3-Flash), [family repository](https://github.com/zai-org/GLM-5)

<a id="source-a14"></a>
- **A14.** XiaomiMiMo. MiMo-V2.6-Flash-RL configuration, revision `5711b268169967567844e1e560e8a3966da959b1`. Directly counted 39 local and 9 global layers in `hybrid_layer_pattern`; inspected dimensions, expert settings, modality configs, max positions and quantization fields. `quant_method` is `fp8` and `store_dtype` is `mxfp4`; ignored tensors and mixed-precision components preclude an all-one-dtype byte claim. [Pinned configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/5711b268169967567844e1e560e8a3966da959b1/config.json)

<a id="source-a15"></a>
- **A15.** XiaomiMiMo. Separate DFlash draft configuration and implementation in the Flash-RL release. Five layers, window 1,024 and block size eight are in the separate config; it is not identified solely by the main model's MTP field. [Pinned draft configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/5711b268169967567844e1e560e8a3966da959b1/dflash/config.json), [draft source](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/5711b268169967567844e1e560e8a3966da959b1/dflash/dflash.py)

<a id="source-a16"></a>
- **A16.** XiaomiMiMo. MiMo-V2.6-Flash-MOPD card. Verified distinct post-training release and the card's teacher/prefix and repetition-mitigation description. Checkpoint revision `2479e2d0029eca9a34cc7e7f55a121925f81908e`; retrieved metadata created 27 September 2026. Its Flash config was inspected alongside RL config. The card also links Pro-MOPD. [Card](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD), [pinned config](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/2479e2d0029eca9a34cc7e7f55a121925f81908e/config.json)

<a id="source-a17"></a>
- **A17.** GLM-5 Team. GLM-5: from Vibe Coding to Agentic Engineering, arXiv 2602.15763. Verified as the report linked by the current official Flash card. Used only as a family reference, not as sole proof of the later Flash architecture. [Paper](https://arxiv.org/abs/2602.15763)

<a id="source-a18"></a>
- **A18.** Z.ai. GLM-5.3-Flash configuration, revision `eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`. Direct observations: 34 linear/11 sparse-attention layers, 3 dense/42 MoE FFNs, 288 routed experts/top8+1 shared, four mHC streams, KDA geometry, index settings and modality config. `indexer_types` all read `full` in this release, even though supporting code allows reuse. [Pinned configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/eb9eb208eb0d988989d07a6a12d0fdeb5f52574a/config.json)

<a id="source-a19"></a>
- **A19.** Hugging Face Transformers. `modeling_glm5_next.py`. Inspected actual KDA sequence/decode paths, FP32 recurrent-state storage, top-k router, mHC mixing, sparse indexer, compressed KV cache and expansion/reference attention path. File revision `0a896aa41bba78f92338db21cc468fe043888657`, dated 2 October 2026 at 03:23:05 UTC, before this research. It is a current source inspection, not a tested installed package. [Pinned implementation](https://github.com/huggingface/transformers/blob/0a896aa41bba78f92338db21cc468fe043888657/src/transformers/models/glm5_next/modeling_glm5_next.py)

<a id="source-a20"></a>
- **A20.** Hugging Face Transformers. GLM-5.3-Flash model documentation. Direct statement that this implementation does not include an MTP layer. The checkpoint's saved `transformers_version` does not guarantee that any arbitrary installed release supports every component. [Documentation source](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/glm5_next.md)

<a id="source-a21"></a>
- **A21.** Qwen. Official Qwen3.5-397B-A17B card. 397B/17B, 60-layer 3-to-1 hybrid layout, MoE geometry and native-versus-extended context. Used as a selected architecture comparison rather than a latest-Qwen claim. [Card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)

<a id="source-a22"></a>
- **A22.** Qwen. Qwen3.5-397B-A17B configuration. Model repository revision returned by metadata: `8472618112abcbd45acbcdc58436aff4233c23f7`. Config read directly; `layer_types` confirms 45 linear and 15 full-attention layers. [Pinned configuration](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/8472618112abcbd45acbcdc58436aff4233c23f7/config.json)

<a id="source-a23"></a>
- **A23.** NVIDIA. cuSPARSELt data types and supported sparsity formats. Primary source for pattern-specific sparse-kernel contracts. This is not a performance claim for an unspecified consumer RTX. [Documentation](https://docs.nvidia.com/cuda/cusparselt/types.html)

<a id="source-a24"></a>
- **A24.** Rajbhandari et al. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models, 2020 revision. Primary reference for reducing redundancy by sharding training states. The book does not extrapolate the paper's measured scaling to the user's hardware. [Paper](https://arxiv.org/abs/1910.02054)

<a id="source-a25"></a>
- **A25.** PyTorch. FSDP/fully-shard documentation and NVIDIA Megatron Core parallelism documentation. Framework references for the distinction between model replicas and sharded parameters, tensor/pipeline/expert placement. [PyTorch FSDP](https://docs.pytorch.org/docs/2.14/distributed.fsdp.fully_shard.html), [Megatron Core](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html). Verify runtime-specific meanings and support before implementing distributed work; no cluster recipe is promised in the book.

## Training Lessons

<a id="source-t01"></a>
- **T01.** micrograd's scalar engine. Andrej Karpathy, [micrograd/engine.py](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/micrograd/engine.py). Inspected the full engine, including graph traversal, backward closures, repeated-use accumulation, and ReLU. Suitable before tensors become a distraction. Educational scalar operations are not a performance model for real training. Revision: `7bc720e951fe422b8f8814aa5aa1b64121d26b4c`, default-branch commit 2026-08-03. Repository license: MIT. CPU learning exercise; no consumer-GPU benchmark claimed.

<a id="source-t02"></a>
- **T02.** micrograd's correctness tests. [test/test_engine.py](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/test/test_engine.py), same revision. Inspected both tests comparing outputs and derivatives against PyTorch, including expressions that reuse values. Teaches an independent reference check and numeric tolerance. Tests were read, not run here; PyTorch was not installed for this review.

<a id="source-t03"></a>
- **T03.** micrograd video and corrected companion. Karpathy, [original YouTube lesson](https://www.youtube.com/watch?v=VMj-3S1tku0), published 2022-08-16; and [second-half lecture notebook](https://github.com/karpathy/nn-zero-to-hero/blob/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/micrograd/micrograd_lecture_second_half_roughly.ipynb). Access: author's YouTube description and chapter list read on the original YouTube page; substantive companion notebook code read. The notebook's `exp` backward method contains an explicit correction from assignment to accumulation. Useful author chapter markers: [08:08](https://www.youtube.com/watch?v=VMj-3S1tku0&t=488s), [1:22:28](https://www.youtube.com/watch?v=VMj-3S1tku0&t=4948s), [2:01:12](https://www.youtube.com/watch?v=VMj-3S1tku0&t=7272s). Course repository: `karpathy/nn-zero-to-hero`, MIT; revision `73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde`, 2024-02-20. The course's correct repository name is `nn-zero-to-hero`, not `neural-networks-zero-to-hero`. [Official syllabus](https://karpathy.ai/zero-to-hero.html) states programming and introductory mathematics prerequisites; this book must teach that missing on-ramp itself.

<a id="source-t04"></a>
- **T04.** an official visual explanation of gradient descent. Grant Sanderson, [Gradient descent, how neural networks learn](https://www.3blue1brown.com/lessons/gradient-descent/), lesson dated 2017-10-16; official text adaptation by Josh Pullen. Read the prediction-function/cost-function distinction, local gradient direction, learning-rate explanation, and held-out generalization discussion. Use for intuition after one concrete update. No figures or extended prose from it are reproduced in this book; the official written adaptation was read, not video playback.

<a id="source-t05"></a>
- **T05.** makemore's MLP lecture notebook. Karpathy, [makemore_part2_mlp.ipynb](https://github.com/karpathy/nn-zero-to-hero/blob/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore/makemore_part2_mlp.ipynb), course revision above. Read all code cells: whole-item train/dev/test partitioning, context construction, embedding lookup, minibatching, cross-entropy, manual updates, and sampling. [Original lecture](https://www.youtube.com/watch?v=TCH_1BHY58I) is linked by the creator's course README; its companion code, rather than captions, supplied the substantive evidence.

<a id="source-t06"></a>
- **T06.** makemore as an executable educational trainer. [makemore README](https://github.com/karpathy/makemore/blob/988aa59e4d8fefa526d06f3b453ad116258398d4/README.md). Read data format, scope, model choices, usage, default tiny transformer, and source of the example names. It is a separate executable project from the evolving lecture notebooks. Revision `988aa59e4d8fefa526d06f3b453ad116258398d4`, default-branch commit 2022-11-20; MIT. The README is evidence for intended educational/CPU use, not an independently measured runtime.

<a id="source-t07"></a>
- **T07.** diagnosing activation and gradient scale. [makemore_part3_bn.ipynb](https://github.com/karpathy/nn-zero-to-hero/blob/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore/makemore_part3_bn.ipynb), course revision above. Inspected training code, running statistics, gradient retention, histogram generation, saturation fraction, and update-to-weight statistics. Useful after a learner has a training loop to debug. The exercise's BatchNorm and tanh examples should not be generalized into a universal transformer architecture recipe.

<a id="source-t08"></a>
- **T08.** corrected small GPT source for the video. [ng-video-lecture/gpt.py](https://github.com/karpathy/ng-video-lecture/blob/52201428ed7b46804849dea0b3ccf0de9df1a5c3/gpt.py). Full file inspected. Its attention divides by the square root of the key/head dimension and masks future positions. It demonstrates a clear pedagogical decoder but is not a production serving or complete checkpointing system. Revision `52201428ed7b46804849dea0b3ccf0de9df1a5c3`, 2023-02-07. GitHub returned no license metadata for this repository; no reuse permission is inferred from its public visibility. This book links to it for study and uses independently written code. The final generation call is outside a no-grad/evaluation wrapper, so the book should retain its own explicit inference-mode hygiene rather than copying the script wholesale.

<a id="source-t09"></a>
- **T09.** GPT video chapter markers and author corrections. Karpathy, [original GPT lesson](https://www.youtube.com/watch?v=kCc8FmEb1nY), published 2023-01-17. Read the original description, exercises, chapter list, and corrections on the original YouTube page. No claim of watching the entire video or reading a caption transcript. Useful markers: [14:27](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=867s) for batches; [47:11](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=2831s) for weighted aggregation; [1:02:00](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3720s) for learned self-attention; [1:26:48](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=5208s) for residual connections. Author corrections concern future-token masking at 57:00 and head-dimension scaling at 1:20:05. Code and paper are the authority for the corrected operations.

<a id="source-t10"></a>
- **T10.** attention notation and its visual interpretation. Sanderson, [Attention in transformers, step-by-step](https://www.3blue1brown.com/lessons/attention/). Read its query/key/value explanation, notation warning, masking, dimensions, and illustrative-behavior caveat. Its column-oriented diagrams differ from the original paper's row-oriented convention. This is an excellent opportunity to teach shape annotations; attention visualizations should not be mistaken for a complete causal explanation of the trained model.

<a id="source-t11"></a>
- **T11.** connect the implementation to the original Transformer. Vaswani et al., [Attention Is All You Need, HTML v7](https://arxiv.org/html/1706.03762v7). Read sections 3.2.1-3.2.3 and 5.2 for scaled attention, projections, masking, and the eight-P100 training premise. Suggested just-in-time question: which operation in the reader's code corresponds to each part of the attention equation? This is a focused paper-reading bridge; the architecture chapter also discusses this paper.

<a id="source-t12"></a>
- **T12.** inspect a complete small training process. [nanoGPT/train.py](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py), revision `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`, 2025-11-12; MIT. Inspected accumulation, mixed-precision scaling/clipping order, evaluation, checkpoint dictionary, and logging. Its readable structure is useful for process literacy. Its checkpoint fields do not establish complete deterministic replay; its final-microbatch log is not an exact accumulated-batch average.

<a id="source-t13"></a>
- **T13.** deprecated examples are historical evidence. nanoGPT [README](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/README.md), same revision. Read the deprecation notice, toy-run/reproduction distinction, and original hardware premise. Its GPT-2 reproduction used eight A100 40 GB GPUs for about four days. Include only as a brief caution about transferring old hardware/API assumptions, not as a recommended current trainer or model survey. The small [character-model configuration](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py) was inspected to confirm it was a distinct experiment.

<a id="source-t14"></a>
- **T14.** Raschka's minimal training loop and license boundary. Sebastian Raschka, [gpt_train.py](https://github.com/rasbt/LLMs-from-scratch/blob/faa6205602f487c0382295c698ffafe3d635af39/ch05/01_main-chapter-code/gpt_train.py), [requirements](https://github.com/rasbt/LLMs-from-scratch/blob/faa6205602f487c0382295c698ffafe3d635af39/requirements.txt), and [license](https://github.com/rasbt/LLMs-from-scratch/blob/faa6205602f487c0382295c698ffafe3d635af39/LICENSE.txt). Read the standalone loop, evaluation mode, no-grad handling, token counter, split, small batch/context settings, and dependencies. Revision `faa6205602f487c0382295c698ffafe3d635af39`, 2026-10-01. The LICENSE.txt is based on Apache 2.0 but modifies the definition of source to exclude books and related images; GitHub metadata returned `NOASSERTION`. Do not label the entire book/artwork corpus standard Apache-2.0 or reproduce it under the code's terms. Dependency lower bounds are not an exact environment lock.

<a id="source-t15"></a>
- **T15.** make instruction-loss labels inspectable. [gpt_instruction_finetuning.py](https://github.com/rasbt/LLMs-from-scratch/blob/faa6205602f487c0382295c698ffafe3d635af39/ch07/01_main-chapter-code/gpt_instruction_finetuning.py), same revision. Inspected dataset rendering and `custom_collate_fn`, especially shifted targets, padding masks, retained terminal token, and truncation. The collator does not mask all instruction positions by default. The transferable lesson is to inspect the actual objective before making an “assistant-only training” claim.

<a id="source-t16"></a>
- **T16.** LoRA as a loading and export workflow. Hugging Face, [smol-course LoRA/PEFT lesson](https://github.com/huggingface/smol-course/blob/f445ae5d9dd83f355ce6a2b1c6c71b588c8e1541/units/en/unit1/3a.md). Read the adapter-loading, merge, and trainer examples. Revision `f445ae5d9dd83f355ce6a2b1c6c71b588c8e1541`, 2026-09-17; Apache-2.0. A useful bridge after a learner understands which parameters receive gradients. The original [LoRA paper](https://arxiv.org/abs/2106.09685) was checked as a reading pointer; the LLM chapter supplies the detailed paper discussion.

<a id="source-t17"></a>
- **T17.** an instructive tutorial-version mismatch. smol-course [SFT lesson](https://github.com/huggingface/smol-course/blob/f445ae5d9dd83f355ce6a2b1c6c71b588c8e1541/units/en/unit1/3.md), [hands-on chapter](https://github.com/huggingface/smol-course/blob/f445ae5d9dd83f355ce6a2b1c6c71b588c8e1541/units/en/unit1/4.md), and [root requirements](https://github.com/huggingface/smol-course/blob/f445ae5d9dd83f355ce6a2b1c6c71b588c8e1541/requirements.txt). Inspected actual configuration, formatting, optional adapter, trainer, and upload blocks. The root lock names Torch 2.5.1, Transformers 4.46.3, and TRL 0.12.1; the lesson uses newer model/API examples. The ordinary trainer example's `args=config` differs from the nearby defined `training_config`. Its full-fine-tuning snippets are not verified 24 GB recipes.

<a id="source-t18"></a>
- **T18.** compare against the declared trainer version. [TRL 0.12.1 SFT documentation](https://huggingface.co/docs/trl/v0.12.1/en/sft_trainer). Read its `max_seq_length` configuration and completion-only collator discussion. This provides concrete evidence for checking API generation rather than combining contemporary examples with an old requirements file. Its token-context and EOS/padding cautions also show why a collator needs example-level inspection. Use the book's selected trainer version consistently.

<a id="source-t19"></a>
- **T19.** embedding training as an evaluated retrieval process. Sentence Transformers, [NLI example](https://github.com/huggingface/sentence-transformers/blob/4a3b5cd6ec718e421f57e824a41ed3fd99595df6/examples/sentence_transformer/training/nli/training_nli_v2.py) and [MS MARCO training example](https://github.com/huggingface/sentence-transformers/blob/4a3b5cd6ec718e421f57e824a41ed3fd99595df6/examples/sentence_transformer/training/ms_marco/train_bi_encoder_mnrl.py). Full scripts read. Revision `4a3b5cd6ec718e421f57e824a41ed3fd99595df6`, 2026-09-21; Apache-2.0. Focus on initial evaluation, negative construction/filtering, duplicate avoidance, cached contrastive minibatches, and post-training evaluation. The MS MARCO script materializes corpus/query/teacher-score dictionaries in host RAM; caching does not eliminate those costs. Both inspected scripts attempt Hub upload despite “optional” comments. Their newer main-branch import layout should not be pasted into the embedding chapter's pinned v5.1.1 environment. [Sentence-BERT](https://arxiv.org/abs/1908.10084) is the theory bridge already covered in that chapter's source ledger.

<a id="source-t20"></a>
- **T20.** toy denoising versus actual diffusion. Jonathan Whitaker and Hugging Face, [Diffusion Models from Scratch notebook](https://github.com/huggingface/diffusion-models-class/blob/57b371aea6d477644726653c3318c3f36afe461c/unit1/02_diffusion_models_from_scratch.ipynb), [creator's companion lesson](https://johnowhitaker.github.io/tglcourse/dm1.html), and [embedded original walkthrough](https://www.youtube.com/embed/09o5cv6u76c). Notebook Markdown/code cells read, including the minimal UNet, uniform corruption, image-prediction objective, and comparison with Gaussian DDPM, noise prediction, timestep conditioning, and sampling. Video link verified as the companion page's embedded lesson; no video/transcript viewing claimed and no timestamp invented. Course revision `57b371aea6d477644726653c3318c3f36afe461c`, 2026-09-17; Apache-2.0. The latest commit changes workflow maintenance, not necessarily the 2022-23 teaching content. Unpinned notebook installation cells are not a reproducible lock. The DDPM paper is already part of the diffusion bibliography.

<a id="source-t21"></a>
- **T21.** follow audio representation through a training loop. [Diffusion for Audio notebook](https://github.com/huggingface/diffusion-models-class/blob/57b371aea6d477644726653c3318c3f36afe461c/unit4/02_diffusion_for_audio.ipynb), same course revision. Read code/Markdown for resampling, random slicing, spectrogram conversion, batch construction, denoising objective, reconstruction, and upload. Its `loss.backward(loss)` call is a real source-code pitfall; use ordinary scalar backward unless an upstream-gradient weighting is intentional. Treat its pretrained model and music data as separately licensed inputs, not covered automatically by the course license. The generated model-card template's `license: mit` is not evidence that all resulting weights can legally receive that label.

<a id="source-t22"></a>
- **T22.** check the mathematical meaning against framework code. PyTorch 2.8, [Tensor.backward](https://docs.pytorch.org/docs/2.8/generated/torch.Tensor.backward.html), confirms the optional argument is an upstream gradient and gradients accumulate in leaves. Diffusers v0.40.0, [DDPM scheduler source](https://github.com/huggingface/diffusers/blob/v0.40.0/src/diffusers/schedulers/scheduling_ddpm.py), inspected `add_noise` and prediction-type branches. It uses square-root signal/noise coefficients and distinguishes epsilon, sample, and velocity prediction. These correct possible confusion between variance and standard-deviation notation in informal tutorials. The [Audio Diffusion API](https://huggingface.co/docs/diffusers/main/en/api/pipelines/audio_diffusion) confirms that this pipeline uses Mel-spectrogram representation and exposes reconstruction settings. It is a main-branch reference, not the book's environment lock.

<a id="source-t23"></a>
- **T23.** llm.c teaches verification before low-level optimization. Karpathy and contributors, [llm.c README](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/README.md) and [LayerNorm Python reference](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/doc/layernorm/layernorm.py). Inspected CPU/single-GPU distinctions, reference testing, and the full LayerNorm forward/backward study. Revision `f1e2ace651495b74ae22d45d1723443fd00ecd3a`, 2025-05-10; MIT. Useful after tensor training is understood. The CPU starter fine-tunes an existing GPT-2 checkpoint for 40 short-context steps; it is not a scratch-pretraining achievement.

<a id="source-t24"></a>
- **T24.** nanochat gives an end-to-end process, with larger hardware defaults. [nanochat README](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/README.md) and [CPU/MPS script](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/runs/runcpu.sh). README and complete small-run script inspected. Revision `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`, 2026-07-03; MIT according to README. End-to-end tokenizer/pretrain/SFT/evaluation/inference structure is a useful advanced map. The speedrun targets eight H100 GPUs; the README requires adjustment below 80 GB. Author-reported price and runtime are not current retail quotes or RTX measurements.

<a id="source-t25"></a>
- **T25.** current checkpoint state and dependency separation. nanochat [checkpoint manager](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/checkpoint_manager.py), [base training script](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py), and [pyproject.toml](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/pyproject.toml), revision above. Read checkpoint serialization/loading, resume and data-loader-state plumbing, loop metadata, tokenizer compatibility check, and dependency declarations. Model and optimizer artifacts are separated; optimizer state is rank-specific for distributed runs. The inspected project pins Torch 2.9.1 and selects CPU or CUDA 12.8 wheels through mutually exclusive extras. This is its own environment, not a reason to mix its dependencies into the book’s other projects. No deterministic cross-device resume or RTX fit claim is inferred.

## Second edition: training loop

<a id="source-g01"></a>
- **G01.** Bergstra and Bengio (2012). [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html). JMLR 13. Why random trials beat a grid when few settings matter

<a id="source-g02"></a>
- **G02.** He, Zhang, Ren and Sun (2015). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). Residual connections, and plain networks whose training error rises with depth

## Second edition: tasks, data and evaluation

<a id="source-h01"></a>
- **H01.** Rheon Surrogate Lab, "Viscosity and wavenumber transfer in native shear decay", `docs/v2-shear-material-results.md`. Read in the author's copy, 24 December 2026; not yet on the public main branch. https://github.com/MrScripty/rheon-surrogate-lab

<a id="source-h02"></a>
- **H02.** Same lab, `docs/v2-data-diversity-and-viscosity.md`. The 91.8% bound and the comparison with corrections disabled. Not yet public, as H01.

<a id="source-h03"></a>
- **H03.** Same lab, `projects/surrogate-lab/notes/water-air/results.md`. Eight shared generators; 15 of 24 final cases with one solid box. Not yet public, as H01.

<a id="source-h04"></a>
- **H04.** Same lab, `projects/surrogate-lab/notes/water-air/interface-check.md`. The moving slab. Not yet public, as H01.

<a id="source-h05"></a>
- **H05.** Same lab, [Rheon model portfolio](https://github.com/MrScripty/rheon-surrogate-lab/blob/main/projects/surrogate-lab/notes/portfolio-overview.md). 35 generators against the fixed GPU solver on 64 cases.

<a id="source-h06"></a>
- **H06.** Same lab, [model card water-band-lowband](https://github.com/MrScripty/rheon-surrogate-lab/blob/main/projects/surrogate-lab/notes/fits/water-band-lowband-cuda--83953976d98b4196.md).

<a id="source-h07"></a>
- **H07.** [Tuldok README](https://github.com/MrScripty/Tuldok/blob/1b3d8952/README.md), originally read December 24, 2026. Rechecked at main revision `1b3d8952` on December 26.

<a id="source-h08"></a>
- **H08.** [Pumas Library v0.9.0 release notes](https://github.com/MrScripty/Pumas-Library/releases/tag/v0.9.0), 24 December 2026.

<a id="source-h09"></a>
- **H09.** [Rheon](https://github.com/MrScripty/Rheon), README, read 24 December 2026.

<a id="source-h10"></a>
- **H10.** B. Efron, "Bootstrap Methods: Another Look at the Jackknife", Annals of Statistics 7(1), 1979, 1–26. https://doi.org/10.1214/aos/1176344552

<a id="source-h11"></a>
- **H11.** Cameron, Gelbach and Miller, "Bootstrap-Based Improvements for Inference with Clustered Errors", Review of Economics and Statistics 90(3), 2008, 414–427. Bibliographic record checked; article not read. https://doi.org/10.1162/rest.90.3.414

## Second edition: sequence models and memory

<a id="source-l61"></a>
- **L61.** Rheon Surrogate Lab. Tracer resolution results, version 2. Isolated tracer-stage time against complete-step time, three repeats. Read 24 December 2026. File `docs/v2-tracer-resolution-results.md` at revision 5203eaa, in https://github.com/MrScripty/rheon-surrogate-lab

<a id="source-l62"></a>
- **L62.** Rheon Surrogate Lab. Single-kernel tracer transport on dev-north. Timing method and the complete-step times in milliseconds. Read 24 December 2026. File `docs/v2-fused-tracer-development.md` at revision 5203eaa, in https://github.com/MrScripty/rheon-surrogate-lab

<a id="source-l63"></a>
- **L63.** Rheon Surrogate Lab. Learned multigrid interpolation for obstacle pressure. The 109-parameter model over twelve steps, set-up included: 1.6% to 10.4% slower on four cases. Read 24 December 2026. File `probes/learned-multigrid-v2/README.md` at revision 5203eaa, in https://github.com/MrScripty/rheon-surrogate-lab

<a id="source-l64"></a>
- **L64.** Rheon Surrogate Lab. Pressure preconditioning on an unseen overhanging shelf. Set-up and per-step times at 120 and 360 steps on the 64-cubed grid. Read 24 December 2026. File `probes/large-obstacle-pressure-v2/README.md` at revision 5203eaa, in https://github.com/MrScripty/rheon-surrogate-lab

## Second edition: dynamics and fluids

<a id="source-q01"></a>
- **Q01.** mixing a sequence model's own guesses into training. Samy Bengio and others, [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099), 2015.

<a id="source-q02"></a>
- **Q02.** collect corrections from the current model, train, and repeat. Stéphane Ross, Geoffrey Gordon and Drew Bagnell, [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686) (the DAgger method), 2011.

<a id="source-q03"></a>
- **Q03.** training a learned simulator on inputs from its own rollouts. Johannes Brandstetter, Daniel Worrall and Max Welling, [Message Passing Neural PDE Solvers](https://arxiv.org/abs/2202.03376), 2022.

<a id="source-q04"></a>
- **Q04.** adding noise to true inputs so that a learned simulator recovers from its own errors. Alvaro Sanchez-Gonzalez and others, [Learning to Simulate Complex Physics with Graph Networks](https://arxiv.org/abs/2002.09405), 2020.

<a id="source-q05"></a>
- **Q05.** small one-step error, useless free run; rollout training that nearly stops the fluid. Rheon Surrogate Lab, "Sealed-box v2 U-Net training pilot", 7 December 2026, `projects/surrogate-lab/notes/v2-training.md`. Lab commit `571565da1`, not yet on the public main branch when read on 24 December 2026. Development runs, two scenes, three seeds.

<a id="source-q06"></a>
- **Q06.** the same weights scored from true history and from their own. Rheon Surrogate Lab, "Four-frame prediction after equal-budget training on different motions", `docs/v2-four-frame-curriculum-results.md`, same commit. Eight trajectories: four sites at two grid sizes.

<a id="source-q07"></a>
- **Q07.** what more varied motions bought, and the control with learned corrections disabled. Rheon Surrogate Lab, "Training data, rollout error and viscosity on Rheon v2", `docs/v2-data-diversity-and-viscosity.md`, same commit.

<a id="source-q08"></a>
- **Q08.** two ways to carry dye, one conserving, both blurring. Rheon Surrogate Lab, "From passive dye to coupled materials", `docs/v2-conservation-and-materials.md`, same commit. The 64% errors are the quarter turn on a 32-cell grid.

<a id="source-q09"></a>
- **Q09.** a flux limiter that conserves and blurs less, with nothing learned. Rheon Surrogate Lab, `probes/limited-dye-v2/README.md`, same commit. The 37 to 52% is against the donor-cell rule on four checkpoints with an exact answer.

<a id="source-q10"></a>
- **Q10.** a better formula in place of a fitted correction; a learned part inside a pressure solver that saved 0.22% of the rounds. Rheon Surrogate Lab, "Dye transport and the two new fluid architectures", `docs/v2-tracer-and-architecture-results.md`, same commit.

<a id="source-q11"></a>
- **Q11.** two short moves against one long one. Rheon Surrogate Lab, "Which dye remap reproduces Rheon?", `docs/v2-remap-ablation-results.md`, same commit. Agreement with the simulator, not with an exact flow.

<a id="source-q12"></a>
- **Q12.** corrections collected once from a frozen model. Rheon Surrogate Lab, "Longer training coverage did not prevent early failure", `projects/surrogate-lab/notes/water-air/results.md`, same branch. The page warns that its reference smears, so its scores measure imitation of a solver only.

<a id="source-q13"></a>
- **Q13.** the October 2026 pressure experiment: weights, per-frame timings and accuracy records. Archived in the first edition's [physics companion](../downloads/rheon-physics-companion.zip), folders `experiments/trajectory-v2` and `experiments/trajectory-cpu-v1`, 12 October 2026.

<a id="source-q14"></a>
- **Q14.** why the first convolutional network failed. Rheon Surrogate Lab, "Why the first CNN predictions fail qualification", 11 October 2026, [`qualification-diagnosis.md`](https://github.com/MrScripty/rheon-surrogate-lab/blob/f80a7e871852cebfce9d22459e9a75ac511a7176/docs/plans/pressure-data/reports/qualification-diagnosis.md) at commit `f80a7e871`.

<a id="source-q15"></a>
- **Q15.** a fixed GPU calculation against 35 learned full-state models. Rheon Surrogate Lab, [Rheon model portfolio](https://github.com/MrScripty/rheon-surrogate-lab/blob/113ad75b13d2742e0b615acfaf82b028fc16c5b8/projects/surrogate-lab/notes/portfolio-overview.md). 64 cases drawn from fitting scenes, grids up to 32 cells a side, no long rollouts.

<a id="source-q16"></a>
- **Q16.** a convolutional network for the pressure step, with several resolutions. Jonathan Tompson and others, [Accelerating Eulerian Fluid Simulation With Convolutional Networks](https://proceedings.mlr.press/v70/tompson17a.html), 2017.

<a id="source-q17"></a>
- **Q17.** global patterns inside a neural network. Zongyi Li and others, [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895), 2021.

<a id="source-q18"></a>
- **Q18.** cosine patterns as the natural patterns of a difference equation with closed ends. Gilbert Strang, [The Discrete Cosine Transform](https://doi.org/10.1137/S0036144598336745), SIAM Review 41(1), 1999.

<a id="source-q19"></a>
- **Q19.** conjugate gradients and preconditioning, explained with pictures. Jonathan Richard Shewchuk, [An Introduction to the Conjugate Gradient Method Without the Agonizing Pain](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf), 1994.

## Second edition: diffusion and sound

<a id="source-n01"></a>
- **N01.** Carlini et al., [Extracting Training Data from Diffusion Models](https://arxiv.org/abs/2301.13188), 2023. Training images recovered from public image generators.

<a id="source-n02"></a>
- **N02.** Kadkhodaie, Guth, Simoncelli and Mallat, [Generalization in diffusion models arises from geometry-adaptive harmonic representations](https://arxiv.org/abs/2310.02557), 2023. Memorization with few training images, generalization with many.

<a id="source-n03"></a>
- **N03.** Karras, Aittala, Aila and Laine, [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364), 2022. Separates the design choices; scales network inputs by the spread of the data.

## Second edition: speech and image adapters

<a id="source-s25"></a>
- **S25.** Qwen3-ASR-0.6B-hf official card. URL: https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf Inspected: Apache-2.0, native Transformers classes, `prompt` for context and vocabulary, training section. Used for the speech project's model.

<a id="source-s26"></a>
- **S26.** Kokoro-82M card. URL: https://huggingface.co/hexgrad/Kokoro-82M Inspected: Apache-2.0 and the built-in voice list. Used to make the synthetic workshop clips.

<a id="source-s27"></a>
- **S27.** MMS-TTS English card. URL: https://huggingface.co/facebook/mms-tts-eng Inspected: CC-BY-NC-4.0, no commercial use. Used only for an optional test set, never for training.

<a id="source-s28"></a>
- **S28.** LibriSpeech ASR corpus. URL: https://www.openslr.org/12 Inspected: read English audiobooks, CC BY 4.0. The project uses the 73-clip sample `hf-internal-testing/librispeech_asr_dummy`, revision `5be91486e11a2d616f4ec5db8d3fd248585ac07a`.

<a id="source-s29"></a>
- **S29.** SD-Turbo card. URL: https://huggingface.co/stabilityai/sd-turbo Inspected: distilled from Stable Diffusion 2.1, one to four steps, no guidance. File hashes of the denoiser and text encoder were compared with the local copy.

<a id="source-s30"></a>
- **S30.** Stability AI Community License. URL: https://stability.ai/license Inspected: research and non-commercial use, commercial use below the revenue limit with registration, derivative works.

<a id="source-s31"></a>
- **S31.** TAESD, Tiny AutoEncoder for Stable Diffusion. URL: https://huggingface.co/madebyollin/taesd Inspected: MIT license, small replacement for the Stable Diffusion autoencoder.

## Second edition: vision

<a id="source-v01"></a>
- **V01.** Makerere AI Lab, [Bean disease dataset](https://github.com/AI-Lab-Makerere/ibean/), 2020. Photographs of bean leaves in three classes, MIT license. The book uses a fixed revision of the [Hugging Face copy](https://huggingface.co/datasets/AI-Lab-Makerere/beans)

## Second edition: adapting language models

<a id="source-p01"></a>
- **P01.** [Rheon Surrogate Lab](https://github.com/MrScripty/rheon-surrogate-lab), water and air results, `projects/surrogate-lab/notes/water-air/results.md` and `training.md`. Read in the author's copy, 24 December 2026: summary, per-run scores and training notes. Not yet public, as H01.

<a id="source-s70"></a>
- **S70.** [Scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), pixel range and layout.

<a id="source-s71"></a>
- **S71.** [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html), dynamic quantization.

<a id="source-s72"></a>
- **S72.** [Pumas Library v0.9.0 development guide](https://github.com/MrScripty/Pumas-Library/blob/v0.9.0/docs/DEVELOPMENT.md), Torch native acceptance check.

<a id="source-s73"></a>
- **S73.** Rheon Surrogate Lab, parent of `7731d172d`, `docs/plans/water-learning-sequence-v1/results.md`, equal-update pressure trials. Author's local copy, unpublished.

<a id="source-s74"></a>
- **S74.** Same lab, `projects/surrogate-lab/notes/water-air-screen/screen.md`, first failure on five evaluation scenes. Author's local copy, unpublished.

<a id="source-s75"></a>
- **S75.** [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B), generation interface checked December 26, 2026.

<a id="source-u01"></a>
- **U01.** [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

<a id="source-u02"></a>
- **U02.** [Scikit-learn on cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).

<a id="source-u03"></a>
- **U03.** [Scikit-learn average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

<a id="source-u04"></a>
- **U04.** [Scikit-learn quantile loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html).

<a id="source-u05"></a>
- **U05.** [Git commit date options](https://git-scm.com/docs/git-commit).

<a id="source-u06"></a>
- **U06.** [Training-free context extension](https://arxiv.org/abs/2401.01325).

<a id="source-u07"></a>
- **U07.** [LLM2Vec](https://arxiv.org/abs/2404.05961).

<a id="source-u08"></a>
- **U08.** [Transformers KV caches](https://huggingface.co/docs/transformers/en/kv_cache).

<a id="source-u09"></a>
- **U09.** [Press and Wolf on weight tying](https://arxiv.org/abs/1608.05859).

<a id="source-u10"></a>
- **U10.** [PyTorch scaled dot product attention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html).

<a id="source-u11"></a>
- **U11.** [PyTorch cross-entropy reduction](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html).

<a id="source-u12"></a>
- **U12.** [PyTorch variable-length attention](https://docs.pytorch.org/docs/2.15/nn.attention.varlen.html).

<a id="source-u13"></a>
- **U13.** [PyTorch linear cross-entropy options](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LinearCrossEntropyOptions.html).

<a id="source-u14"></a>
- **U14.** [PyTorch AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html).

<a id="source-u15"></a>
- **U15.** [CUDA memory snapshots](https://docs.pytorch.org/docs/2.15/torch_cuda_memory.html).

<a id="source-u16"></a>
- **U16.** [Selective activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/).

<a id="source-u17"></a>
- **U17.** [PEFT LoRA initialization](https://huggingface.co/docs/peft/en/developer_guides/lora).

<a id="source-u18"></a>
- **U18.** [TRL experimental GKD trainer](https://huggingface.co/docs/trl/gkd_trainer).

<a id="source-u19"></a>
- **U19.** [Transformers GGUF support](https://huggingface.co/docs/transformers/main/en/gguf).

<a id="source-u20"></a>
- **U20.** [Liquid LFM3 architecture](https://huggingface.co/blog/LiquidAI/lfm3).

<a id="source-u21"></a>
- **U21.** [Qwen4 architecture and parameter accounting](https://huggingface.co/blog/qwen4).

<a id="source-u22"></a>
- **U22.** [Qwen3-ASR Transformers checkpoint](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf/tree/7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c).

<a id="source-u23"></a>
- **U23.** [Segment Anything](https://arxiv.org/abs/2304.02643).

<a id="source-u24"></a>
- **U24.** [SAM 3](https://github.com/facebookresearch/sam3).

<a id="source-u25"></a>
- **U25.** [Consistency Models](https://arxiv.org/abs/2303.01469).

<a id="source-u26"></a>
- **U26.** [SD-Turbo model card](https://huggingface.co/stabilityai/sd-turbo).

<a id="source-u27"></a>
- **U27.** [SciPy conjugate gradient requirements](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html).

<a id="source-u28"></a>
- **U28.** [Pumas Library 0.9.1 tagged change notes](https://github.com/MrScripty/Pumas-Library/blob/v0.9.1/docs/release-notes-0.9.1.md).

<a id="source-u29"></a>
- **U29.** [Pumas ONNX embedding support](https://github.com/MrScripty/Pumas-Library/blob/v0.9.1/docs/adr/0009-onnx-runtime-downloaded-runtime.md).

<a id="source-u30"></a>
- **U30.** [Pumas Torch generation response](https://github.com/MrScripty/Pumas-Library/blob/v0.9.1/torch-server/openai_api.py#L124).

<a id="source-u31"></a>
- **U31.** [Pumas text routes](https://github.com/MrScripty/Pumas-Library/blob/v0.9.1/torch-server/text_api.py#L137).

<a id="source-u32"></a>
- **U32.** [Tuldok project folder contract](https://github.com/MrScripty/Tuldok/blob/1b3d8952/docs/contracts/project-folder.md).

<a id="source-u33"></a>
- **U33.** [ModernBERT-base model card](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8), routing project checkpoint checked December 26, 2026.

<a id="source-u34"></a>
- **U34.** Qwen team, [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). Image and text inputs, processor and conversation template checked December 26, 2026.

<a id="source-u35"></a>
- **U35.** Meta, [DINOv2 small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056), washer backbone and normalization.

<a id="source-u36"></a>
- **U36.** Google, [ViT base, 16-pixel patches](https://huggingface.co/google/vit-base-patch16-224/tree/3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3), supervised checkpoint and processor.

<a id="source-u37"></a>
- **U37.** Sentence Transformers, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), masked mean pooling.

<a id="source-u38"></a>
- **U38.** BAAI, [BGE small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), short query instruction and first token.

<a id="source-u39"></a>
- **U39.** Qwen team, [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3), task instruction and last-token pooling.

<a id="source-u40"></a>
- **U40.** Tongyi-MAI, [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6), pipeline components and sampling recipe checked December 26, 2026.

<a id="source-u41"></a>
- **U41.** Pumas Library v0.9.1, [Torch text encoder loader](https://github.com/MrScripty/Pumas-Library/blob/7f3720049237920478267afbae144fa582a7d096/torch-server/loaders/text_encoder_loader.py) and [load control](https://github.com/MrScripty/Pumas-Library/blob/7f3720049237920478267afbae144fa582a7d096/torch-server/control_api.py). CPU safetensors embedding operation checked December 26, 2026.
