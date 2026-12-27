<a id="the-same-job-in-three-languages"></a>
# Will your adapter recipe travel?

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

Use the low-rank updates from {{ch:adapters}}. Set rank eight on the linear layers inside the model. Leave the vocabulary head alone. Look at `targets` in a training receipt. LFM2 includes projections named `in_proj` and `out_proj`. A list copied from another family might skip them. Matching rank does not match the number of trainable weights.

Each fit sees 18 jobs with eight notes apiece. A batch of six makes 24 updates per pass. Three passes give 72 updates. Shuffle by seed and reuse that order for every model. Disable thinking where supported, preserve each native conversation format and decode greedily. The complete CUDA commands are in the project README. For a CPU replay of both splits run these instead.

```bash
python study.py receipts/work-orders
python study.py receipts/work-orders --final-test
```

Require at least 80% exact notes, at most 5% with extra mentions and no more than one additional mistake on a dozen two-choice questions. Apply each rule to each seed. Extra mentions here mean numbers, names or weekdays in a small vocabulary that are absent from the reference. Read the plan field separately. The two-choice check compares the first-token scores for A and B. It can catch a regression on these particular questions.

<a id="a-form-can-be-too-easy"></a>
## A form can be too easy

From the root of the book download, `python examples/studies/recheck.py notes` counts complete matches and rechecks the two-choice answers.

{{receipt:work-orders}}

SmolLM2 got {{m:work-orders:smol_base_kept}} of the twelve questions right before training and {{m:work-orders:smol_7_kept}} and {{m:work-orders:smol_19_kept}} afterwards. The guard lets a model keep a modest score. It makes no promise about the score you started with.

The adapted systems cleared the rules. We changed job titles while leaving the grammar of corrections and promises alone. A rule that recognizes those few sentences deserves a trial too. To choose a model for a real desk, ask a new writer for notes with interruptions, several corrections and two people making different promises. Grade the commitments by hand before reading any answers.

Once the work orders are right, teach the same adapter a second form in {{ch:workshop-language}}.

<a id="adaptation-transfer-try"></a>
## Try it

1. Predict whether the answer stop gets a grade when the prompt takes 126 tokens and the answer takes three including its stop. Try a limit of 128.
2. Predict whether a model that falls from eight correct checks to seven passes the retention rule. Change only the starting score to nine.
3. A technician dictates the same report twice. Predict what happens to a speech recognizer's test score if you split by recording. Change only the grouping rule.

<a id="adaptation-transfer-checkpoint"></a>
## Checkpoint

You can find the first graded token in two different chat templates. You can explain why perfect form filling and a passed regression check still leave a hiring decision open.
