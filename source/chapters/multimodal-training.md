<a id="which-washer-did-you-see"></a>
# Did the report follow the picture?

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

Use the [companion](https://github.com/MrScripty/training-your-own-models-companion) at `d9abf76`, directory `projects/multimodal-training`. Recreate the same washers as in {{ch:image-classifier}}. This time keep the full 256-pixel square. Install the project's requirements in a new Python 3.14 environment before the two-update CUDA check.

```bash
python -m pip install -r requirements.txt
python ../vision-transfer/prepare.py runs/parts
python train.py runs/parts runs/smoke --seed 7 --smoke
```

Qwen3.5-0.8B takes pictures and text [U34](#source-u34). Its processor turns the picture into patches and reserves space in the conversation for the visual features. Pass the image itself. Putting its filename into the question could leak the answer in a less careful dataset.

Open `render.py`. It checks the assistant boundary as in {{ch:cross-family-adaptation}}. The question, visual positions and padding get no grade. The answer and stop do. The visual encoder stays fixed. We add rank-16 adapters to the query and value projections in the language decoder's full attention layers. The decoder can change how it uses the visual evidence without changing the visual encoder.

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

{{receipt:washer-reports}}

The untouched model wrapped its answers in Markdown. Its strict score cannot tell you how many objects it recognized. With the pictures swapped, the adapters matched the *replacement* {{m:washer-reports:s7_swapped_follows}} and {{m:washer-reports:s19_swapped_follows}} times. With no picture, seed 7 always called a scratch and seed 19 always passed the part.

![Two views of the same intact washer. Both adapters called the second view chipped.](assets/figures/washer-error.png)

Look at the ends of the bright line around the rim. Both reports failed on the second view. The reflection is a lead to investigate. We would need to vary the light independently to blame it. Seed 19 also passed scratched parts. Reject the release under the rule we wrote down.

A missing image should stop a real inspection before the model runs. For a fixed list of conditions and actions, try a classifier followed by a lookup table. Ask for a generative report when you can name a useful field that the table cannot supply.

For two cameras and a decision about when to ask for another picture, see {{ch:workshop-inspection}}.

<a id="washer-report-try"></a>
## Try it

1. Predict the best constant score for the action alone on 24 intact and 48 defective views. Change only the score to require the condition too. The two defect types are equally common.
2. Keep the pictures. Change only the parser to accept a single fenced JSON object. Predict which baseline score can change. Inspect the first untouched response.
3. A meeting assistant receives a recording and an agenda. Predict which names will change if you swap only the recordings. Design a check that can tell whether it followed the new audio.

<a id="washer-report-checkpoint"></a>
## Checkpoint

You can catch a report writer that ignores the camera. You can also explain why following the camera is still insufficient to let a part leave the factory.
