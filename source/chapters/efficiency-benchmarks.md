<a id="what-is-the-cheaper-model"></a>
# What does the cheaper model cost?

You have room for an adapter. Your customer has time for a short wait. Will the same recipe satisfy both of you?

> **Principle.** Count fitting, preparing targets and answering requests separately. Compare costs only after the answers meet the same requirements.
>
> **Use it when** the quality rule is settled. **It misleads when** an easy test lets every candidate through.

<a id="two-bills-for-one-fit"></a>
## Two bills for one fit

One method takes 20 seconds to train and half a second per request. Another takes 10 seconds to train and one second per request. After ten requests the second has cost 20 seconds and the first 25. After twenty requests they tie. After a thousand, the saving on training is a rounding error. A single long request may still be unacceptable even when the total looks fine.

Use the Qwen3 work orders from {{ch:cross-family-adaptation}}. **Full training** changes the base weights. **LoRA** holds them fixed and learns small updates. **QLoRA** stores much of the frozen base in four bits and learns adapters at higher precision [L18](#source-l18). The four-bit format here is NF4. It describes storage for selected weights. The computation still needs working space.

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

{{receipt:audit-profiles}}

| Recipe | Fit seconds, seed 7 | Fit seconds, seed 19 | Slower of two solo medians, ms |
|---|---:|---:|---:|
| Full | {{m:audit-profiles:full_7_seconds}} | {{m:audit-profiles:full_19_seconds}} | {{m:audit-profiles:full_ms}} |
| LoRA | {{m:audit-profiles:lora_7_seconds}} | {{m:audit-profiles:lora_19_seconds}} | {{m:audit-profiles:lora_ms}} |
| QLoRA | {{m:audit-profiles:qlora_7_seconds}} | {{m:audit-profiles:qlora_19_seconds}} | {{m:audit-profiles:qlora_ms}} |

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

{{receipt:audit-students}}

Hard targets won the comparison between imitation methods. They still missed the improvement we asked for. Training the teacher took {{m:audit-students:teacher_fit}} seconds on average. Making the extra targets took {{m:audit-students:label}}. Add the student fit and the hard route cost {{m:audit-students:hard_total}} seconds against {{m:audit-students:direct_fit}} for direct training. These tiny timings illustrate the accounting.

The imitation students also saw fewer human-style labels per batch. We cannot tell how much of the loss came from replacing those labels. Keep the direct student. If a teacher is already paid for, cross out the teacher fit on the bill and keep the labeling line.

To follow the teacher through several attempts and a stricter control, see {{ch:workshop-distill}}.

<a id="efficiency-budget-try"></a>
## Try it

1. Keep the first customer's training allowance. Predict which methods survive a new median limit of 700 ms. Check both columns you need.
2. Predict how many students can share one teacher labeling bill if their extra input pool is fixed. Now change only the pool.
3. A wildlife camera transmits one image an hour. Predict how the decision changes if you learn that it must wake the processor for every picture. Name the extra measurement.

<a id="efficiency-budget-checkpoint"></a>
## Checkpoint

You can price a training decision and a serving decision separately. You can also explain why a better teacher may still be a poor purchase.
