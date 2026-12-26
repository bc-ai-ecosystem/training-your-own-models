<a id="add-preferences-and-distillation-only-after-supervised-learning-works"></a>
# Learn from preferences and from other models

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

{{Ch:adapters}} left us a model with a known bad habit: trained on notes that always contain a plan, it makes one up when there is none. Can preferences repair it?

The script lets that model answer 400 new training messages. Where it fails the original five checks from {{ch:adapters}}, it keeps a pair: the correct note as chosen, the model's own note as rejected. Then it trains three times from the same starting weights, each time for the same number of updates:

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
| Start, with the bad habit | {{m:dpo-small:start_unknown}} | {{m:dpo-small:start_known}} | {{m:dpo-small:start_correct}} |
| DPO, gentle (`5e-6`) | {{m:dpo-small:dpo_low_unknown}} | {{m:dpo-small:dpo_low_known}} | {{m:dpo-small:dpo_low_correct}} |
| DPO, stronger (`1e-5`) | {{m:dpo-small:dpo_high_unknown}} | {{m:dpo-small:dpo_high_known}} | {{m:dpo-small:dpo_high_correct}} |
| SFT on chosen | {{m:dpo-small:chosen_unknown}} | {{m:dpo-small:chosen_known}} | {{m:dpo-small:chosen_correct}} |
| SFT on everything | {{m:dpo-small:all_unknown}} | {{m:dpo-small:all_known}} | {{m:dpo-small:all_correct}} |

Look at the first column alone. The stronger DPO run and SFT on chosen repaired the habit completely, or nearly so. If that were your only test, you would stop here and celebrate.

The second column shows what they did instead. They now say "not agreed" to people who wrote down a perfectly good plan. The reason is in the pairs: {{m:dpo-small:pairs_no_plan}} of them came from messages without a plan, against {{m:dpo-small:new_no_plan}} of the messages they were drawn from. By keeping only failures, the script built a second [lopsided data set](#separate-voice-from-subject-matter), leaning the other way.

Plain supervised training on *all* the new notes, successes included, did best. The gentle DPO run did better than the other two that saw only failures. It repaired more than half of the habit and left the good behavior nearly alone. These are automatic checks. Selecting pairs by exact fields would change the training data and require another run.

{{receipt:dpo-small}}

DPO's own numbers gave a warning. In the gentle run, the chosen answers gained and the rejected ones lost a little: {{m:dpo-small:drift_chosen_low}} and {{m:dpo-small:drift_rejected_low}} in log-probability. In the stronger run the chosen ones gained about as much, while the rejected ones moved by {{m:dpo-small:drift_rejected_high}}. The loss counts only the gap, and pushing the rejected answer down is the easy way to widen it. In our early search, still higher rates left notes such as `done, not agreed.` Log both sides, never just the loss.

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

{{receipt:distillation-small}}

Read it from the top. The largest step, from {{m:distillation-small:40_labels}} to {{m:distillation-small:teachers_answers}}, came from the teacher's plain answers on images we could not label ourselves. The full probabilities added a little more: they helped in {{m:distillation-small:odds_wins_T2}} of 20 seeds and hurt in {{m:distillation-small:odds_losses_T2}}. Part of that average comes from a few unlucky starts that the softer targets rescued. The median student moved only from {{m:distillation-small:median_answers}} to {{m:distillation-small:median_odds}}. The usual description of distillation puts the odds first. Here, extra labeled inputs did most of the work.

The student with 700 *true* labels got {{m:distillation-small:700_true_labels}}, no better than the ones taught by a good teacher. Try several widths before concluding that capacity explains the tie.

Now the bad teacher. It had seen only our 40 labels and is right {{m:distillation-small:bad_teacher}} of the time. Its student ended at {{m:distillation-small:bad_teachers_odds_T2}}. That beats training on the 40 labels alone in this run. Nothing in its loss says that anything is wrong. Fluent errors are copied as efficiently as good answers.

<a id="distill-a-language-model-through-its-answers"></a>
### Distill a language model through its answers

Matching probabilities needs the same output list on both sides. If teacher and student use different tokenizers, position 812 means two different things and the KL between them is a number without a meaning. **Sequence distillation** avoids this: let the teacher write whole answers and train the student on them as text. [L32](#source-l32)

1. Choose prompts that look like real use. Leave the test set out.
2. Generate answers with a teacher whose terms allow this.
3. Check them with everything you have: facts, schemas, the program behind the data. Throw bad ones away.
4. Store the teacher's name, version and prompt with each accepted row.
5. Train with the supervised script from {{ch:adapters}}.
6. Score on real cases, next to a student trained on the same number of human-written answers.

Teacher and student never have to share the GPU. For a tool assistant, distill the habit of looking things up. The teacher's guesses about your stock are worth nothing.

<a id="your-own-mistakes-are-data-only-if-they-stay-yours"></a>
## Your own mistakes are data, but they expire

The teacher's answers to the *teacher's* inputs do not show the student what to do after its own mistake. You met this gap in {{ch:tool-use}}. The remedy sounds simple: let the student act, collect the situations it gets into, and train on the right answer to those.

The word for this is **on-policy**: the training inputs come from the model as it is now. **Off-policy** inputs come from somewhere else, such as a recording, another model, or this model as it was last week. The third one is easy to mistake for the first. After a hundred updates, the model may no longer make the mistakes you collected.

A physics project shows what that can cost. The Rheon surrogate lab trained a network to advance a water and air simulation in steps of a tenth of a second, feeding on its own output. It then tried to teach the network to recover from its own errors. The model was frozen, its predicted states were collected once, and training continued from those states toward the simulator's true ones. Three models met the same 24 unseen runs: [P01](#source-p01)

| Model | Mean time until the error limit | Mean error after 7 s |
|---|---:|---:|
| Frozen starting model | 0.825 s | 1.165 |
| 1,680 more updates on clean inputs | 0.908 s | 1.048 |
| 1,680 updates on its own collected mistakes | 0.100 s | 2.859 |

The corrected model failed at the first saved moment in all 24 runs. (No model was good: each crossed the limit in every run before the seven seconds were over.)

Look at the middle row. It started from the same weights and had the same number of updates, in the same order, with the same rate. That is an **equal-budget control**. Without it, two wrong stories are open. If the corrected model had improved, you might have praised the correction when more training alone would have done as much. Since it got worse, you might have blamed the extra training. The control closes both: extra training helped a little, so the damage came with the inputs.

And read the limit. The mistakes were collected **once**. What repeated collection would do, a few updates, new rollouts, a few updates, was not tested there. This result does not say that on-policy correction fails. It says that one frozen batch of old mistakes was not on-policy correction. The project's own suggestion was to mix clean and predicted inputs. {{Ch:dynamics-and-rollouts}} continues that story, and TRL offers an experimental on-policy GKD trainer distinct from its pairwise DPO trainer. [U18](#source-u18) [L33](#source-l33)

The DPO pairs above were also collected once, from a model that then changed. Sixty updates later they are old.

<a id="exercises-preferences-and-distillation"></a>
## Try it

1. By hand: the reference gives −20 to the chosen and −20 to the rejected answer. After training they stand at −18 and −25. Compute `z` and the loss for `beta = 0.1` and for `beta = 1`. Which beta still pushes?
2. Swap `chosen` and `rejected` for a random quarter of the pairs in `dpo_small.py`. Predict the invented-plan rate first.
3. Give the student 64 hidden units with `--hidden 64`. Predict which gap closes: the one to the teacher, or the one between the odds and the plain answers?
4. A clinic wants to train a small triage model on the recommendations of a large one, and to report agreement with the large one as accuracy. Name the missing control and the missing test.

**Checkpoint.** You can compute a DPO loss from four numbers, say what soft targets add to a label, and design the control that makes "the new method helped" mean something.
