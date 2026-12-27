<a id="who-got-more-labels"></a>
# Did the teacher help, or did the labels?

You gave the teacher more labeled examples. Its student got better. Would the student have done as well if you had handed it those examples in the first place?

> **Principle.** When you improve two things together, give the simpler method the same new resource. Count what each method still gets for free.
>
> **Use it when** a proposed improvement changes the data budget. **It misleads when** the simpler method cannot legally or practically use that resource.

<a id="budget-a-batch"></a>
## Spend one batch

A student has 32 seats in each batch. Direct training fills all 32 with known answers. In the imitation experiment, 16 seats go to known answers and 16 go to readings the teacher labeled. After 200 steps each student has seen 6,400 presentations. The imitation student has seen only 3,200 presentations of known answers. A reading can appear more than once.

Start with the invented sensor rule from {{ch:efficiency-benchmarks}} on fresh readings. We can generate correct labels, then hide them to simulate an unlabeled pool. The student has twelve hidden units. The teacher has 64 and gets 300 updates of its own. The teacher labels a separate pool of 768 readings. Direct training never sees that pool.

<a id="keep-the-pairings"></a>
## Keep the pairings

Start with 256 labels. Try a hard answer, the teacher's first choice, then soft answers, its probabilities [L31](#source-l31). Use seeds 7, 19 and 31. Compare each student with its partner from the same starting weights. Demand at least two percentage points in mean accuracy and no loss on any seed.

```sh
python examples/workshops/walk.py distill --pause
```

| Validation round | Extra labels | Mean accuracy |
|---|---|---|
| 1. Direct | None | {{m:workshop-distill:v1_mean}} |
| 2. Hard | None | {{m:workshop-distill:v2_mean}} |
| 3. Soft | None | {{m:workshop-distill:v3_mean}} |
| 6. Hard | 1,792 for teacher | {{m:workshop-distill:v6_mean}} |
| 7. Direct | 1,792 for student | {{m:workshop-distill:v7_mean}} |
| 10. Hard | 896 for teacher | {{m:workshop-distill:v10_mean}} |
| 11. Direct | 896 for student | {{m:workshop-distill:v11_mean}} |

Look at the first two rounds. Seed 7 fell from {{m:workshop-distill:v1_right_7}} to {{m:workshop-distill:v2_right_7}} correct out of 768. A mean can hide who paid for an improvement. Reducing the teacher's share of the loss still left a losing seed. Sharpening the soft answers helped one pairing and failed another.

The teacher trained on extra labels did better. Then the direct student with those labels won the seed 19 pairing. We tried soft answers again and a larger share for hard imitation. Neither beat round 6 on average. We halved the extra labels and restored equal loss weights. The smaller budget came close. Giving those labels directly to the student left the two means side by side.

<a id="keep-both-controls"></a>
## Keep both controls

Carry round 10 to test with the original student and the student with the same label budget. To credit imitation, require the same margin against each control. Keep the costs in view. Each validation record separates teacher training, labeling the pool and student training where applicable.

```sh
python examples/workshops/walk.py distill --final-test
```

{{receipt:workshop-distill}}

The original student is clearly behind here. Against the equal-label student, seed 7 got {{m:workshop-distill:t10_right_7}} instead of {{m:workshop-distill:t11_right_7}}. The mean lead also falls short. Keep the direct recipe if you can spend those labels. With only the original labels you have a cheaper baseline and a reason to keep looking.

Stop here. We have used this test to judge the proposed explanation. Trying another temperature after seeing it would give us a new idea and an old test.

<a id="who-paid-try"></a>
## Try it

1. Predict whether reducing the teacher's share of the loss to a quarter frees seats for known answers. Check the batch construction.
2. Predict whether judging round 10 against round 1 alone changes the verdict. Check each seed before taking the mean.
3. A small speech model learns from a teacher that had extra transcripts. Predict a fairer comparison. What if you have permission to use only the teacher's predictions?

<a id="who-paid-check"></a>
## Checkpoint

You can distinguish an improvement over the first student from evidence that the teacher was worth training.
