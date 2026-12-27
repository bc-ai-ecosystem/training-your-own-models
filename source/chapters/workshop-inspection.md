<a id="a-second-look-at-a-pass"></a>
# Which washers need a second look?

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

Keep the two Qwen3.5 adapters from {{ch:multimodal-training}} [U34](#source-u34). Give each new part a dim, slightly blurred view and a separate bright view. Require an exact condition and the corresponding action on at least 90% of the 48 parts. Release no damaged parts and invent no damage on intact ones. Reviews earn no exact credit. Check the missing pair separately. The policy sends it to a person.

```sh
python examples/workshops/walk.py inspection --pause
```

Each camera alone and the agreement rule got every validation part right. We had expected the dim image to hide scratches. It took a deliberate stress test to see the failure. Shrink that image to 32 pixels square, then enlarge it to 256. Keep the same parts. This simulates a system that accidentally sent the thumbnail.

| Validation policy | Missed damage, seeds 7 and 19 | Sent to a person |
|---|---|---|
| 4. Preview alone | {{m:workshop-inspection:v4_miss_7}}, {{m:workshop-inspection:v4_miss_19}} | {{m:workshop-inspection:v4_review_7}}, {{m:workshop-inspection:v4_review_19}} |
| 5. Require bright view to agree | {{m:workshop-inspection:v5_miss_7}}, {{m:workshop-inspection:v5_miss_19}} | {{m:workshop-inspection:v5_review_7}}, {{m:workshop-inspection:v5_review_19}} |
| 6. Require neighbor to agree | {{m:workshop-inspection:v6_miss_7}}, {{m:workshop-inspection:v6_miss_19}} | {{m:workshop-inspection:v6_review_7}}, {{m:workshop-inspection:v6_review_19}} |
| 9. Recheck proposed passes | {{m:workshop-inspection:v9_miss_7}}, {{m:workshop-inspection:v9_miss_19}} | {{m:workshop-inspection:v9_review_7}}, {{m:workshop-inspection:v9_review_19}} |

The neighbor rule looks for the closest of 192 training views using the frozen DINOv2 encoder [U35](#source-u35). Its vote on the preview stopped too many reports. Alone it invented damage on {{m:workshop-inspection:v7_false_7}} intact parts. Restoring the original resolution cut that to {{m:workshop-inspection:v8_false_7}}. Both adapters share this neighbor lookup. The repeated score is one observation.

<a id="spend-a-second-picture"></a>
## Spend a second picture

Round 9 uses the bright view when the preview says intact or the report cannot be read. It keeps any valid hold. We recorded both cameras in advance to make the policies comparable. Count the second reads the policy would request. We did not measure a speedup.

Lock the native dim view, the preview and the selective check. Keep native images if you have them. This is a rescue for a degraded feed.

```sh
python examples/workshops/walk.py inspection --final-test
```

{{receipt:workshop-inspection}}

The policy requested {{m:workshop-inspection:t9_rescans_7}} and {{m:workshop-inspection:t9_rescans_19}} bright reads. Look up `c65d2d0c20aa62a2`. The second fit reported a scratch on a chipped part. It got the hold right and the report wrong. If the report decides which repair to make, that distinction matters.

<a id="a-second-fit-is-another-measurement"></a>
## Train the parents again

We repeated the training from a clean checkout with the same seeds. The fitted adapter files differed. Across ten policies and two seeds, {{m:workshop-inspection:repeat_changed}} of {{m:workshop-inspection:repeat_decisions}} validation decisions changed. Many decisions reuse the same camera output. Those counts are not independent trials. We have not isolated the source of the difference.

```sh
python examples/workshops/walk.py inspection --root examples/workshops/repeat --final-test
```

On the same test parts the native view now missed {{m:workshop-inspection:repeat1_miss_7}} and {{m:workshop-inspection:repeat1_miss_19}} damaged parts. The locked rescan produced {{m:workshop-inspection:repeat9_right_7}} and {{m:workshop-inspection:repeat9_right_19}} exact reports with no false releases or invented defects. That is a repeatability check. The test parts did not become new again.

<a id="second-look-try"></a>
## Try it

1. Predict whether round 5 can improve the exact count over round 4 by asking for agreement. Check both scores.
2. Predict which error round 9 cannot fix when the preview confidently reports a chip on a good washer.
3. A microphone clips a spoken serial number. Predict whether making the recording louder will help. Choose a second measurement.

<a id="second-look-check"></a>
## Checkpoint

You can state what earns a second view, which errors survive the rule and why repeating a fit differs from finding new parts.
