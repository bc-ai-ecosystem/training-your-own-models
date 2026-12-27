<a id="did-the-weights-do-it"></a>
# What changed when the weights stayed still?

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

Use the 192 training views from {{ch:image-classifier}}. Change the initialization and batch order together with seeds 3 and 11. Keep the same two seeds across fits. Each new panel contains two views of each of 36 new washers. Count correct views and damaged views passed as intact. Require at least 90% correct and at most two such misses on each seed. Two views of a washer count twice here, though they share a defect.

| Round | Backbone weights | Running estimates | Correct views, by seed |
|---|---|---|---|
| 1 | Fixed | Fixed | {{m:workshop-vision:v1_right_3}}, {{m:workshop-vision:v1_right_11}} |
| 2 | Learn | Update | {{m:workshop-vision:v2_right_3}}, {{m:workshop-vision:v2_right_11}} |
| 3 | Fixed | Update | {{m:workshop-vision:v3_right_3}}, {{m:workshop-vision:v3_right_11}} |
| 4 | Learn | Fixed | {{m:workshop-vision:v4_right_3}}, {{m:workshop-vision:v4_right_11}} |

Round 3 is the awkward one for the weight explanation. Both fits missed all the damage. Round 4 changes which switch is on. In `vision.py` the relevant lines reduce to this.

```python
model.train()
model.backbone.eval()
```

The optimizer already owns the backbone parameters. Calling `model.train()` again would put the backbone back in training mode. This comparison changes both the statistics used during fitting and the estimates saved for later. It cannot separate those two effects.

<a id="give-the-other-explanation-a-chance"></a>
## Give the other explanation a chance

Perhaps the stored estimates just needed a good last look. Round 5 refreshed them from all training images after repeating round 3. Correct views rose to {{m:workshop-vision:v5_right_3}} and {{m:workshop-vision:v5_right_11}}. Better, still short. Using validation images for that refresh would have taught the model about the exam.

Return to round 4. A tenfold smaller backbone rate stopped the misses but invented {{m:workshop-vision:v6_false_3}} and {{m:workshop-vision:v6_false_11}} defects. Halving the duration failed too. Training just the last feature block brought the first seed back to {{m:workshop-vision:v8_right_3}} correct. Doubling the original 48 updates tied the shorter fit. Both seeds of round 4 had passed the same scratched view, `fd51bf61ed8261e6-1`. Put it on the inspection list.

Freeze rounds 1 and 4 before looking at new parts.

```sh
python examples/workshops/walk.py vision --final-test
```

{{receipt:workshop-vision}}

This earns another trial with a camera. It leaves a real release question. Would you let the classifier pass a part when only one side is visible?

To train the rounds, use `workshops/README.md` in the [training companion](https://github.com/MrScripty/training-your-own-models-companion) at the revision in {{ch:verification}}. Each workshop has a Python runner, the original predictions and an optional [Tuldok replay](#tools-tuldok) for each decision.

<a id="still-weights-try"></a>
## Try it

1. Predict which error a rule of “always intact” hides. Count both errors on twelve intact and six scratched views.
2. Predict whether refreshing on evaluation images could help. Decide which split you can use instead.
3. A speech recognizer updates its estimate of room noise. Predict what happens if you freeze its weights and move it beside a fan. Design the other half of the comparison.

<a id="still-weights-check"></a>
## Checkpoint

You can name two things that training mode changed and test whether backbone gradients were necessary for the collapse.
