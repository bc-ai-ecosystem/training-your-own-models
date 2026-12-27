<a id="turn-a-checkpoint-into-a-usable-application"></a>
# Turn a checkpoint into a usable application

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

{{receipt:packaged-model}}

<a id="cpu-and-gpu-are-two-deployment-targets"></a>
<a id="from-small-model-to-small-device-product"></a>
<a id="measure-the-entire-path-on-the-target-device"></a>
## Would you take the smaller file?

I would keep the float copy here. The graph shrank from {{m:packaged-model:float-size}} to {{m:packaged-model:int8-size}}. The warm call took a little longer in this run and one correct answer became a mistake. The script times nine passes of single pictures and reports the median pass divided by its picture count. It includes checking, division and decoding. It leaves out startup and the network.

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

Take MiniLM from {{ch:retrieval}}. In direct Python, average the real token vectors and normalize the result. Send exactly the same three strings to a private Pumas Torch sidecar. A sidecar here is a separate local process that takes requests from the application. The pinned loader supports this pooling rule [U41](#source-u41).

Check row order before comparing any numbers. Require 384 finite coordinates per message and an absolute difference at most 0.00001 in every position. If you compare only the average, one large error can hide among hundreds of good coordinates. Recheck the saved vectors in the download.

```bash
python examples/studies/decisions.py embedding
```

{{receipt:audit-embedding}}

The [tools appendix](#tools) gives the scope. For a live repeat see `projects/efficiency-benchmarks/serving.md` in the separate companion. Keep the digit reader above for its own export. Matching a sentence encoder tells us nothing about support for that classifier.

<a id="exercises-12"></a>
## Try it

1. Predict what happens if you reverse only the labels in a copy of the float contract. Try starting the reader.
2. For speech, predict which bug escapes if you keep only a processed spectrogram as the startup example. Replace it with a recording.
3. Predict which check catches a server that returns the right vectors in reverse order. Try reversing the example rows in a copy of the replay.

<a id="shipping-checkpoint"></a>
## Checkpoint

You can reload the package in a fresh process, check a raw example and tell a conversion error from a change in the input.
