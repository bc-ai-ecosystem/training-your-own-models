<a id="project-classify-your-own-small-image-collection"></a>
# Project: classify your own small image collection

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

{{receipt:cnn-vs-dense}}

**Moved.** The convolutional network does not notice. The dense ones fall to {{m:cnn-vs-dense:dense_small_moved}} and {{m:cnn-vs-dense:dense_large_moved}}, and guessing gives 0.333. They learned "a triangle in the left half", which is another thing entirely. The large one has 64 times as many parameters, and that bought nothing here. What it needed was examples from the right half.

**Everywhere.** Given those examples, the dense networks still trail. They have to learn each position separately, and 1,500 pictures do not cover them all.

**Scrambled.** Now neighboring pixels are no longer neighbors. The information is all still there, moved about by a fixed rule. The dense networks do about as well as before, because they never knew which pixels were neighbors. The convolutional network drops from {{m:cnn-vs-dense:cnn_everywhere}} to {{m:cnn-vs-dense:cnn_scrambled}}, behind both of them. Its belief is now false. It still beats guessing, since a square of a given width covers more pixels than a triangle, and counting survives the shuffle.

**Side** went against us. A network that averages over positions should not be able to tell left from right. We expected a coin toss, and it scored {{m:cnn-vs-dense:cnn_side}}. The leak is the border. Filters that hang over the edge of the picture see zeros there, so the edge itself is a pattern, and a shape close to the left edge looks different from one close to the right. Wrap the picture into a ring, so that no filter ever meets an edge, and the same network scores {{m:cnn-vs-dense:cnn_ring_side}}. The assumption written on the box and the assumption in the code were not the same. It took a test to find out.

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

`TinyCNN` has five stages. Each slides 3 × 3 filters over what the stage before produced and keeps the positive answers. Between stages the width and height are halved, by keeping the largest of every 2 × 2 values. The number of filters grows from 16 to 64. A last average over all positions leaves 64 numbers, and one dense layer turns those into three scores, one per class. In total it has {{m:image-classifier:scratch_parameters}} parameters.

Stacking makes small filters see far. After the first stage an output has looked at 3 × 3 pixels of the picture. Halving doubles the reach of everything that follows: after three stages it has looked at 18 × 18, after five at 78 × 78. This window is the **receptive field**. Remember the two numbers.

The scores go straight into cross-entropy, which does its own softmax. {{Ch:training-loop}} shows what happens if you apply it twice.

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

{{receipt:image-classifier}}

Start with **scratch**, the command you just ran. It is right {{m:image-classifier:scratch_accuracy}} of the time. That beats guessing, and nobody would put it on a workbench. The average hides what is going on. Here is the test confusion matrix of the first seed:

| Truth | Answered acceptable | Answered bent | Answered scratched |
|---|---:|---:|---:|
| acceptable | {{m:image-classifier:cm_acceptable_acceptable}} | {{m:image-classifier:cm_acceptable_bent}} | {{m:image-classifier:cm_acceptable_scratched}} |
| bent | {{m:image-classifier:cm_bent_acceptable}} | {{m:image-classifier:cm_bent_bent}} | {{m:image-classifier:cm_bent_scratched}} |
| scratched | {{m:image-classifier:cm_scratched_acceptable}} | {{m:image-classifier:cm_scratched_bent}} | {{m:image-classifier:cm_scratched_scratched}} |

Scratches are nearly solved, even with the decoy scratches on the desk. Bent and acceptable are close to a coin toss. That makes sense. A scratch is a small local pattern, just what a convolution assumes. A bend is spread over the whole bar, and any small piece of a bent bar looks straight.

![Six test pictures with the network's answers. Top row: right answers. Bottom row: the most confident wrong answer for each class, including a gently bent bar called acceptable](assets/figures/classifier-predictions.png)

*Test pictures from the first seed. Above, the first right answer in each class. Below, the most confident wrong one. Look at the numbers in brackets: being sure and being right are separate things.*

**Short window** has three stages instead of five, so it sees 18 × 18 pixels at a time. The first edition of this book recommended those three stages, and said openly that nobody had run them. Now we have, with batch normalization and four times the epochs to help: {{m:image-classifier:short_window_accuracy}}, where guessing gets 0.333. Eighteen pixels are often too few to tell a scratch on the part from one on the desk. More epochs do not widen the window, and the loss curve alone would not have told you why. Before you add layers for their own sake, ask how large the thing is that you want to see, and how far your network can look.

<a id="transfer-learning-before-a-bigger-scratch-network"></a>
## Borrow the eyes

So how do we get the bends? We could collect more pictures. Or we could start with a network that has already seen a great many.

MobileNetV3-Small was trained on ImageNet, over a million photographs of dogs, teapots and trucks. Its first layers respond to edges and textures, the later ones to shapes. We keep all of it exactly as it is, take off the last layer, and train a new one for our three classes. This is **transfer learning** in its simplest form, a *frozen backbone* with a new *head*. [M06](#source-m06)

```bash
python examples/tiny-ml/train_image_classifier.py --data data/parts --out runs/borrowed --backbone mobilenet
```

The download is 10 MB. The result is the **imagenet** row above: {{m:image-classifier:imagenet_accuracy}}. Every bend is found, in all five runs. Only 3,075 numbers were trained. The features for "gently curved bar" were lying ready in a network that was trained to name animals and household objects.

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

{{receipt:transfer-beans}}

With five labeled leaves per class, borrowing is clearly ahead. With 20 per class, the frozen network does as well ({{m:transfer-beans:head_20}}) as the small one with 80 ({{m:transfer-beans:scratch_80}}). That is what transfer learning buys: labels you do not have to make. With 320 per class the two are level, {{m:transfer-beans:scratch_320}} and {{m:transfer-beans:head_320}}, and a network a fifteenth of the size does the job. Fine-tuning has the best average there, and its four runs are spread so widely that one of them only matches the others.

Why does the small network cope with leaves and not with bends? Our guess is that a disease shows as spots and colors, which are small and local. We did not test it. But it is a good habit to ask, before you choose, whether the thing you look for is a detail or a shape.

And back at the metal parts, does the small network learn to see a bend if it gets more pictures?

```bash
python examples/tiny-ml/make_classification_data.py --kind parts --out data/parts-many --train 3200 --val 60 --test 200 --seed 3800
python examples/tiny-ml/compare_transfer.py --data data/parts-many --out runs/transfer-parts \
  --methods scratch head --per-class 50 400 3200 --updates 2000 --final-test
```

{{receipt:transfer-parts}}

The small network reaches {{m:transfer-parts:scratch_400}} with 400 pictures per class and {{m:transfer-parts:scratch_3200}} with 3,200. Frozen features reach {{m:transfer-parts:head_50}} with just 50. Methods at the same size share a budget. Across sizes the trainer rounds to whole epochs and updates even on the last partial batch. So 50, 400 and 3,200 pictures per class took {{m:transfer-parts:scratch_50_updates}}, {{m:transfer-parts:scratch_400_updates}} and {{m:transfer-parts:scratch_3200_updates}} updates respectively. The largest set got only three passes. Longer training might change the comparison. The leaf runs also varied, from {{m:transfer-beans:scratch_5_updates}} updates at five pictures per class to {{m:transfer-beans:scratch_320_updates}} at 320.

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

{{receipt:desk-trap}}

Perfect validation, near-perfect test, and on desks of other colors it guesses. The color of the desk was the easiest thing that told the classes apart, so that is what it learned. It never needed to look at the part. Notice that this network has a *better* score on its own test set than the honest one had. The test pictures came from the same three days.

More pictures from the same days would not help, and neither would turning them about. Photographs of every class on every desk would. And keep one session out of training completely, so that you have something to be surprised by.

<a id="what-data-the-two-image-architectures-need"></a>
## Now your own photographs

Put them in the same three folders, with your own class names, and every command above works on them. Before you do:

- **Write the labeling rule.** How long is a scratch before it counts? What do you do with a part that is bent *and* scratched? If both can be true, you need two yes-or-no outputs and not three classes, as {{ch:task-design}} explains
- **Split by part, before copying.** Ten photographs of one bracket go to the same side. {{Ch:data}} shows how far the score lies otherwise
- **Mix the desks.** Every class, in every session, on every background, with every camera
- **Check what the resize destroys.** The small network squeezes a photograph to 96 × 96, and MobileNet cuts out the middle 224. Save one resized picture and look at it. If you cannot see the scratch, neither can the network
- **Add only honest variation.** `--augment` flips and turns the pictures at random. That is fine for a loose metal part and wrong for arrows, letters or left hands. Copies make the training set more varied and no larger: they are not new parts

If one class is rare, read its own recall and not the accuracy. The rest of that story is in {{ch:evaluation}}.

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

{{receipt:washer-features}}

| Frozen backbone | Four objects per class, test F1 | 32 objects per class, test F1 |
|---|---:|---:|
| MobileNetV3 | {{m:washer-features:mobile_4_frozen_test}} | {{m:washer-features:mobile_32_frozen_test}} |
| DINOv2 | {{m:washer-features:dino_4_frozen_test}} | {{m:washer-features:dino_32_frozen_test}} |
| ViT | {{m:washer-features:vit_4_frozen_test}} | {{m:washer-features:vit_32_frozen_test}} |

Keep the frozen ViT head under that rule. A high score for DINOv2 makes it worth trying on new parts. It cannot isolate the effect of how it was pretrained. Several things changed together, including the architecture and the original pictures. To see what happens when the answer must be a written inspection report, try {{ch:multimodal-training}}.

To find out why the small network collapsed, change the two switches separately in {{ch:workshop-vision}}.

<a id="exercises-image-classifier"></a>
## Try it

1. Train the small network with `--size 48`. Before you run it, say which class will suffer most, and why.
2. Train it with `--augment`. The flips and turns are harmless for this part. Do you expect better accuracy? Write down a number.
3. Three other datasets: recordings with a door knock somewhere in a minute of sound; the table of temperature, vibration, load and age from {{ch:sensor-project}}; a year of hourly power use, where the same peak means one thing at 3 in the morning and another at noon. For each, say whether the assumption of a convolution holds along the row, and what you would do where it does not.
4. Predict whether doubling the views per washer will double the number of updates per pass. Keep the batch size and the number of parts fixed.

<a id="checkpoint-image-classifier"></a>
## Checkpoint

You can say what your network assumes, how large a window it looks through, and how large the thing is that it must find. When it fails, you open the confusion matrix before you add layers. And when somebody shows you 99%, you ask on which day the test pictures were taken.
