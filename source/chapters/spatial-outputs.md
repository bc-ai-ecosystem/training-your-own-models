<a id="project-locate-one-object-with-a-box"></a>
# Predict boxes, masks and outlines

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

The classifier in {{ch:image-classifier}} ended by averaging each feature over the whole image. That was the point: the answer should not depend on the position. Now the position *is* the answer.

So this network keeps a grid. After three stages of filters it pools the feature maps to 4 × 4 cells instead of 1 × 1, and the output layer has separate weights for each cell. It can learn that a strong response in the top left cell means small x and small y. `--grid 1` brings the average back, `--grid 8` keeps more. Everything else stays the same.

The output layer gives five numbers. One says whether an object is there. The other four are squeezed between 0 and 1 and sorted into a lower and an upper corner, so a box can never have a negative width. It can still be in the wrong place.

<a id="two-losses-teach-two-outputs"></a>
## The target chooses the loss

*Is it there?* is a yes or no, so it gets binary cross-entropy, on every picture.

*Where is it?* is four distances, so it gets a loss on distances. **Smooth L1** charges for the size of an error: in proportion to it when the error is large, and by its square when it is small. Large errors, which may be bad labels, then do not dominate, and small ones settle gently instead of jumping about zero. The place where the two parts meet is a setting, and it has to suit your units. Our coordinates run from 0 to 1, and the script switches at 0.1, a tenth of the image. PyTorch's default is 1, which coordinates like these never reach, and then the loss is simply half the squared error.

The box loss counts only on pictures that contain an object. There is no right place for a thing that is not there.

The two are added, with the box part multiplied by 5. That number is a choice, made so that neither part drowns out the other. If yours finds objects and places them badly, raise it. {{Ch:task-design}} has the general table from outputs to losses.

<a id="train-save-and-evaluate"></a>
## Train it, and take the grid away

As always, eight images first. If this does not reach an IoU near 1, something is broken, and {{ch:training-loop}} tells you where to look:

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

{{receipt:one-object-detector}}

**Grid 1** knows that there is an object and has no idea where. Its false alarms are rare. Its boxes overlap the truth by {{m:one-object-detector:grid_1_mean_iou}} on average, and the same box in the middle of every picture would score {{m:box-or-mask:box_central}}. Nothing is wrong with the filters, the data or the loss. The average threw the answer away in the last step, and no longer training will bring it back.

**Grid 4** finds {{m:one-object-detector:grid_4_recall}} of the objects and **grid 8** finds {{m:one-object-detector:grid_8_recall}}. A finer grid costs more weights in the output layer: {{m:one-object-detector:grid_8_parameters}} parameters in all, against {{m:one-object-detector:grid_1_parameters}}. The boxes are still loose. An IoU around 0.7 is easy to spot by eye, as the pictures below show.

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

Each pixel is a yes or no, so binary cross-entropy works again. The usual worry is that most pixels are background. In our pictures, answering "background" everywhere is right for {{m:segmenter:standard_background_share}} of all test pixels and finds nothing. Pixel accuracy is therefore a poor score.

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

{{receipt:segmenter}}

Did you put the unpaired one last? Most people do. Fewer expect how *good* it is. It never saw a correct pair unless the random move happened to do nothing, and it still overlaps the truth by {{m:segmenter:image_only_mean_iou}}. Blobs near the middle of a picture cover much of the same ground after a flip, and color does the rest. No error, no crash, a respectable score, and a bug that costs you every good edge. If your segmenter is stuck at "not bad", draw ten training pictures with their masks on top, exactly as the network receives them.

**Without skips**, IoU drops from {{m:segmenter:standard_mean_iou}} to {{m:segmenter:no_skips_mean_iou}}. You might call that a tie. The exact boundary score drops from {{m:segmenter:standard_boundary_f1_exact}} to {{m:segmenter:no_skips_boundary_f1_exact}}. The network still knows where the object is, and no longer where it ends, which is what the skips were for. Both versions have the same number of parameters.

**Without Dice**, little changes. IoU is {{m:segmenter:bce_only_mean_iou}}. The exact boundary score is a little lower on average, but the worst of the five standard runs ({{m:segmenter:standard_boundary_f1_exact_min}}) lost to the worst of these ({{m:segmenter:bce_only_boundary_f1_exact_min}}). The usual warning is that plain cross-entropy may learn to answer "background" everywhere. On these pictures it does not. The third exercise tries harder.

<a id="a-mask-contains-a-box"></a>
## A mask contains a box

Train the segmenter on the one-object pictures as well, and both models can be asked both questions:

```bash
python examples/tiny-ml/train_segmenter.py --data data/one-object --out runs/one-mask
python examples/tiny-ml/box_or_mask.py --detector runs/box --segmenter runs/one-mask \
  --data data/one-object --out runs/box-or-mask
```

{{receipt:box-or-mask}}

Draw a box around the predicted mask, and it is far better than the box from the network that was trained on boxes. The segmenter had 16,384 labeled pixels per picture to learn from, and the detector had five numbers. It also worked at full resolution. The other direction is hopeless: fill in the *perfect* box, and as a mask it scores {{m:box-or-mask:mask_from_box}}, because a third of the box is desk.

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

Boundary F1 as computed here is the fraction of predicted outline pixels near the true outline, and the fraction of true outline pixels near the predicted one, combined as in {{ch:evaluation}}. *Near* means within a square of so many pixels. State the tolerance whenever you state the score. A related measure called Boundary IoU was proposed for the same reason and gives different numbers. [M08](#source-m08)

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

- Split by scene or session, then cut into crops, never the other way round. {{Ch:data}} shows what the wrong order does
- Leave unlabeled pixels out of the loss. Calling them background teaches the network that they are
- Include pictures with nothing in them, and the sizes, holes and touching objects you will meet
- If thin parts get lost, try a higher resolution before a deeper network

<a id="when-a-detector-or-pretrained-segmenter-is-the-right-next-step"></a>
### When to stop building your own

Our detector finds one object. For several objects per picture, start from a pretrained detector or instance segmenter. The torchvision tutorial fine-tunes one on a small dataset. [M10](#source-m10) Three habits from this chapter carry over: look up the box convention (torchvision's detectors take pixels as `[x0, y0, x1, y1]` and reserve label 0 for the background), give empty images a floating-point boxes tensor of shape `(0, 4)` and an empty integer labels tensor of shape `(0,)`, and check which score a published number uses. **Average precision** at IoU 0.5 and the average over stricter bars, which the COCO benchmark uses, are different numbers for the same model. The license of the code does not cover the weights. [M11](#source-m11)

A defect report can name a scratch without showing you where it is. In {{ch:multimodal-training}}, swap the pictures to check whether the report used the pixels at all.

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
