<a id="project-locate-one-object-with-a-box"></a>
# Project: predict boxes, masks and outlines

<a id="what-detection-adds-to-classification"></a>
## What detection adds to classification

An image classifier answers what kind of image it sees. A detector also answers where a target is. Common application patterns include locating a part before measurement, proposing a crop for another model, finding an object in a fixed inspection station, and reporting an empty scene without inventing a detection. A downstream application still decides what to do with the box.

This project trains an original small CNN to detect at most one foreground object. It returns a probability that an object is present and one enclosing rectangle. It deliberately does not solve crowded multi-object scenes, identify individual overlapping instances, or generate a variable-length list of classes and boxes. Those require a more capable detector and appropriate annotations. This bounded project teaches the complete data-to-box path before you study those systems.

The model is small and trained from scratch. Its usefulness comes from the tightly scoped synthetic task, not from a pretrained historical architecture. You can replace the synthetic examples with a similarly bounded real inspection task only after reviewing whether the representation, labels, and input variation match.

<a id="make-boxes-from-masks-without-changing-the-meaning"></a>
## Make boxes from masks without changing the meaning

Open a fresh terminal at the companion root, enter examples/tiny-ml, and activate the neural environment installed in the image-classification project. If you skipped that project, complete its explicit torch and torchvision installation block first.

```bash
cd examples/tiny-ml
source .venv-neural/bin/activate
python make_shapes.py --out data/one-object --size 128 \
  --train 256 --val 64 --test 64 --seed 51 \
  --max-objects 1 --empty-probability 0.20
python detector_common.py
```

The generator writes an RGB image and binary mask for each example. A binary mask is a same-sized image whose background pixels are 0 and foreground pixels are 255; it records where the target exists. About twenty percent are empty by the generator's sampling rule; the exact split counts vary. Every nonempty image contains at most one generated object. The training, validation, and test sets use separate seeds. Their simple distribution is a teaching fixture, not evidence of robustness to real photographs.

A positive mask becomes a bounding box. Find the minimum and maximum foreground x and y coordinates. The maximum edge is one pixel beyond the largest included coordinate, making it exclusive. Divide x coordinates by image width and y coordinates by image height. A box [0.2, 0.2, 0.7, 0.6] therefore spans those fractions of the original image dimensions.

An empty mask has objectness target zero. Its placeholder box is ignored by the localization loss. Teaching the model that every image contains an object would produce a poor empty-scene behavior. The generator's max-objects setting is saved in the manifest, and the trainer refuses data not explicitly generated for this one-object contract.

If you derive one box from a mask containing several disconnected objects, you obtain one box around their union. That is a region-extent task, not ordinary instance detection. Do not make that substitution silently. The supplied detector uses max-objects 1 precisely to keep the target meaning clear.

<a id="why-the-network-retains-a-spatial-grid"></a>
## Why the network retains a spatial grid

The input is an RGB tensor [3, 96, 96] after bilinear resizing and scaling pixel values to [0,1]. Three convolution/ReLU/pooling stages produce 16, 32, and 64 feature channels. A 4 by 4 pooled grid is retained and flattened before the output layer. Unlike a global average over the entire image, this retains coarse information about where features occur.

Direct layer-shape arithmetic gives 28,709 trainable parameters; the program records the authoritative runtime count. This is intentionally tiny, so the first challenge is correct data and output semantics rather than filling GPU memory.

The head emits five values. One is an objectness logit. Four are transformed to values between zero and one and arranged as ordered lower and upper x/y corners. Ordering ensures the decoded rectangle has nonnegative width and height. It does not guarantee that the rectangle is correct.

This architecture needs varied object locations, sizes, backgrounds, and empty scenes. If every target were centered, the network could learn a constant box rather than localization. If every positive had one background color and every negative another, it could detect the background. The synthetic generator varies nuisance conditions while preserving a learnable foreground cue.

For a real task, collect separate acquisition sessions and keep images of the same physical object together when splitting. Include the sizes, viewpoints, and absences that deployment will encounter. A one-object architecture is appropriate only when the application's field of view genuinely enforces that constraint.

<a id="two-losses-teach-two-outputs"></a>
## Two losses teach two outputs

Objectness uses binary cross-entropy on the raw logit. Localization uses smooth L1 loss between predicted and target normalized box coordinates, only on positive examples. The total is objectness loss plus five times localization loss. Five is an explicit balancing choice for this teaching problem, not a universal detection constant.

This differs from classification's one class label per image and segmentation's one class label per pixel. The desired output representation determines what supervision is needed and where the loss applies. A box label is cheaper than a pixel mask for many real tasks, but it does not teach the precise outline inside the rectangle.

The optimizer is AdamW with learning rate 0.001, weight decay 0.0001, and the usual beta defaults of 0.9 and 0.999. Gradient norm is clipped at 1.0. The reference runs in FP32 on both CPU and CUDA. The seed is 42. These choices make the small experiment inspectable; tune on validation only if you replace its data.

<a id="train-save-and-evaluate"></a>
## Train save and evaluate

```bash
python train_detector.py --data data/one-object \
  --out runs/one-object-cpu --epochs 2 --batch-size 8 \
  --lr 0.001 --device cpu

# After the smoke test, a separate GPU experiment
python train_detector.py --data data/one-object \
  --out runs/one-object-gpu --epochs 15 --batch-size 16 \
  --lr 0.001 --device cuda
```

The CPU run is a short correctness pilot. A compatible CUDA setup can run the same computation on the GPU. The trainer refuses unavailable CUDA rather than silently falling back. It refuses a nonempty output directory so an old artifact cannot be overwritten by a different experiment.

--epochs controls complete passes over training images. --batch-size controls concurrent images per update. --lr controls update scale. --data locates the immutable split directories and manifest. --out identifies a fresh run. --device chooses the execution target. Input size, feature widths, box-loss weight, class mapping, threshold, data hashes, and numeric policy are saved explicitly.

The checkpoint with the lowest validation objective becomes best.pt. config.json contains the architecture identity, foreground class name, preprocessing, box convention, and threshold. metrics.json contains the epoch history and final held-out test results. These files form one inference artifact and must stay together. This small trainer intentionally does not implement optimizer resume; use a new run for a new experiment.

Evaluation reports mean IoU over all positive images, detection precision and recall requiring IoU at least 0.5, and false-alarm rate on empty images. A positive image with a high objectness score but the wrong box is an incorrect detection. The IoU threshold and objectness threshold are different: one measures geometric agreement; the other decides whether to emit a box. The default objectness threshold is a teaching choice of 0.5, not a calibrated production threshold.

<a id="load-on-cpu-and-gpu-with-a-fresh-image"></a>
## Load on CPU and GPU with a fresh image

Generate a separate small set that is not used for fitting or model selection:

```bash
python make_shapes.py --out data/one-object-fresh --size 128 \
  --train 1 --val 1 --test 1 --seed 999 \
  --max-objects 1 --empty-probability 0

python predict_detector.py runs/one-object-gpu \
  data/one-object-fresh/test/images/00000.png \
  --device cpu --overlay outputs/detection-cpu.png

python predict_detector.py runs/one-object-gpu \
  data/one-object-fresh/test/images/00000.png \
  --device cuda --overlay outputs/detection-gpu.png
```

The inference script loads config.json and the trusted tensor state, reconstructs the network, applies the saved RGB/96-pixel preprocessing, enters evaluation mode, and moves the model and input to the selected device. It returns objectness probability and, when the threshold is met, the class name and box in original-image pixel coordinates. The optional overlay draws that box on the original image.

Both CPU and GPU use FP32 here. Small numerical differences are possible, so compare probabilities, boxes, and threshold crossings before claiming equivalence. A tiny single-image workload may not run faster on the GPU once transfer and launch overhead are included. Measure your actual latency and batching pattern.

<a id="check-what-succeeded-and-what-remains-untested"></a>
## Check what succeeded and what remains untested

During book preparation, the one-object dataset generator was executed, mask-to-box and empty-mask conversions were tested, and numerical IoU/detection-metric assertions passed. All new Python files compiled. PyTorch training and inference were not executed in the authoring environment, so no detection quality, GPU speed, or memory measurement is claimed.

Before a larger run, inspect several images and their derived boxes. Overfit a handful of clean examples, save and reload, then test an empty image and a fresh positive. If the model always emits a central box, inspect positional variation and the retained spatial grid. If it finds objects but returns poor boxes, inspect coordinate order, normalization, image resizing, and localization-loss weight.

The next segmentation project predicts a detailed mask rather than a rectangle. Keep that distinction concrete: a good enclosing box can contain much background, and a good class prediction says nothing about boundaries.

<a id="project-predict-a-mask-then-extract-an-outline"></a>
## Project predict a mask then extract an outline

Now the input is still an image, but “what kind of image is this?” is no longer enough. You want the foreground's shape. The output must retain spatial information.

The synthetic exercise draws irregular foreground regions, occasional holes, varying illumination, and noise. It deliberately supplies a learnable color cue. Open a fresh terminal at the companion root, run `cd examples/tiny-ml`, and activate the neural environment you checked in the image-classification project. If you skipped that project, complete its explicit installation block first. Then run:

```bash
python make_shapes.py --out data/shapes --size 128 \
  --train 256 --val 64 --test 64 --seed 42
python mask_metrics.py
python train_segmenter.py --data data/shapes --out runs/segmenter-smoke \
  --epochs 1 --batch-size 2 --width 16 --device cpu
# After checking save and reload, use a new longer run:
python train_segmenter.py --data data/shapes --out runs/segmenter \
  --epochs 15 --batch-size 8 --width 16 --device cpu
```

For an installed compatible GPU environment, replace the last command's device with `--device cuda --amp`. Begin with a one-epoch smoke run and inspect the saved images before spending time on a longer run. The generator and mask-metric unit checks were executed on CPU; the neural training command was not executed in the authoring environment.

<a id="classification-detection-semantic-segmentation-and-instances"></a>
## Classification detection semantic segmentation and instances

These outputs are not interchangeable:

- **Classification:** one label or set of labels for the whole image
- **Object detection:** an object class and a bounding box for each detected object; it localizes objects approximately
- **Semantic segmentation:** a class at each pixel; two touching objects of the same class may form one region
- **Instance segmentation:** a separate mask and identity for each object, even when neighboring objects share a class
- **Contour extraction:** convert an existing region boundary into a curve or polygon; this is often postprocessing of a mask

A box says where an object lies, not which pixels belong to it. It cannot recover an exact silhouette by itself. Semantic segmentation also cannot guarantee separate identities for touching foreground objects. If you need to count overlapping identical parts, label instances and choose an instance-capable model or a justified separation procedure.

The exercise is binary semantic segmentation: target values are background 0 and foreground 1. Files encode them as 0 and 255, but the dataset loader converts them back to floating-point 0 and 1. Each batch's target shape is `[batch, 1, height, width]`. The one-channel model output has the same shape, containing logits rather than binary masks.

<a id="a-tiny-encoder-decoder-with-skip-connections"></a>
## A tiny encoder decoder with skip connections

`TinyUNet` downsamples twice to learn broader context, then upsamples twice to return to the original resolution. At each upsampling stage, a **skip connection** concatenates higher-resolution features from the encoder. These features help retain location information lost during downsampling. This is a deliberately smaller U-Net-like teaching network, not a reimplementation of the original paper's exact architecture. [M07](#source-m07)

At width 16, the channel progression is 16, 32, and 64. `--width` scales that capacity. Doubling width roughly quadruples many convolution weight and compute costs because both input and output channel counts grow. Increasing image width and height together increases pixel count quadratically. Training memory also stores intermediate activations and gradients; a small parameter count does not imply small high-resolution activation memory.

Bilinear upsampling uses `align_corners=False`, and its target size comes from the corresponding skip tensor. This makes tensor sizes match rather than relying on a fragile assumption about division rounding. The final 1 × 1 convolution maps features to one foreground logit per pixel.

<a id="what-a-segmentation-architecture-needs-from-its-labels"></a>
## What a segmentation architecture needs from its labels

The scratch network needs aligned pixel labels, not only image-level class names or bounding boxes. A box-supervised task requires a different method; pretending every pixel inside a box is foreground teaches a different target. A pretrained encoder can reduce the amount of visual feature learning, but it does not supply your target's boundary convention. Fine structures, touching objects, holes, and difficult backgrounds must appear in labeled examples if they matter in deployment.

More layers may enlarge the receptive field but cannot recover omitted labels or distinguish instances when all instance identities were collapsed into one semantic mask. Higher resolution is often a more appropriate experiment than a much deeper network when the failure is a narrow edge. Estimate data needs through learning curves and labeled error slices, with independent scenes as the counting unit.

<a id="choose-a-pixel-loss-that-does-not-reward-empty-predictions"></a>
## Choose a pixel loss that does not reward empty predictions

The example adds two terms:

```text
loss = binary_cross_entropy_with_logits(logits, target)
       + mean_per_image_soft_dice_loss
```

Binary cross entropy penalizes incorrect pixel-level probability assignments. Its logits variant combines the sigmoid and logarithmic calculation stably. **Soft Dice** uses probabilities to measure foreground overlap before thresholding. In the script:

```text
Dice = (2 × sum(probability × target) + 1)
       / (sum(probability) + sum(target) + 1)
Dice loss = 1 − Dice
```

The sums are per image, then averaged. The smoothing constant 1 keeps empty and tiny regions numerically manageable. It influences the loss more strongly for tiny objects; it is not a physical constant. Equal weighting of BCE and Dice is a starting choice. If foreground is extremely rare, compare suitable class weighting or focal-style objectives, but judge the result on actual foreground and boundary errors rather than the loss value alone. [M05](#source-m05)

An all-background prediction can have excellent pixel accuracy when only 1% of pixels are foreground. Always include foreground overlap, empty-image behavior, and small-object errors. Include genuinely empty images in training and evaluation if the deployed camera will encounter them.

For K mutually exclusive semantic classes, use K logits per pixel and integer target maps with values from zero to K−1. For overlapping labels, use independent binary channels instead. If some pixels are unlabeled, mask them out of the loss; do not silently relabel them as background.

<a id="keep-image-transformations-and-targets-aligned"></a>
## Keep image transformations and targets aligned

The dataset applies the same random horizontal flip and 90-degree rotation to image and mask. A transform applied to only one of them creates supervision for the wrong pixels. If you resize a categorical mask, nearest-neighbor interpolation preserves class IDs; bilinear interpolation invents fractional labels unless that soft-label behavior is explicitly intended. For an image, continuous interpolation is usually appropriate.

Real segmentation datasets require a labeling convention: does an outline include anti-aliased edge pixels, shadows, transparent regions, holes, and occluded sections? Are you labeling visible extent or inferred complete shape? Two annotators may disagree even when both are careful. Measure disagreement on a small independently labeled subset before demanding one-pixel model accuracy.

Split by original scene, video, subject, or acquisition session before making patches. Crops from the same original image should not leak across train and test. A giant image cut into thousands of adjacent tiles is not thousands of independent scenes.

<a id="high-iou-is-not-exact-outline-accuracy"></a>
## High IoU is not exact outline accuracy

**Intersection over union**, or IoU, is overlapping foreground area divided by foreground area covered by either prediction or target. It is useful, but it is area-based. A one-pixel displacement of a 96 × 96 square gives IoU about 0.979. In an executed metric check, its exact-pixel boundary F1 was only 0.50. An application that needs a precise cutting outline should not call that “98% correct boundary.”

The supplied `mask_metrics.py` reports both IoU and a symmetric boundary F1. It extracts boundary pixels, measures how many predicted boundary pixels fall within a tolerance of a true boundary, measures the reverse fraction, and combines the two. Tolerance 2 means a two-pixel neighborhood under a square, Chebyshev-distance structuring element. This is not Euclidean distance and is not the paper's separately defined Boundary IoU metric. Both-empty masks score one; exactly one empty mask scores zero. Report that convention because datasets with many empty images can inflate mean scores. The Boundary IoU paper explains why boundary-sensitive evaluation complements regional overlap. [M08](#source-m08)

For a real outline product, report error in the coordinate system that matters: original-image pixels, millimeters after calibration, or another physical unit. Add boundary distance summaries, small-object stratification, and checks for disconnected fragments and holes when relevant. A large region can dominate an aggregate metric while a narrow critical feature is missing.

<a id="from-probability-map-to-polygon"></a>
## From probability map to polygon

After training:

```bash
python predict_segmenter.py runs/segmenter/best.pt my_image.png \
  --out prediction --threshold 0.5
python contours.py prediction/mask.png --epsilon-px 1 \
  --out prediction/contours.json
```

Add `--device cuda` to `predict_segmenter.py` for GPU inference; the default is CPU. Both load the same state dictionary and saved width, convert the image to RGB float32 divided by 255, run evaluation/inference mode, sigmoid the output, and apply the requested threshold. The CUDA path moves inputs and weights to CUDA and returns the mask to CPU for PNG writing. Both inference paths remain FP32; the training `--amp` setting does not force inference precision.

The first script writes a probability visualization and binary mask at original input resolution. It does not resize the image. Very large images can therefore need substantial RAM; use a validated tiled strategy if required. The contour script requires OpenCV and was syntax-checked only; it is an optional downstream recipe, not a dependency of training.

Contour extraction uses `RETR_TREE` so the hierarchy can preserve holes, and `CHAIN_APPROX_NONE` before optional polygon simplification. Each output contour stores x/y points plus parent/child hierarchy. `epsilon-px=1` is the polygon approximation tolerance in mask pixels. It controls geometric simplification, not the neural model's uncertainty. Raising it removes vertices and can erase important details. `RETR_EXTERNAL` would discard interior holes. [M09](#source-m09)

A practical pipeline is probability map → threshold → optional validated cleanup → contour extraction → optional simplification → coordinate mapping. Threshold, minimum component size, hole filling, and smoothing are model-selection choices: tune them on validation, then freeze them before final testing. Blind hole filling is wrong for objects that genuinely have holes. Keeping only the largest component is wrong when multiple objects are legitimate.

If you resized, padded, or cropped an image, undo that geometry when returning the contour to the caller. A perfect mask in the wrong coordinate system is still a wrong result. A segmentation network also cannot restore subpixel detail that was destroyed by a low-resolution input.

<a id="understand-the-segmentation-controls-and-artifacts"></a>
## Understand the segmentation controls and artifacts

| Control | Default | Purpose |
|---|---:|---|
| generator `--size` | 128 | Image side length; at least 32, divisible by four |
| generator `--train/--val/--test` | 256/64/64 | Independently generated examples in each split |
| `--seed` | 42 | Reproducible generator or training random state |
| training `--epochs` | 15 | Maximum passes through training images |
| `--batch-size` | 8 | Images contributing to each update; lower first if out of memory |
| `--width` | 16 | Base number of feature channels |
| `--lr` | 0.001 | AdamW learning rate |
| `--weight-decay` | 0.0001 | Decoupled weight regularization |
| `--device` | cpu | CPU or CUDA execution |
| `--amp` | off | CUDA FP16 autocast plus gradient scaling; supported only with CUDA here |
| inference `--threshold` | 0.5 | Probability cutoff for foreground |
| contour `--epsilon-px` | 1 | Polygon simplification tolerance |

The loop zeroes gradients, runs the forward pass, computes the loss, backpropagates, clips the gradient norm to 1, and updates with AdamW. In AMP mode, it unscales gradients before clipping. PyTorch's current namespace for the pinned API is `torch.amp.GradScaler`; the example avoids older deprecated `torch.cuda.amp` calls. [M12](#source-m12)

`best.pt` holds the lowest-validation-loss state dictionary and network width. `metrics.json` contains configuration, parameter count, training history, test metrics, elapsed time, and peak allocated CUDA memory if applicable. Eight input/probability/prediction/target groups support visual inspection. Allocated CUDA memory is not the complete device footprint; compare it with system-level observations before claiming a fit.

Training examples are procedural and much simpler than real camera data. Their purpose is to expose tensor shapes, paired transforms, output decoding, and evaluation. A strong synthetic score does not establish robustness to new lenses, reflections, clutter, textures, occlusion, or unknown classes.

<a id="when-a-detector-or-pretrained-segmenter-is-the-right-next-step"></a>
## When a detector or pretrained segmenter is the right next step

If your requested output is a class and rectangle for each object, use a detector. If it is a separate mask for each object, use an instance segmenter. The official torchvision detection tutorial demonstrates the dataset contract and fine-tuning a Mask R-CNN model; its example dataset is educational, not an automatic commercial data license. [M10](#source-m10)

A custom detection sample returns an image and a target dictionary containing boxes in `[x_min, y_min, x_max, y_max]` format, labels, and, for instance segmentation, per-instance masks. Preserve the model's conventions: torchvision detectors reserve label zero for background. Empty scenes need valid empty tensors, not invented background boxes. Detection training usually returns a dictionary of losses; sum the intended components and inspect each rather than assuming it behaves like image classification.

`fasterrcnn_mobilenet_v3_large_320_fpn` is an official compact-backbone option for a box-detection experiment. The API is versioned and the detection module's stability warnings should be read before production use. Start with a very small batch and representative resolutions on a 24 GB GPU; proposal counts and image content affect memory. Review pretrained-weight terms independently of the permissive torchvision source-code license. [M25](#source-m25) [M11](#source-m11)

Detection average precision depends on class, confidence ranking, and matching at specified IoU thresholds. AP at IoU 0.5 is not equivalent to COCO-style AP averaged over multiple thresholds, and neither proves exact edges. For segmentation transfer learning, a small pretrained encoder can be useful; retaining its normalization and adapting its output head is essential. Compare a frozen encoder, partial fine-tuning, and the scratch baseline before increasing model size.
