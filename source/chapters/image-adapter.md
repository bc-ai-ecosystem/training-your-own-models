<a id="project-teach-an-image-generator-a-small-visual-style"></a>
# Project: teach an image generator a small visual style

You want pictures in one house style: cream paper, dark outlines, a stitched border. A public image generator can already draw a mug, a boat and a bicycle, but not like that, and describing the style in the prompt only gets you near it. Training a generator from nothing would take millions of pictures. Teaching an existing one a style takes a few hundred and some minutes, and the hard part is finding out what it really learned.

> **Principle.** A small adapter learns whatever your examples have in common, whether or not you meant it. To see what it learned, ask for things the examples do not contain, and compare with the unchanged model from the same starting noise.
>
> **Use it when** a large model has the general skill and you need a consistent manner. **It misleads when** you judge by pictures of the training objects: a model that copies its training set passes that test perfectly.

This is the diffusion method of {{ch:diffusion-principles}}, with the adapter of {{ch:adapters}}. Neither is explained again here.

It suits work where many answers are acceptable and a person chooses: concept art, icon variations, mock-ups. It does not suit work where an invented detail could pass for evidence, such as medical or forensic pictures. If you need labels, boxes or counts, use the models in the vision part of this book.

<a id="image-project-step-1-create-something-the-model-can-learn"></a>
## Make pictures you are allowed to use

The training set is drawn by a script, so there is no artist to imitate and nobody's permission to ask. Eight objects (house, mug, flower, balloon, boat, fish, tree, lamp) come in four colors, always on cream paper with stitches along the top and bottom. No people appear.

```bash
python examples/diffusion/make_image_cards.py --out data/papercards
python examples/diffusion/check_image_data.py data/papercards
```

That gives 192 training, 24 validation and 24 test cards of 512 by 512 pixels. Open some of them. A caption file, `metadata.jsonl`, sits beside the pictures in each split:

```json
{"file_name": "house_0000.png", "text": "a blue house, rivetpaper style, centered on cream paper", "group": "house-0"}
```

`text` says what is visible and names the style. `group` marks pictures that belong together, such as crops of one original or shots from one session, and the checker refuses a group that appears in two splits.

<a id="image-data-captions-groups-crops-and-masks"></a>
### Captions decide what the style word means

"Rivetpaper style" is not a new word to the model. It is split into pieces the text encoder already knows, and training attaches a look to that combination. What gets attached is whatever the captions leave unexplained. If every picture shows a red mug in the center and no caption says so, then red, mug and center become part of the style.

So describe what varies (object, color, layout), and vary everything you do not want in the style. When you use your own pictures:

- Use only work you made or have clear permission to train on. Do not aim at a living artist's style or a person's likeness.
- Fifty to two hundred pictures that really differ beat a thousand near copies.
- Check pictures after cropping. A wide photo of two people cropped square may show one, under a caption that still says two.
- Do not mirror pictures that contain lettering or have a left and a right that matter.

A mask or an edge map in the folder does nothing by itself. Repainting a region, or following a sketch, needs a model with an input for it.

<a id="image-project-step-2-download-a-fixed-base-and-make-a-baseline"></a>
## Choose a base model, and check where it came from

The base is **SD-Turbo**, a version of Stable Diffusion 2.1 trained further so that it draws in one to four steps instead of dozens [S29](#source-s29). Three things speak for it here. It fits comfortably on the card. It is quick enough to draw a full comparison grid in a minute or two, so you will look at more pictures. And you can read its terms: free for research, personal use and small companies, with registration for commercial use and a revenue limit [S30](#source-s30). An adapter trained on it counts as derived from it, so those terms follow your adapter too.

One thing speaks against it. A model squeezed down to four steps is a less forgiving base than the slower model it came from. What that cost us is in the results below.

The pipeline has three networks, and each has one job:

| Part | Job | Numbers it holds | Trained here? |
|---|---|---:|---|
| Text encoder | Turns the caption into 77 vectors | 340,387,840 | No |
| Denoiser (a U-Net) | Guesses the noise in a compressed picture, given those vectors | 865,910,724 | Only a small adapter beside it |
| Autoencoder | Compresses pixels, and turns the result back into pixels | 2,445,063 | No |

The autoencoder is TAESD, a tiny replacement for the original one [S31](#source-s31). It is not a detail: see below.

> **Where did this file come from?** We first found this model in a repository whose card was still the empty template: no author, no license. That is not a base you should build on. Its configuration named SD-Turbo as the source, so we compared fingerprints. The SHA-256 of the denoiser and of the text encoder match the files in Stability AI's own repository exactly, so its terms apply, and the scripts download from there. A short check turned an unusable file into a usable one. {{Ch:reading-a-model}} shows how to do it.

Draw a picture before you train anything:

```bash
python examples/diffusion/sample_image_lora.py --prompt "a blue house, rivetpaper style, centered on cream paper" --seed 17 --out base-house.png
```

A **seed** fixes the random starting noise. With the same seed, the unchanged model and the adapted one start from the same noise, so the difference between two pictures comes from the adapter. Our script draws the noise on the CPU, so the starting point is the same whichever device does the rest. The finished pixels can still differ slightly between machines.

If the base already gives you what you want, stop here. You do not need an adapter.

<a id="the-latent-autoencoder-and-text-encoder-each-have-one-job"></a>
### What the autoencoder loses, no training brings back

The denoiser never sees pixels. A 512 by 512 color picture has 786,432 numbers. The autoencoder turns it into a 64 by 64 grid with 4 numbers per cell, 16,384 in all: 48 times fewer. The denoiser works on that small grid, called the **latent**.

So encode a real card, decode it, and look: this tests the detail this encoder and decoder preserve together. It sets no upper bound on generation. The evaluation script below saves four such pairs as `round_trip.jpg`. Here the outlines, colors and stitches survive. The fine grain of the paper does not, and flat areas pick up faint blotches. On average a pixel is off by {{m:image-adapter:round_trip}} of the full brightness range.

It also gives a cheap speed-up. Pictures and captions never change during training, so the script encodes each pair once and keeps the results. Keep every latent under the same index as its caption. A cache that stores by position while the loader shuffles will quietly pair a mug with "a blue house".

<a id="u-net-versus-dit-another-architecture-the-same-project-questions"></a>
### U-Net or transformer: the same five questions

The denoiser here is a **U-Net**. It shrinks the grid step by step to see the whole picture, grows it back, and passes fine detail across by shortcuts. Many newer generators use a **diffusion transformer (DiT)** instead, which cuts the latent into patches and lets them exchange information by attention [D06](#source-d06). Neither name tells you what the network was trained to predict. That is the question that matters, and {{ch:diffusion-principles}} turns it into a table. Filled in for this project:

| Part | SD-Turbo with this trainer |
|---|---|
| Data | A 4 by 64 by 64 latent from TAESD |
| Target | The noise that was added |
| Loss | Mean squared error, noise levels drawn evenly from 1,000 |
| Schedule | Signal and noise shares whose squares add to 1, read from the model's own scheduler file |
| Sampler | The model's own Euler sampler, 4 steps, no guidance |

SD-Turbo was built by adversarial diffusion distillation. We use its scheduler settings but choose TAESD, uniform noise levels, noise-prediction squared error and four inference steps for this exercise. [U26](#source-u26)

<a id="image-project-step-3-one-small-training-run"></a>
## Train the adapter

```bash
python examples/diffusion/train_image_lora.py --data data/papercards/train --out runs/cards
```

The loop is the one from {{ch:diffusion-principles}}. Pick four compressed cards. Pick a noise level for each. Mix in that much noise. Ask the denoiser which noise was added, given the caption, and score the answer. The adapter moves; nothing else does. Add `--save-memory` if the card is busy with something else: the script then recomputes parts of the network instead of storing them.

<a id="what-these-image-training-settings-actually-change"></a>
### What the settings change

| Setting | Value | What it does |
|---|---:|---|
| Updates | 1,500 | At four cards each, every card is seen about 31 times, always with new noise |
| Saved adapters | Every 500 | Lets you choose an earlier one. You will want to |
| Rank | 8 | Width of the correction beside each attention matrix |
| Learning rate | 0.0001 | Reached over the first 50 updates |
| Seed | 17 | Order of cards, noise and noise levels |

The loss will not help you much. It averages guesses at all noise levels, and how hard a guess is depends mostly on the level drawn. In our run it went from {{m:image-adapter:loss_first}} in the first 50 updates to {{m:image-adapter:loss_last}} in the last 50, wobbling all the way, while the pictures changed completely. A loss that turns into `nan` tells you something broke. Whether the style arrived, only pictures can tell.

<a id="lora-is-an-update-method-dreambooth-is-a-personalization-method"></a>
### LoRA says how, DreamBooth says what

People ask "LoRA or DreamBooth?" as if you had to pick. **LoRA** is a way to update a model: freeze it and train a small correction. **DreamBooth** is a way to teach one particular subject, such as your own backpack, from a handful of photos tied to a rare word [D07](#source-d07). It often adds the model's own pictures of ordinary backpacks to the training, so that "backpack" does not come to mean yours. You can do DreamBooth with LoRA or without it. Here we teach a manner with a caption for every picture, so we do not need it. The idea of adding ordinary pictures is worth remembering for the results below.

<a id="image-project-step-4-evaluate-adaptation-instead-of-cherry-picking"></a>
## Compare everything from the same starting noise

It is easy to draw thirty pictures and show the best three. So fix the prompts and the seeds before training, draw every one with every model, and look at them all.

The prompts come in four groups, each with its own question:

| Group | Example | What it tells you |
|---|---|---|
| Trained objects | a red house | Did the basics work? |
| New objects | a green bicycle | Did it learn a style, or eight drawings? |
| New count and paper | three red balloons on dark blue paper | Does the prompt still steer the picture? |
| Ordinary prompts, no style word | a photo of a mountain lake | What did the adapter damage? |

<a id="use-the-held-out-folders-in-checkpoint-selection"></a>
### Choose the adapter on the validation prompts

```bash
python examples/diffusion/evaluate_image_grid.py --loras runs/cards/step-* --out runs/cards-val
```

![Seven prompts drawn by the unchanged model and after 500, 1,000 and 1,500 updates. The cream paper, frame and stitches arrive by 500 updates, with murky objects. The objects are clearest from 1,000 updates. At 1,500 the photo of a mug has become a line drawing and the mountain lake has a paper frame.](assets/figures/image-adapter-steps.jpg)

*Validation prompts, always the first of the two seeds. Nothing was picked.*

Read the columns downwards. After 500 updates the paper and the frame are there and the objects are murky. After 1,000 the objects are cleaner. After 1,500 the cards are crisper still, and look at the last two columns: nobody asked for a card there, and the lake has a frame.

The script also writes `blind.jpg`, all pictures in shuffled order with numbers instead of model names, and `blind.csv` with two empty columns: is the object right, color included, and is it a paper card? Fill it in, then run `tally_scores.py`. Scored that way, trained objects were right in {{m:image-adapter:val_500_trained_object}}, {{m:image-adapter:val_1000_trained_object}} and {{m:image-adapter:val_1500_trained_object}} pictures after 500, 1,000 and 1,500 updates. The card style turned up on ordinary prompts in {{m:image-adapter:val_500_plain_style}}, {{m:image-adapter:val_1000_plain_style}} and {{m:image-adapter:val_1500_plain_style}}.

We chose 1,000. These are small counts from one training run, so another seed might favor another step. The reason for the choice is what carries over: the last adapter is not automatically the best, and the training loss would never have told you.

<a id="what-the-image-run-showed"></a>
### Then open the test prompts once

```bash
python examples/diffusion/evaluate_image_grid.py --loras runs/cards/step-1000 --out runs/cards-test --final-test
```

{{receipt:image-adapter}}

![Seven test prompts drawn by the unchanged model and by the adapter. The adapter puts each styled prompt on cream paper with a frame. Its cactus and clock can be recognized, its chair and bell cannot. The two mugs are on cream paper although dark red was asked for, and the photo of a house by the sea has turned into a framed drawing.](assets/figures/image-adapter-test.jpg)

*Test prompts, always the first of the two seeds. The chair, cactus, bell and clock were never in the cards.*

**The style transferred.** Every styled prompt came out as a paper card, new objects included: {{m:image-adapter:adapter_new_style}}. The unchanged model never made one from the same words.

**The drawing got worse.** The unchanged model drew the new objects correctly in {{m:image-adapter:base_new_object}} pictures, the adapter in {{m:image-adapter:adapter_new_object}}. The cactus works, because its parts look like the petals of the flower on the cards. The chair and the bell fall apart. We cannot say how much of that comes from the small training set and how much from a base that has only four steps to draw in.

**The paper stopped listening.** Ask for dark red paper and you get cream. Every card had cream paper and every caption said so. The model had no way to learn that paper color can vary.

**It leaked.** {{m:image-adapter:adapter_plain_style}} ordinary test pictures looked like cards. The forest path lost its strong greens too. If you need both cards and photos, load the adapter only when you want a card.

<a id="did-it-copy-the-cards"></a>
### Did it copy the cards?

A model can pass a style test by handing back its training pictures. So the script shrinks every picture to 64 by 64 and finds the closest training card. The number only means something next to a comparison: real held-out cards, which are certainly not copies, are {{m:image-adapter:held_out_card_gap}} away from their nearest training card on average. The adapter's pictures are {{m:image-adapter:adapter_nearest}} away, and {{m:image-adapter:near_copies}} came closer than a typical held-out card.

![Eight generated pictures above the training card closest to each. The objects sit in the same place with nearly the same outline, but the generated ones have wobbly details and often another color.](assets/figures/image-adapter-nearest.jpg)

*The eight closest pairs from the test. Top: generated. Bottom: the nearest training card.*

This screen flagged no copies. It cannot rule out copying. But look at the pairs. The boat is the card's boat, and the tree is the card's tree. With only eight drawings behind 192 cards, the adapter learned eight templates along with the style. More cards from the same script would not change that. More kinds of object would.

If you find real copies in your own project, remove repeated pictures, stop earlier, and add variety. The check cannot prove that a picture is original. It only finds the ones that are plainly not.

<a id="image-inference-on-gpu-and-cpu"></a>
## Use it

```bash
python examples/diffusion/sample_image_lora.py --lora runs/cards/step-1000 --prompt "a green bicycle, rivetpaper style, centered on cream paper" --seed 17 --out bicycle.png
```

The adapter file is under 7 MB and does nothing without its base. The script checks a fingerprint of the base before loading, because an adapter put on the wrong model often loads without an error and draws rubbish. `--device cpu` works too: one picture took under a minute here on four busy processor cores, loading included. Expect slightly different pixels from a GPU, so compare pictures by eye and not byte by byte. Keep the prompt, seed, base, adapter and number of steps with any picture you may need to make again.

<a id="guidance-belongs-mainly-to-sampling"></a>
### Guidance belongs mainly to sampling

Most image generators have a guidance setting that pushes the picture harder toward the prompt. {{Ch:diffusion-principles}} explains the formula. SD-Turbo was trained to work without it, so this project has nothing to set. If your base does use guidance, choose one value on validation and keep it for the baseline and every adapter. Otherwise you cannot tell what caused a difference.

<a id="image-troubleshooting-and-a-24-gb-decision-ladder"></a>
## When it goes wrong

| What you see | Look at first | Then try one thing |
|---|---|---|
| Out of memory before the first update | Other programs on the card | `--save-memory`, then `--batch 1` |
| The loss is `nan` | Picture values outside the expected range | A lower learning rate |
| Style word seems ignored | Is the adapter really loaded? | The same prompt and seed with and without it |
| Right style, always the same object | Captions that leave the object out | More kinds of object, described |
| Ordinary prompts take on the style | Later adapters are worse | An earlier adapter, or captioned pictures without the style |
| Fine detail always poor | The autoencoder round trip | A better autoencoder; training cannot fix it |

On 24 GB you have room to climb, one rung at a time. This project is the first rung: small base, small adapter. Next comes a larger or slower base with the same cards and the same grid. Read its card for the target it predicts and for its license, because both can differ. Training all weights of the denoiser is the last rung, and it needs a reason. Building a general text-to-image model from nothing on one card is not a rung at all.

<a id="before-you-train-a-second-drawing-model"></a>
## Before you train another adapter

Suppose the customer wants a paper star with a round hole. They do not care about our stitches. Could another unchanged generator do the job?

Use the [companion](https://github.com/MrScripty/training-your-own-models-companion) at `dd75ead`, directory `projects/image-generation`. Keep the four new prompts and three seeds fixed. SD-Turbo uses the tiny decoder above and four sampling steps. Z-Image-Turbo [U40](#source-u40) uses its own decoder and nine scheduler steps. We move its components onto the GPU as needed. Both draw at 512 square with guidance set to zero. The same seed labels a trial. Different samplers and latent grids need not start with the same noise.

Before you read the tally, give each picture two marks. One for the requested shape, count, color and arrangement together. One for a paper cutout on cream without lettering. Ask for one blue boot, two green pears, a red square left of a blue circle or a yellow five-pointed star with a round hole. Require both marks on nine of twelve pictures and at least one success on every prompt.

![Numbered results shuffled across generators. Look for a single boot, two pears, the ordered pair of shapes and a pierced star.](assets/figures/generator-panel.jpg)

From the book download run `python examples/studies/recheck.py cutouts`. The full project keeps a score sheet you can copy and mark for yourself.

{{receipt:paper-panel}}

Number 03 hides the right edge of the square. Give it credit if you think that edge is there. One mark cannot reverse this decision. The price of the better match was a warm median of {{m:paper-panel:z_seconds}} seconds per image against {{m:paper-panel:sd_seconds}}. That includes moving components. We changed entire recipes.

Shrink each picture to 64 square and measure the root mean squared difference of the color values on a zero-to-one scale. Across seeds for the same prompt, the SD recipe varied more, {{m:paper-panel:sd_variation}} against {{m:paper-panel:z_variation}}. A missing square makes quite a difference.

The smallest gaps to the adapter's training cards were {{m:paper-panel:sd_gap}} and {{m:paper-panel:z_gap}} respectively. Neither crossed our inspection threshold of 0.05. This checks only the local cards. We have no such check against everything either generator saw before we got it. We also have no evidence that the SD adapter or its training objective transfers to the other generator.

<a id="exercises-image-adapter"></a>
## Try it

1. A 1,024 by 1,024 color picture goes through the same autoencoder, which makes the grid 8 times smaller on each side with 4 numbers per cell. How many numbers go in, and how many reach the denoiser? How does that compare with the 512 by 512 cards?
2. Remove ", rivetpaper style" from every caption in a copy of the training folder and train again. Predict what happens to "a photo of a mountain lake", then draw it with the same seed.
3. Predict whether giving number 03 the content point changes the release decision. Then consider the training set. Every card has one object, in the middle, on cream paper. Choose one of these three and change the card script so that it varies and the captions say so. Which row of the grid should improve, and which should stay the same?
4. The principle does not need pictures. A company trains a text adapter on 200 friendly letters so that its assistant sounds friendly. All 200 were written to one customer, about late deliveries. What may the adapter have learned? Write three test prompts that would show it.

**Checkpoint.** You can say what each of the three networks does and which one you changed, choose between saved adapters without looking at the test prompts, and name something your adapter learned that you did not ask for.
