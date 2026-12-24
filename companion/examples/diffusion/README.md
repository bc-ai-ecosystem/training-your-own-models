# Learn to turn noise into data

Three projects, from the smallest to the largest. All commands run from the companion folder.

## Two crescents (CPU, under a minute)

Every part of a diffusion model on points in a plane, where you can see it work and see what happens when two parts disagree.

```bash
python examples/diffusion/diffusion_2d.py learn --out runs/learn
python examples/diffusion/diffusion_2d.py contract --out runs/contract
```

## A tiny sound generator (GPU)

Half-second thumps, pings and hisses from a model that starts from random weights. The script makes the sounds, so there is nothing to download.

```bash
python examples/diffusion/make_tiny_sfx.py --out data/tiny_sfx
python examples/diffusion/tiny_audio_ddpm.py --help        # train, sample, evaluate
python examples/diffusion/audit_audio.py --help            # compare generated clips with real ones
```

## A style adapter for an image generator (GPU, first run downloads about 2.5 GB)

SD-Turbo learns the paper-card style from 192 drawn cards. Only a small LoRA adapter changes.

```bash
python examples/diffusion/make_image_cards.py --out data/papercards
python examples/diffusion/check_image_data.py data/papercards
python examples/diffusion/train_image_lora.py --data data/papercards/train --out runs/cards
python examples/diffusion/evaluate_image_grid.py --loras runs/cards/step-* --out runs/cards-val
python examples/diffusion/tally_scores.py runs/cards-val     # after you filled in blind.csv
python examples/diffusion/evaluate_image_grid.py --loras runs/cards/step-1000 --out runs/cards-test --final-test   # once
```

Expected result: the paper, frame and stitches arrive, also on objects that are not in the training set. Train longer and they also turn up on prompts that never asked for them.

The base model is under the Stability AI Community License: free for research, personal use and companies under its revenue limit, with registration for commercial use. An adapter trained on it falls under the same terms. The small autoencoder, TAESD, is MIT.

| File | What it does |
|---|---|
| `make_image_cards.py`, `check_image_data.py` | Draw the cards; check captions, sizes and groups |
| `train_image_lora.py` | The training loop |
| `sample_image_lora.py` | One picture, with or without an adapter |
| `evaluate_image_grid.py` | The same prompts and seeds for every model; contact sheet, nearest training cards, blind scoring sheet |
| `tally_scores.py` | Joins your blind scores to the model names |
| `image_run_manifest.py` | Refuses an adapter on the wrong base |

## Tests

```bash
cd examples/diffusion && python -m unittest
```

They run on a CPU in seconds.
