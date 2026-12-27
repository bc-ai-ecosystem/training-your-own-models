# Replaying the comparison chapters

From the root of the book download run `python examples/studies/recheck.py notes`. Substitute `vision`, `reports` or `search` to score the other panels. Use `python -m unittest discover -s examples/studies` to test the scorer. These commands need no network or model weights.

The cases come from [the companion repository](https://github.com/MrScripty/training-your-own-models-companion) at `d9abf7637175d5e39ec9702082b41e1d346aa2f4`. Look in `projects/` for the fit scripts and the original receipts. The smaller files here retain the data needed to check the decisions.

* `language-adaptation` supplies the generated references, test answers and two-choice checks. Count exact matches after trimming external spaces.
* `vision-transfer` supplies the winning class of each prediction in label order. Compute macro F1 for each seed before averaging.
* `multimodal-training` supplies test text and picture IDs for the paired and altered inputs. A Markdown fence invalidates a JSON response.
* `retrieval` supplies the one-based position of the gold article in each complete ranking plus index array bytes and warm timings.

Replaying a measurement does not repeat training. The full projects include the other checks, including retention, manifest digests and split membership.

For the image panel at companion revision `dd75ead`, run `python examples/studies/recheck.py cutouts`. Each numbered row retains its individual marks, nearest reference, timing and image hash. The pairwise distances come from the full-size samples before the display sheet was made.

At companion revision `c29d047`, run `python examples/studies/decisions.py profiles` to compare Qwen peaks and warm timing. Substitute `students` for the distillation decision, `desk` for the packaged application, `managed` for Tuldok plan counts and validation output digests, or `embedding` to compare every MiniLM coordinate. These commands check saved records. They start no services.
