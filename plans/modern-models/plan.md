# Choosing, comparing and deploying modern models

**Status — M1 through M4 verified locally.** Companion revision `c29d0478332e045e2b05e6bbe8c133602a5233fa` contains the seven projects, independent package and worksheet. Book build `535d235` contains the rebuilt site, PDF, manuscript and ZIP. The later [Experimental Workshop](../workshops/plan.md) adds six investigations and updates the book build.

**Objective.** Give readers a repeatable way to choose a model on one 24 GB GPU. Start with the cheapest credible method, measure the benefit of each change and explain when to keep the simpler system.

**Original comparison.** The [companion repository](https://github.com/MrScripty/training-your-own-models-companion) holds the training scripts. M1 uses revision `b444bff`. See [the chapter](../../source/chapters/model-selection.md), [receipt](../../evidence/receipts/routing-comparison.json) and [paired predictions](../../companion/examples/model-selection/predictions.csv). LFM2 won validation. Its test gain of 0.048909 missed the promised 0.05. Retain TF-IDF for this exercise. The test winner is a candidate for a fresh study.

**Language probes.** Companion revision `6e44b6e` contains `projects/language-adaptation/receipts/templates.json`. All twelve teacher-forced examples preserved their answer and stop under the 256-token limit. The 128-token check rejected SmolLM2. An isolated CPU installation reproduced the audit. Both initial Tuldok projects passed definition checks. Companion `c0a1245` records a separate managed router replay. Three steps ran, all three were reused, and editing the tracked preparation helper rebuilt all three. Both builds matched every saved validation probability.

**Completed experiments.** Revisions below belong to the companion. The book includes smaller offline replays in `companion/examples/studies`. They recompute scores from saved predictions. They do not rerun training.

| Study | Evidence | Decision |
|---|---|---|
| Language | Validation `e07f600`, test `1013c70` | Every adapted fit matched all 48 test notes. Same templates, six held-out jobs. Use costs and fresh writers to break the tie. The three planned families were accessible. No additional Gemma trial. |
| Vision | Validation `929bb0a`, test `f69ef59` | Only the small-label ViT comparison cleared validation. Its test improvement fell below five F1 points. |
| Reports | Validation `a75c855`, test `d9abf76` | Both seeds falsely held the same intact washer. Require a photo and retain the classifier as the cheap alternative. |
| Retrieval | `12dd0c0` | MiniLM and Qwen passed all floors. Code lookup remains separate. Every fusion lost plain-language hits. |
| Drawing | Shuffled sheet `ad67b14`, marks `dd75ead` | Z-Image-Turbo passed the cutout rule. One AI review and CPU offload limit interpretation. No transfer of SD weights or training code to Z. |
| Efficiency | Validation `718a16c`, test `240e242` | Different budgets favored different adapters. The shared card accommodated every Qwen fit. Neither imitation recipe improved on direct CPU training. |
| Serving | `1a9055d` | Three MiniLM vectors matched at every coordinate through the private Pumas v0.9.1 CPU sidecar. No public gateway or desktop validation. |
| Independent | Package `d17d825`, decision `5fba7c7` | The exported router sent an unrelated job question to delivery. Retain manual review. |

**Publication order.** [Companion PR 1](https://github.com/MrScripty/training-your-own-models-companion/pull/1) preserved the individual experiment commits. The cited companion revisions were verified on its main branch before submitting the book. GitHub Pages serves the expanded second edition from the book’s main branch under `docs/`.

## Where the lessons fit

Keep the introductory sequence and current companion download working. Add a practical comparison section after the architecture lessons and before the independent project. Extend existing chapters where they already teach the method. Each row names the source file under `source/chapters/` and the matching directory under [companion projects](https://github.com/MrScripty/training-your-own-models-companion/tree/main/projects). The table below preserves the original brief.

| Proposed lesson or revision | Companion project and files to create | Reader’s decision and evidence |
|---|---|---|
| New `model-selection.md`, link from `decisions.md` | `model-selection/` with prepare, fit, evaluate and model configurations | Compare a majority rule, TF-IDF logistic regression, ModernBERT, Qwen3 and LFM2 on identical cases. Choose by macro F1 subject to calibration, latency and memory limits. |
| New `cross-family-adaptation.md`, extend `adapters.md` and `architectures.md` | `language-adaptation/` with prompt rendering, training, scoring and family configurations | Test Qwen3, SmolLM2 and hybrid LFM2 against their untouched versions. Inspect masks, adapter targets, exact fields, retention and token budgets. Consider Gemma if accessible. |
| Extend `image-classifier.md` | `vision-transfer/` with data preparation, feature extraction, training and scoring | Compare MobileNetV3, DINOv2 and supervised ViT across label budgets. Match updates and inspect crops before attributing gains to features. |
| New `multimodal-training.md`, link from `spatial-outputs.md` | `multimodal-training/` with paired images and reports, renderer, trainer and evaluator | Try Qwen3.5-0.8B for defect reporting. Shuffle and remove images to expose text shortcuts. Score invented defects separately. |
| Extend `retrieval.md` | `retrieval/` with corpus index, ranker and query-level evaluator | Test lexical, MiniLM, BGE, Qwen3-Embedding and fused retrieval. Require minimum recall by query type and report index cost. |
| Extend `image-adapter.md` | `image-generation/` with held-out prompt list, sampler and evaluation sheet | Compare SD-Turbo with a compatible newer generator. Separate prompt adherence, diversity, copying checks and runtime. |
| New `efficiency-benchmarks.md`, link from `memory-and-compute.md` | `efficiency-benchmarks/` with measurement scripts, profiles and summaries | Compare full training, LoRA and QLoRA at matched quality targets. Account separately for the teacher in distillation. Record failures to fit. |
| Extend `tools.md` with a Tuldok walkthrough | `model-selection/project/` then optional definitions in each study | Reproduce a Python comparison from committed sources. Change one tracked helper and verify the affected steps run again. |
| Extend `shipping.md` with Pumas Library | Add `efficiency-benchmarks/serve_check.py` and a runtime compatibility record | Verify a supported operation and revision. Compare direct and served outputs on the same inputs. Document unsupported exports. |
| Extend `independent-project.md` | Add `docs/independent-project.md` and a reusable decision worksheet | Choose a model under a concrete budget. Deliver a runnable package, an abstention or fallback rule, a failure example and a replay record. |

## Ownership and publication

The companion owns runnable projects, environments, split manifests, tests and optional Tuldok definitions. Follow its [experiment guide](https://github.com/MrScripty/training-your-own-models-companion/blob/cf9e82d/docs/experiments.md). A normal Python path must work without Tuldok or Pumas. Keep model files and restricted data outside Git.

The book owns exposition, exercise answers, curated receipts and figures. Follow [the editing guide](../../source/EDITING.md). For each lesson update `source/book.json` when adding a page, the matching `source/answers/` entry, citations, model table and verification record. Import reviewed evidence under `evidence/receipts/` and `evidence/curves/`. Pin the tested companion revision for publication. Keep historical runs labeled. Review the complete path from data to served output before adding deployment claims.

## Milestones and acceptance

All four local milestones passed. A completed experiment can end with a decision against deployment.

| Claim | Deliverable | Verification and environment |
|---|---|---|
| M1 | Reproducible selection comparison | Satisfied. The split replay matched twice. The validation choice was committed before test at companion revision `ddc6ce0`. [Standalone CPU replay](../../companion/examples/model-selection/recheck.py) agreed with all five scores. |
| M2 | Language, vision, retrieval, image and multimodal studies | Complete. The study table above links validation choices, held-out outcomes and limits to companion revisions. |
| M3 | Efficiency, tracking and serving | Complete. One shared GPU, a managed Tuldok trial and a separate live Pumas embedding comparison. |
| M4 | Integrated lessons and independent project | Complete. Two matching site builds and a tested package with an explicit fallback. See the verification record below. |

## Verification record, December 26, 2026

Both repositories were cloned locally without hard links on Linux. The clean book source was `6c35e67` and the clean project source was `c29d047`. The runs used existing Python environments and cached model files. New GPU jobs went through the shared GPU queue.

| Check | Result |
|---|---|
| Companion tests | 38 passed across seven project directories. All seven Tuldok definitions passed with zero warnings. Ran all eleven step commands as ordinary Python checks. |
| Clean CPU repeats | All five router fits reproduced every ordered validation and test probability. All seven retrieval rankings reproduced every gold rank. The three-seed teacher and student comparison reproduced the per-seed accuracies. Rebuilt the portable package and reproduced the twenty-message decision. |
| Optional integrations | Before clean replay, a private Tuldok workspace built three steps, reused them all and rebuilt them after one tracked comment. Verified the two baselines against the recorded digests again from the clean clone. Live Pumas sidecar replay reproduced the saved CPU vectors byte for byte. |
| GPU evidence | Ten language fits plus four baseline settings, 24 vision fits, two multimodal fits plus the base, and two image recipes with twelve outputs each. The clean clone checked archived results, repeated tokenizer checks and regenerated the washer manifest. |
| Book build | Ran `tools/book.py`, `tools/pdf.py` with Chromium, `tools/build.py` and `tools/check.py` in order in each checkout. The two output trees matched byte for byte. The build reported 46 pages, 37 chapters, 84 receipts and 13 labs. |
| Tests and links | Six book Python tests, 14 JavaScript tests and 134 tests in the 18 book example directories with tests passed. The site checker verified 7,884 internal links. Checked relative companion links and 29 distinct web links from companion Markdown and the new Works cited entries. |
| Browser | At each of 320, 375 and 1280 pixels the browser visited 136 pages. No overflow or browser errors. The old retrieval link redirected to the intended section. Seven audio clips returned metadata. |
| Downloads | Verified all nine sizes and SHA-256 checksums, ZIP integrity and all 183 companion members against source. Unpacked the ZIP, replayed model selection and all ten study commands, and reran the study tests. The PDF build warned about the intermediate Chromium trailer's object count. A strict reader decoded all 487 final page streams. Spot-checked the printed image panel and efficiency table. |

### Boundaries

The clean checkout used the tested environments. It did not reinstall every dependency, retrain the GPU grids, repeat the full managed Tuldok workspace setup, serve an adapter through a public gateway, repeat the historical edition's training runs or test other operating systems. Only the two classical routers and their preparation step were run under managed Tuldok. Other definitions were checked and run through their Python commands. The drawing comparison used one AI reviewer and local reference cards. No comprehensive pretraining-corpus or independent human review was possible. See [decisions](issues.md).
