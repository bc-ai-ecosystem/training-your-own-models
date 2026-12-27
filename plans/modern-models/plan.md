# Choosing, comparing and deploying modern models

**Status — Active.** The model-selection chapter, answers, downloadable replay and five CPU runs are complete on the expansion branches. The language and vision validation grids are locked. The live edition remains separate.

**Objective.** Give readers a repeatable way to choose a model on one 24 GB GPU. Start with the cheapest credible method, measure the benefit of each change and explain when to keep the simpler system.

**Current phase — M2.** The [companion repository](https://github.com/MrScripty/training-your-own-models-companion) holds the training scripts. M1 uses revision `b444bff`. See [the chapter](../../source/chapters/model-selection.md), [receipt](../../evidence/receipts/routing-comparison.json) and [paired predictions](../../companion/examples/model-selection/predictions.csv). LFM2 won validation. Its test gain of 0.048909 missed the promised 0.05. Retain TF-IDF for this exercise. The test winner is a candidate for a fresh study.

**Language probes.** Companion revision `6e44b6e` contains `projects/language-adaptation/receipts/templates.json`. All twelve teacher-forced examples preserved their answer and stop under the 256-token limit. The 128-token check rejected SmolLM2. An isolated CPU installation reproduced the audit. Both Tuldok projects passed definition checks. Companion `c0a1245` records a separate managed router replay. Three steps ran, all three were reused, and editing the tracked preparation helper rebuilt all three. Both builds matched every saved validation probability.

**M2 evidence in the companion.** The language grid at `e07f600` covers 240 notes from 30 separate jobs, three adapter families, four baselines and the Qwen full and four-bit comparisons. All ten trained settings matched every validation note. This synthetic task has a ceiling. Inspect retention and costs before drawing conclusions. Vision validation at `929bb0a` favored tuning only for ViT with four objects per class. Replaying those weights on test gave a smaller gain than promised. Keep the frozen head.

**In progress.** Close out held-out language scoring, audit the seven retrieval rankings and check the multimodal processor against the washer images. Image generation, distillation, direct versus served inference, the independent package, lesson integration and clean-reader verification remain open.

## Where the lessons fit

Keep the introductory sequence and current companion download working. Add a practical comparison section after the architecture lessons and before the independent project. Extend existing chapters where they already teach the method. Each row names the proposed source file under `source/chapters/` and the matching directory under [companion projects](https://github.com/MrScripty/training-your-own-models-companion/tree/main/projects). Model names are candidates until verified.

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

M1 is satisfied for this CPU teaching study. M2 is active. M3 and M4 are pending. Check that pinned companion revisions are available to readers before merging the book expansion.

| Claim | Deliverable | Verification and environment |
|---|---|---|
| M1 | Reproducible selection comparison | Satisfied. The split replay matched twice. The validation choice was committed before test at companion revision `ddc6ce0`. [Standalone CPU replay](../../companion/examples/model-selection/recheck.py) agreed with all five scores. |
| M2 | Language, vision, retrieval, image and multimodal studies | Run each project's tests and paired experiments. Check model terms, failures, repeated seeds and budget records. Review the proposed conclusions against each receipt. |
| M3 | Efficiency, tracking and serving | Profile on one card. Run a managed Tuldok replay and a supported Pumas comparison separately. Compare case IDs and outputs within predetermined tolerances. |
| M4 | Integrated lessons and independent project | Follow the reader instructions from a clean checkout. Build book, PDF and site. Run link, unit, lab and browser checks at 320, 375 and 1280 pixels. Verify the companion pin and download checksums. |

No blocker prevents M2 preparation. Revisit scope if access, redistribution, hardware capacity or runtime compatibility prevents a fair comparison. Keep the simplest runnable baseline and document the limitation. Track decisions in [issues](issues.md).
