> **Copied 2026-10-05.** An archive of the first-edition draft lives in the kk-kb monorepo at [`content/projects/02-bc-ai-ecosystem-nonprofit/publishing/training-your-own-models/`](https://github.com/WalksWithASwagger/kk-kb/tree/main/content/projects/02-bc-ai-ecosystem-nonprofit/publishing/training-your-own-models) (source commit `8764749cf633`); see PROVENANCE.md there.

# Training Your Own Models on One 24 GB GPU

Vibe Authored by Dr.Puma. Second edition.

**[Read it on the web](https://bc-ai-ecosystem.github.io/training-your-own-models/)**

**Expanded second edition** · [PDF](https://bc-ai-ecosystem.github.io/training-your-own-models/downloads/training-your-own-models.pdf) · [Offline code](https://bc-ai-ecosystem.github.io/training-your-own-models/downloads/training-models-companion.zip) · [Experimental Workshop](plans/workshops/plan.md) · [Modern model expansion plan](plans/modern-models/plan.md) · [Companion projects](https://github.com/MrScripty/training-your-own-models-companion)

A principles-first handbook. It starts with a three-parameter classifier and works up to language, vision, retrieval, speech, sound, image and physics models that train on one card. Each chapter asks a question, states the principle that answers it, works an example by hand, and then runs a project.

Six workshops follow real experiments from a first guess through rejected changes to a test on new cases. Start with `python3 companion/examples/workshops/walk.py vision --pause`. Use companion revision `7d62adeb0d6900d65ce4b275d553c1fb0c5df4f2` for the full training projects. Check the six receipts and curves with `python3 tools/workshop_evidence.py`.

## What is here

| Folder | Contents |
|---|---|
| `source/` | The book: one Markdown file per page, `book.json` for the order, `answers/` for the exercises. [`EDITING.md`](source/EDITING.md) is the writing contract. |
| `evidence/` | A receipt for every measured run, and its learning curve. |
| `companion/` | The code readers run, with its tests and templates. |
| `tools/` | Builds the site, the PDF and the downloads, and checks them. |
| `docs/` | The published site. Generated, except `docs/assets/` and the archived `docs/downloads/edition-1/`. |
| `tests/` | Tests for the labs and the charts. |

## What the evidence covers

The December comparison projects used a Linux laptop with CPU and a shared 24 GB RTX 5090 Laptop GPU, mostly on generated data. Use companion revision `c29d0478332e045e2b05e6bbe8c133602a5233fa` for the original comparison scripts. The book download includes small offline replays. The appendix *What was run, and what was not* lists every run and names the chapters that have none. It is built from the receipts. The browser labs are calculations, not GPU runs.

## Build

```sh
python3 -m pip install -r tools/requirements.txt
python3 tools/book.py          # check the source: links, anchors, numbers
python3 tools/pdf.py           # print the PDF (needs Chromium: playwright install chromium)
python3 tools/build.py         # build docs/
python3 tools/check.py         # check the built site
python3 -m unittest discover tests && node --test tests/labs.test.js
python3 -m http.server 8096 --directory docs
```

The site has no accounts, analytics or outside scripts. GitHub Pages serves `main` → `/docs`.

To run the companion, see [`companion/README.md`](companion/README.md).

## Links from the first edition

Old chapter addresses and every old section link still work: they redirect to where the text lives now. The first edition's PDF, Markdown and code are kept unchanged on the downloads page.
