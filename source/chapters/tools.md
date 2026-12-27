<a id="tools"></a>
# Pumas Library, Tuldok and Rheon as optional tools

Everything in this book runs with plain Python and PyTorch. You can finish it without installing anything on this page. These three projects come from this book's author, so read the praise with that in mind and check the limits.

Read this as of 24 December 2026. All three change quickly. The linked pages are the authority.

| Tool | One sentence | You might want it when |
|---|---|---|
| Pumas Library | Keeps your local models in one place and runs them | the same model is on your disk three times |
| Tuldok | Plans, runs and compares experiments | your run ledger has thirty rows and you have stopped trusting it |
| Rheon and its surrogate lab | A fluid simulator, and models trained to imitate it | you liked {{ch:fluid-solver}} |

<a id="tools-pumas-library"></a>
## Pumas Library

[Pumas Library](https://github.com/MrScripty/Pumas-Library) is a desktop app and a local server for models. It searches Hugging Face, resumes interrupted downloads, imports files you already have, and keeps each model's details beside its files. Other programs can then use the same copy. To run a model it installs one of several engines, such as llama.cpp, stable-diffusion.cpp or PyTorch, and offers the model to other programs through a local address. [Version 0.9.0](https://github.com/MrScripty/Pumas-Library/releases/tag/v0.9.0) was released on 24 December 2026, under the MIT license. [H08](#source-h08)

**December 26, 2026 check.** GitHub’s latest release link still led to 0.9.0. The 0.9.1 tag documents fixes for Qwen3-ASR and English-only Whisper transcription, fresh Torch installs on Linux and macOS, access checks and shared requests. Check the actual build before relying on a fix. Some models still need extra audio packages. [U28](#source-u28)

**It does not train.** It is useful before training and after it.

| Where in the book | What it can do for you |
|---|---|
| {{Ch:workspace}} | Fetch a large model over a slow line and pick up again after an interruption |
| {{Ch:reading-a-model}} | Show a model's kind, format and size before you download it |
| {{Ch:speech}} | Use the chapter’s direct Python baseline. For a Pumas comparison verify the Qwen3-ASR fix and match clips, prompts, decoding and scoring |
| {{Ch:image-adapter}} | Try a supported image model and compare the same prompts and settings |
| {{Ch:shipping}} | Check support for the operation. The documented ONNX route covers embeddings. Use `examples/shipping/serve.py` for the book’s digit classifier [U29](#source-u29) |

Know these limits before you plan around it:

- The PyTorch it installs is there to serve models. Keep the training environment from {{ch:workspace}} separate.
- Linux on an ordinary PC is the main platform. Windows and Apple-silicon versions exist, and several engines have never been run on a real graphics card there. The release notes list which.
- The installers are not signed, so Windows and macOS will warn you. Compare the file with the published checksums.
- The 0.9.0 notes describe vLLM and SGLang tests with stand-ins. Check live inference before depending on either.
- The 0.9.1 Torch generation response uses placeholder usage counts. Embedding and reranking routes get counts from the encoder. [U30](#source-u30) [U31](#source-u31)
- The announced 0.10.0 change concerns local Ollama support. Move compatible GGUF files to llama.cpp. Ollama Cloud is separate.
- An optional feature shares your models with other people over a network. It is off until you turn it on.

We checked the v0.9.1 Torch sidecar directly, using a dedicated loopback port and a temporary token. The runner loaded the pinned MiniLM snapshot through `/api/load`, then used the private `/api/text/embeddings` route [U31](#source-u31) [U41](#source-u41). See {{ch:shipping}} for the measured comparison. It does not cover desktop installation, the public gateway or a book-trained classifier.

<a id="tools-tuldok"></a>
## Tuldok

[Tuldok](https://github.com/MrScripty/Tuldok) is a local workspace for experiments. You describe datasets, training recipes and benchmarks as small files in your Git repository, next to your own scripts. Tuldok uses declared dependencies to plan which steps need to run again and shows results side by side. [H07](#source-h07)

Its habits are the ones from {{ch:run-records}}:

- It runs steps from a **committed** copy of your code. A run from edited files is possible, and is marked as scratch.
- List imported helpers too. If `train.py` imports `preprocess.py`, put both in `sources` so an edit to the helper invalidates the old result.
- Planning runs no project code. Thread and memory declarations are advisory. Builds can be preapproved, and `estimate` executes project code. Inspect a borrowed project before either operation. [U32](#source-u32)
- If your script writes one row per case, it can compare two models case by case, and check a saved comparison again later.
- It can check a plan for the next test in which the decision rule is already written down.

**Setup.** For native Linux or WSL2 setup, install Python 3.10+ and PostgreSQL 16–18 tools. The helper initializes a private database. Compose can run PostgreSQL 17 in a container with Tuldok on the host. Start on CPU with [text intents](https://github.com/MrScripty/Tuldok/tree/1b3d8952/examples/text-intents) or the [validation trial](https://github.com/MrScripty/Tuldok/blob/1b3d8952/docs/agent-quickstart.md#L262), then try committed replay and handoff. The managed tiny project expects separate CUDA and CPU environments.

**Its limits:**

- At the December 26 snapshot we found no project-wide license or published release. A bundled font has separate terms. Check permissions before redistributing.
- **Split by group first.** Project `freeze` orders eligible records by seeded content hash with an ID fallback and divides that order by shares. A speaker can cross splits. Preserve externally assigned groups in downstream steps rather than splitting the records again. [U32](#source-u32)
- Built-in CPU classification covers images, text and audio intervals. You can also run your own GPU training script.
- It runs the commands you give it. Look at a project from somebody else before you say yes.

<a id="rebuild-the-two-routers"></a>
### Rebuild the two routers

Take a spare clone of the [companion](https://github.com/MrScripty/training-your-own-models-companion) at `de1c051`. Use a disposable branch for your edit. Open `projects/model-selection`. The full commands are in its README. With Tuldok at `1b3d8952` and its local database ready, ask for a plan before starting a build [U32](#source-u32).

```bash
python -m tuldok_project plan project steps/tfidf steps/majority --json
```

Find the preparation step. It supplies the same split to both the word model and the majority rule. Connect the Python 3.12 CPU environment and the Python 3.14 environment with the classical packages, one binding at a time. Build, then ask for the same plan again. Predict which steps it wants to run.

Now add a comment to `prepare.py` and commit the edit in your spare clone. Plan and build again. Tuldok tracks the file as a source. A comment changes its fingerprint without changing the examples. If our predictions change, we have something to investigate.

{{receipt:audit-managed}}

From the book download, run `python examples/studies/decisions.py managed`. It checks the saved plans and matches the ordered validation probabilities to the recorded digests. The comment made both downstream fits run again. Their probabilities still agreed exactly on {{m:audit-managed:tfidf_cases}} messages. An unlisted helper would escape this check. Compare the imports with the source lists before trusting a reused result.

<a id="tools-rheon"></a>
## Rheon and the surrogate lab

[Rheon](https://github.com/MrScripty/Rheon) is a 3D fluid simulator written in Rust, still in development. The [Rheon Surrogate Lab](https://github.com/MrScripty/rheon-surrogate-lab) trains models to imitate parts of it and measures them against ordinary numerical methods. A **surrogate** is a model that stands in for a slower calculation. Both are under the Apache 2.0 license. [H05](#source-h05) [H09](#source-h09)

You need neither to follow this book. The fluid project in {{ch:fluid-solver}} brings its own pressure solver. The lab is here for another reason. It is a long and honest record of trying: more than two hundred trained models, each with a card, and many conclusions of the form "this did not work, and here is how we know". Some of this book's best lessons came from there.

| Lesson | Where |
|---|---|
| A model cannot recover an input it was not given | {{ch:task-design}} |
| New variants are not new kinds; test the labels first | {{ch:data}} |
| A plain method beat all 35 learned ones; switching the learning off changed little | {{ch:evaluation}} |
| A small error grows when a model feeds on its own output | {{ch:dynamics-and-rollouts}} |

To look around, start with the [model overview](https://github.com/MrScripty/rheon-surrogate-lab/blob/main/projects/surrogate-lab/notes/portfolio-overview.md), then open any card in [`notes/fits`](https://github.com/MrScripty/rheon-surrogate-lab/tree/main/projects/surrogate-lab/notes/fits) and read the paragraphs called "Observed outcome" and "Lesson".

**Its limits.** The large files, the trained weights and simulation data, are not in the repository, so a fresh copy shows the earlier results but cannot rebuild them. The comparisons cover small scenes, most of them sealed boxes. Treat the numbers as lessons about method and not as evidence that learned simulators do or do not work in general.

<a id="tools-how-they-fit"></a>
## How the three fit together

Rheon makes data. The lab trains on it. Tuldok compares the results. Pumas keeps and serves models. They work separately, and nothing breaks if you use one, or none.

If you add only one habit from this page, take the cheapest: save every prediction, one row per case, and commit your code before you run it. That needs no tool at all.
