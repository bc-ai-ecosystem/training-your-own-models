# How this book is written

This is the contract for anyone (or any agent) editing the book. `tools/book.py` and `tools/check.py` enforce the mechanical parts.

## Where things live

| Path | Owns |
|---|---|
| `source/book.json` | The order of the book. Chapter numbers come from here. |
| `source/chapters/<slug>.md` | One page. Starts with `<a id="anchor"></a>` then `# Title` (no number). |
| `evidence/receipts/<id>.json`, `evidence/curves/<id>.json` | What a run measured. |
| `companion/` | The code readers run. The build zips it. |
| `docs/assets/` | Hand-written CSS, JavaScript and figures. The rest of `docs/` is generated. |

Macros (expanded at build): `{{ch:slug}}`, `{{Ch:slug}}`, `{{title:slug}}`, `{{receipt:id}}`, `{{m:receipt-id:metric-key}}`, `{{contents}}`. Never type a chapter number. Never type a measured value that a receipt holds: use `{{m:...}}`.

Check your pages with `python3 tools/book.py <slug> <slug>`.

## Anchors

Every `<a id="...">` from the first edition must still exist somewhere, exactly once, because old links point at it. When you cut or merge a section, move its anchor onto the heading that now answers the same question. Every `##` and `###` heading has an anchor on the line above it. Name new anchors for the idea (`one-good-step-is-not-a-good-simulation`).

## The shape of a chapter

1. **The question.** Two or three sentences: what the reader wants, and why the obvious answer fails.
2. **The principle**, in a box, before any command:

   ```
   > **Principle.** One or two sentences that hold beyond this project.
   >
   > **Use it when** … **It misleads when** …
   ```
3. **A small worked example** the reader can check by hand.
4. **The project**, with commands. Explain a term before a command or table uses it.
5. **What the run showed.** `{{receipt:id}}`, then what the numbers do and do not mean.
6. **Try it.** Two to four exercises, each changing one thing and asking for a prediction first. At least one applies the principle to a different kind of data. Put each answer in the page's `answers` entry (see below).
7. **Checkpoint.** One to three sentences the reader should now be able to say, or do.

Short chapters may fold steps together. Principle chapters may have no project. Never pad a chapter to fit the shape.

Exercise answers go in `source/answers/<slug>.md`: a `### <chapter title>` heading with no anchor, then one short paragraph per exercise. They are collected into the answers appendix.

## Voice

Keep Dr.Puma's voice: plain, warm, direct, a little dry. Short sentences. Address the reader as "you". Concrete before abstract. Define a term once, at first use, and link later uses. The reader is comfortable with a terminal and has never trained a model.

Do not write: "it is important to note", "delve", "crucial", "robust", "seamless", rhetorical build-up, "not X but Y" as a habit, strings of three adjectives, em dashes as a reflex, or notes to the author ("the requested…", "do not teach…"). Do not announce what a section will do. Do not repeat a warning another chapter already gives: link to it.

## Evidence

- State a result only if a receipt holds it. State a fact from outside only with a source in Works cited: `[F05](#source-f05)`.
- Report negative and surprising results. A baseline that beat the model is a good result.
- Separate three things: what was measured, what it suggests, what was not tested.
- One seed is one seed. Say so. When a claim compares two settings, use several seeds or call it a single observation.
- Choose settings on validation data. Score the test set once, at the end, on purpose (`--final-test` or a separate evaluate step).
- Other programs used the GPU while these runs were made. Treat times as this machine on this day, not as benchmarks.

A receipt is JSON with: `id`, `title`, `page` (slug), `date`, `question`, `command` (starts with a script under `examples/`), `result` (one sentence), `metrics` (list of `key`, `label`, `value`, optional `split`, `unit`, `digits`, `detail`), `hardware`, `software`, `budget`, `seeds`, `limits` (list), and when they exist `baseline`, `failure` (`what`, `observed`, `lesson`: something that really happened in this project), `curve` (a file in `evidence/curves/`). `companion/examples/shared/receipt.py` fills in the factual half. No absolute paths, user names or tokens.

A curve is JSON: `title`, `x_label`, `y_label`, optional `x_log`/`y_log`, and `series`: a list of `{"name", "points": [[x, y], …]}` with at most 200 points each.

## Things that go out of date

Model names, versions, prices and "current" claims go in the Models and versions appendix, with a date. A chapter names a specific model only when its project uses it. The companion has one tested environment, in `companion/requirements.txt`.

## Tools

Everything must work with plain Python and PyTorch. Pumas Library, Tuldok and Rheon appear in the tools appendix and in short optional notes that link there.

## The other two books

*Dataset Production* owns collecting, labelling, licensing and releasing data. *Practical Data Analysis* owns measurement and statistics beyond what a training decision needs. Teach what a trainer must know, then link.
