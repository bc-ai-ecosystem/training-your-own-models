<a id="speech-recognition-train-a-small-model-to-hear-your-domain"></a>
# Project: teach a small model to hear your domain

<a id="the-project-accurate-workshop-voice-notes"></a>
## The project accurate workshop voice notes

You are building an offline transcription tool for short workshop notes. A person says, “Replace the M eight bolt on pump three,” and the tool writes the words. You care especially about part names, numbers, negation, accents, and noisy recordings. The deliverable is a locally saved model, a repeatable evaluation report, and CPU/GPU inference commands.

This is **automatic speech recognition (ASR)**: recorded sound becomes written language. It differs from the next audio-generation project, where a model creates sound. It also differs from a classifier that says “speech present” or “doorbell,” and from a language model that rewrites a transcript. A fluent rewrite can conceal a recognition error. Keep the original audio, the raw transcription, and any edited presentation as distinguishable records.

The current practical model in this chapter is **Qwen3-ASR-0.6B**, released in 2026, with an official open training path. Its name describes the language-model scale; Hub metadata lists **938,008,576 serialized BF16 parameters including the acoustic components**, so budget approximately 0.94B overall, not 0.6B. That remains below one billion. Cohere Transcribe is the current 2B comparison and extension study. Older Whisper and CTC work appear only where they explain an enduring idea. This is not a tutorial organized around a legacy checkpoint. [S01](#source-s01) [S02](#source-s02) [S03](#source-s03)

Success means that a saved adaptation improves your predeclared validation objective without an unacceptable regression on general speech, then passes the untouched test set. A decreasing training loss is an intermediate observation. It does not establish that a model transcribes better.

<a id="asr-application-patterns"></a>
### ASR application patterns

- **Dictation and accessibility:** prioritize omissions, negation, uncommon words, readable punctuation, and correction effort
- **Searchable recordings:** transcribe, attach reliable segment boundaries, then use a separate embedding/retrieval system; transcription quality and search quality require separate tests
- **Meeting notes:** recognition, speaker diarization, and summarization are different tasks; do not imply that an ASR checkpoint supplies all three
- **Voice commands:** transcribe, parse the intended action, and confirm consequential operations; a plausible transcript is not permission to execute a command
- **Domain vocabulary:** adapt using recordings that genuinely contain the relevant words, rather than repeatedly showing the words as text alone

The ASR component should expose uncertainty through review policies and observable failure signals, not fabricated confidence percentages. Token likelihood is not a calibrated probability that a sentence is correct.

<a id="current-cohere-models-know-which-category-you-are-studying"></a>
## Current Cohere models know which category you are studying

Cohere is a model family and service provider, not a single architecture. The following distinctions prevent the common mistake of using a text-generation training recipe for every product with the same vendor name.

| Current example, checked 2 October 2026 | Input → output | Place in this book | Access/training boundary |
|---|---|---|---|
| Cohere Transcribe 03-2026 | Audio → transcription | ASR comparison, 2B | Apache-2.0 weights; native Transformers support; Hub access gate observed |
| Cohere Transcribe Arabic 07-2026 | Arabic/English audio → transcription | Specialized ASR comparison, 2B | Apache-2.0; official Arabic adaptation of Transcribe |
| Embed v5.0 pro/fast | Text/images → vectors | Retrieval category | Official service/deployment documentation; no publicly downloadable trainable checkpoint verified here |
| Rerank v4.0 pro/fast | Query + candidate documents → ranking | Reranker category | Service/deployment option; do not invent an open-weight fine-tuning command |
| North Micro Vision Instruct | Images/text → text | Vision-language comparison, 2.4B total | Apache-2.0, official fine-tuning references; separate model-specific project |
| Tiny Aya global | Text → multilingual text | Brief scale/license contrast | 3.35B in its model summary, CC-BY-NC-4.0; exceeds a strict 3B total-parameter ceiling |
| Command A+ 05-2026 | Text/images → generated text | Advanced MoE comparison only | Apache-2.0; 218B total / 25B active, far outside this GPU-training scope |

Sources for this inventory: [S04](#source-s04) [S05](#source-s05) [S06](#source-s06) [S07](#source-s07) [S08](#source-s08) [S09](#source-s09) [S10](#source-s10). “No checkpoint verified” is a statement about the inspected public material, not proof that an enterprise contract cannot supply a private deployment. API availability does not imply accessible gradients, downloadable weights, or permission to retrain. Conversely, a Hub gate does not make an Apache-licensed checkpoint API-only. Access requirements, license terms, model code, and feasible hardware are separate questions.

For a recording-search application, a coherent pipeline could be: ASR produces text; an embedding model retrieves related passages; a reranker improves their order; a generation model writes a grounded answer. Train or evaluate the component responsible for your actual error. Retraining ASR will not fix a retrieval index that discarded the relevant passage.

<a id="what-cohere-transcribe-actually-does"></a>
### What Cohere Transcribe actually does

The March model has a **Conformer acoustic encoder** and a smaller autoregressive Transformer decoder. It consumes waveform-derived log-Mel features and predicts text tokens with supervised cross-entropy. Cohere describes training it from scratch; adapting its weights is a different, much smaller undertaking. A Conformer combines local convolutional processing with attention over a longer context. This is useful because speech has both short acoustic events and dependencies spanning many frames. [S05](#source-s05) [S11](#source-s11)

The March checkpoint covers 14 specified languages. Its card flags missing native timestamps and diarization, no explicit automatic language identification, and difficulty with code-switching, where a speaker alternates languages within an utterance or conversation. It also warns that non-speech audio can produce invented text. The native path requires Transformers 5.4.0 or later; using the built-in implementation avoids the older remote-code loading path. The card reports testing with PyTorch 2.10.0. [S04](#source-s04)

The July Arabic checkpoint is an official domain/language adaptation. Its introduction emphasizes Arabic dialects, English, and Arabic-English mixed speech; its limitations section still warns about code-switching. Treat that mixed message as a reason to test your own dialect and mixed-language slices rather than make a blanket promise. Both cards were visibly gated for contact-information sharing during this review. This book did not accept either gate or download those weights. [S06](#source-s06)

<a id="is-cohere-locally-trainable"></a>
### Is Cohere locally trainable

The native Transformers source exposes labels, a shifted decoder input, and a supervised loss in `CohereAsrForConditionalGeneration`. That establishes a training-capable forward path. It does not establish a completed one-card recipe, a trustworthy adapter target list, or measured memory consumption. The official `cohere-finetune` repository inspected for this chapter lists text-generation models; it is not evidence that its Command LoRA command supports Transcribe. [S12](#source-s12) [S13](#source-s13)

A full 2B-model FP32 AdamW run needs roughly 32 GB for parameters, gradients and two moment buffers before activations: 2 billion × 16 bytes. Some mixed-precision strategies differ, but merely observing approximately 4 GB of BF16 inference weights does not solve the training budget. Freezing the encoder or adding adapters could reduce optimizer state substantially. A responsible Cohere extension must first verify the exact trainable modules, tokenizer prefixes, acoustic chunk behavior, loss alignment, a successful backward pass, saved-model reload, and measured peak VRAM. We do not present that unexecuted research program as a proven 24 GB fine-tune.

The chapter therefore supplies a complete smaller current-model adaptation with the official Qwen backend, while retaining Cohere as a substantive architecture/access/training-support study and local-inference comparison. It does not substitute a Cohere API call for teaching training.

<a id="what-the-model-learns-from-an-audio-text-pair"></a>
## What the model learns from an audio text pair

<a id="waveforms-frames-and-log-mel-features"></a>
### Waveforms frames and log Mel features

A mono waveform is one ordered sequence of amplitude measurements. **Sample rate** tells you how many measurements represent one second. Eight seconds at 16,000 samples per second has 128,000 samples. Changing a header from 48,000 to 16,000 without changing the sample sequence makes the recording play three times slower; it is not resampling.

Correct downsampling filters frequencies that the lower rate cannot represent, then changes the sample grid. The companion uses polyphase resampling. Its anti-aliasing test checks that a 12 kHz tone recorded at 48 kHz is suppressed when converted to 16 kHz. No automatic loudness normalization is applied: multiplying quiet microphone hiss until it looks like speech is a poor default. [S14](#source-s14)

A **spectrogram** describes frequency content over successive short windows. A Mel filter bank pools that energy into frequency bands; the logarithm compresses its dynamic range. A **frame** is one such time-window representation, not one word. Use the checkpoint's own processor to choose windows, filters and scaling. An arbitrary image spectrogram is not interchangeable with the expected input tensor.

The Qwen processor creates acoustic features, an acoustic padding mask, and text tokens. Its audio encoder produces embeddings that replace audio placeholder positions in the language-model input. The supplied training script uses this exact model-specific processor. [S15](#source-s15) [S16](#source-s16)

<a id="ctc-versus-autoregressive-transcription"></a>
### CTC versus autoregressive transcription

**Connectionist temporal classification (CTC)** handles a transcript whose word/token boundaries are unknown. The network assigns probabilities to labels plus a blank symbol at successive time positions. Many frame-level paths correspond to the same final text. Training sums the probabilities of valid paths instead of requiring a manually timestamped label for every frame. A simple decoding path such as `a a blank b b` collapses to `ab`; `a blank a` can represent repeated `aa`. CTC's blank is not a literal space character. [S17](#source-s17)

CTC's monotonic alignment structure is useful for speech, but it is not the loss used by our Qwen project or Cohere Transcribe. In an **autoregressive** model, each output token is predicted using audio and earlier output tokens. **Teacher forcing** supplies the correct earlier tokens during training. Cross-entropy increases when the next correct token receives too little probability. Generation instead supplies the model's own earlier guesses, so generation-based evaluation can reveal failures that teacher-forced loss hides.

Cohere is an encoder-decoder sequence-to-sequence system. Qwen3-ASR connects an acoustic encoder to a causal language decoder. Both are conditional audio-to-text systems, but their input packing and shifted-label details differ. Do not swap their processors, reuse their special tokens, or assume that a CTC blank configuration applies. [S05](#source-s05) [S15](#source-s15) [S18](#source-s18)

<a id="one-concrete-training-row"></a>
### One concrete training row

Prepare your own consented, accurately transcribed recording and a JSONL row such as:

```json
{"id":"workshop_001","audio":"audio/workshop_001.wav","text":"Replace the M eight bolt on pump three.","language":"English","speaker_id":"speaker_01","session_id":"session_01","source_id":"recording_01","domain":"workshop","split":"train","consent":true,"rights":"Recorded with permission for this training project"}
```

A complete minimal manifest has all three splits. For example, put `my_recordings.jsonl` next to an `audio/` directory containing these three real files. Each file must contain exactly its own written label, and each speaker must have consented. Three rows only exercise the pipeline; they are not a meaningful accuracy dataset.

```jsonl
{"id":"train_001","audio":"audio/train_001.wav","text":"Replace the M eight bolt on pump three.","language":"English","speaker_id":"speaker_01","session_id":"session_01","source_id":"recording_01","domain":"workshop","split":"train","consent":true,"rights":"Permission for this local training project"}
{"id":"validation_001","audio":"audio/validation_001.wav","text":"Check the pressure before opening the valve.","language":"English","speaker_id":"speaker_02","session_id":"session_02","source_id":"recording_02","domain":"workshop","split":"validation","consent":true,"rights":"Permission for this local evaluation"}
{"id":"test_001","audio":"audio/test_001.wav","text":"Do not restart pump three.","language":"English","speaker_id":"speaker_03","session_id":"session_03","source_id":"recording_03","domain":"workshop","split":"test","consent":true,"rights":"Permission for this local evaluation"}
```

The text is an example of the intended label format; the book does not supply a recording of someone saying it. Do not train the phrase against a tone or an unrelated recording. The companion's synthetic tones are software tests, not an ASR dataset.

For the pinned Qwen backend, the target serialized by our script becomes `language English<asr_text>Replace the M eight bolt on pump three.` followed by its actual end-of-sequence token. The model-specific prefix tells the decoder the language and task format. The audio/user/system prefix positions are masked out of the loss; the answer and end marker remain supervised. The official training guide documents the language-prefix convention. [S19](#source-s19)

The original loop uses a single example per forward pass. This avoids silently inheriting the upstream training collator's assumptions about prefix masking in padded batches. It explicitly checks that the tokenized full example starts with exactly the tokenized prefix. A tokenizer revision that changes that boundary causes a clear failure rather than a subtly wrong objective.

<a id="build-the-dataset-before-touching-the-optimizer"></a>
## Build the dataset before touching the optimizer

<a id="start-small-then-earn-more-data"></a>
### Start small then earn more data

Use 20-50 carefully checked clips for a pipeline smoke test. This strict unseen-speaker starter requires at least three independently consenting speaker groups, one or more per split; a single person recording all clips cannot satisfy its split policy. A same-speaker personalization experiment is a different evaluation design and is not what this starter claims. For a meaningful pilot, aim for a few hours of relevant speech with multiple speakers and recording sessions, plus independent validation and test material. These are planning starting points, not a guarantee that any particular number of hours will improve quality.

If the domain is confidential, keep recordings, transcripts, caches and checkpoints local. A checkpoint can memorize names, addresses or unusual phrases. Permission to record a meeting is not automatically permission to publish its audio, train a shared model, or upload it to a transcription API. Document who consented, permitted uses, retention, and deletion procedures. Do not use real confidential customer calls merely because a tutorial needs audio.

<a id="segment-and-align-never-blindly-crop-the-pair"></a>
### Segment and align never blindly crop the pair

The starter enforces 0.2-8-second clips to keep the experiment bounded. Segment at sensible utterance boundaries. If a long recording says ten sentences, a crop containing the first sentence must not retain the full ten-sentence transcript. That teaches the model to invent absent content.

For a longer recording, either use reliable existing time-aligned labels or align a reviewed transcript, inspect uncertain boundaries, and produce short paired segments. **Forced alignment** estimates where supplied words occur in audio; it does not prove those words were spoken. Qwen's optional timestamp component is a separate forced-aligner model and is not downloaded by this project. **Diarization** estimates which speaker spoke when; that is another distinct task. [S01](#source-s01) [S20](#source-s20)

Silence-based chunking is useful, but whispers, breathy speech and low-volume consonants can be cut off. Overlapping chunks can avoid lost boundary sounds but also create duplicated words. For inference, use model-supported long-form handling and test complete recordings; this training project deliberately starts with manually checked short segments.

<a id="make-leakage-difficult"></a>
### Make leakage difficult

Randomly splitting clips is insufficient when adjacent clips belong to the same call. Split whole source recordings, sessions and speakers together. The preparation script rejects an identifier appearing in more than one split and rejects identical input WAV bytes. Use pseudonymous, stable IDs. If two speakers converse in the same source recording, the source and speaker constraints may connect several recordings into one group; assign the whole connected group together.

A reasonable first policy is about 80/10/10 by grouped recording duration, then verify that validation and test have enough speakers and examples for meaningful comparisons. A tiny test set is not made reliable by a tidy percentage. Also reserve a challenge set for a new microphone, room, dialect, or time period. The script reports language, domain and speaker slices but does not invent the correct split for you.

Keep approved augmentation only in the training split. If you add realistic background noise, keep the spoken transcript unchanged and audit intelligibility. A transformed copy of a validation recording remains a validation recording. Do not optimize on the test set by repeatedly listening to its hardest examples and adding near-duplicates to training.

<a id="preserve-transcript-policy"></a>
### Preserve transcript policy

Choose verbatim versus cleaned transcription before labeling. Decide whether “um,” false starts, abbreviations, spoken numbers and punctuation should be present. If half the labels use “M8” and half use “M eight,” the optimizer receives an inconsistent formatting target. Keep the raw human label and document any training normalization separately.

For multilingual data, preserve the writing system and Unicode text. Do not strip accents from Vietnamese or merge distinct Arabic letters merely to make a metric smaller. Tokenization and normalization policies are language-dependent. The first script accepts supported Qwen language names exactly, such as `English`, rather than assuming that every library uses ISO codes. Cohere's inference example instead uses codes such as `en` and `ar`.

<a id="environment-and-artifact-plan"></a>
### Environment and artifact plan

First open a terminal in the extracted companion directory and run `cd examples/asr`. Stay in this directory for all commands in this chapter.

Use a fresh Python 3.12 environment for Qwen. `requirements-qwen.txt` pins the official backend to commit `7c6daf77a2421100f5fb066495372c00129d39ff`, whose package metadata requires Transformers 4.57.6 and Accelerate 1.12.0. The candidate PyTorch version is 2.10.0. Other core audio/numeric pins are listed in the file. This is a source-checked target, **not a dependency lockfile validated by an installation in this book's authoring environment**. Install a PyTorch wheel suited to your GPU/driver from the official PyTorch instructions, then resolve the remaining requirements. Run `pip check` and record the resolved environment. [S21](#source-s21) [S22](#source-s22)

```bash
# Leave any other project environment first
deactivate 2>/dev/null || true
python3.12 -m venv .venv-qwen-asr
source .venv-qwen-asr/bin/activate
# CUDA 12.8 example; choose the official wheel compatible with your driver
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-qwen.txt
python -m pip check
python -m pip freeze > resolved-environment.txt
python fetch_qwen_model.py models/qwen3-asr-0.6b
```

For a CPU-only installation, replace the CUDA wheel command with `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`. Choose one wheel route; do not run both. The GPU training command requires a CUDA wheel and a BF16-capable GPU. PyTorch's official version page also lists other CUDA builds; selecting one requires a compatible driver. [S24](#source-s24)

Those are user-run setup commands; they were not executed for this book. The fetch script pins model revision `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`, records it locally, and downloads the model files. It does not execute model-repository remote code. Installing the pinned official backend is still installing software: review the source and use an isolated environment. Keep the Qwen 4.57.6 environment separate from Cohere's 5.4+ environment. [S02](#source-s02) [S21](#source-s21)


<a id="run-preparation"></a>
### Run preparation

All commands below run from the extracted companion's `examples/asr` directory, with `.venv-qwen-asr` active. The input manifest paths are relative to the manifest file, not the shell working directory:

```bash
python prepare_audio.py my_recordings.jsonl prepared --max-seconds 8
python test_data_metrics.py
```

Preparation reads local WAV files, handles integer/float PCM, averages channels, resamples to mono 16 kHz, writes canonical PCM16 WAVs, and saves train/validation/test manifests with duration, RMS, peaks and content hashes. Averaging is a starting policy, not universally correct: out-of-phase stereo can cancel speech, and separate call channels may contain different speakers. Listen to representative files before and after conversion; select an appropriate channel upstream when required.

The tool refuses to reuse an output directory. It does not transcribe, invent labels, accept terms, fetch a dataset, or upload recordings. Review the generated duration totals and listen to each smoke-test clip. The record of consent is documentation supplied by you, not an automatic legal assessment.

<a id="the-pinned-adaptation-experiment"></a>
## The pinned adaptation experiment

<a id="establish-the-unadapted-baseline"></a>
### Establish the unadapted baseline

Run validation generation before training:

```bash
python infer_qwen_asr.py --model models/qwen3-asr-0.6b \
  --manifest prepared/validation.jsonl --device cuda \
  --out runs/base-validation.jsonl
```

The script saves raw predictions, references, language/domain/speaker metadata, elapsed time, and a separate metrics JSON. It fixes the supplied language by default. Use `--detect-language` as a separate evaluation condition if language identification is part of your product. Do not compare a language-forced baseline with an unconstrained adaptation and attribute the whole difference to training.

<a id="what-is-actually-updated"></a>
### What is actually updated

The starter freezes the acoustic tower and updates the remaining parameters. This is **partial fine-tuning**, not LoRA and not training from scratch. Its purpose is a controlled first experiment in transcript vocabulary/format adaptation with a lower optimizer-memory burden. It may be insufficient when the main failure is a substantially different acoustic domain; measure before deciding to unfreeze more.

The script uses FP32 trainable parameters and AdamW states, with BF16 autocast on a compatible CUDA GPU. This avoids pretending that loading BF16 weights automatically gives FP32 optimizer/master state. Gradient checkpointing recomputes intermediate values to reduce activation storage. A frozen audio tower is also held in evaluation mode. It runs microbatch 1, accumulates eight examples, normalizes the accumulated loss by the number of supervised next-token targets, clips gradient norm to 1, and uses a short warmup followed by decay. [S15](#source-s15) [S18](#source-s18) [S22](#source-s22)

```bash
python train_qwen_asr.py --model models/qwen3-asr-0.6b \
  --train prepared/train.jsonl --out runs/asr-smoke \
  --steps 2 --accumulate 2 --save-every 2

python infer_qwen_asr.py --model runs/asr-smoke/final \
  --manifest prepared/validation.jsonl --device cuda \
  --out runs/smoke-validation.jsonl
```

A two-update run validates plumbing after you execute it. It is not a claim of improved ASR. First confirm finite loss, nonzero trainable gradients, reasonable parameter counts, a full export, successful reload, and text generation. Then try a bounded pilot:

```bash
python train_qwen_asr.py --model models/qwen3-asr-0.6b \
  --train prepared/train.jsonl --out runs/asr-pilot \
  --steps 200 --accumulate 8 --lr 0.00001 --save-every 100
```

The 200-step command writes `runs/asr-pilot/step-000100`, `runs/asr-pilot/step-000200`, and `runs/asr-pilot/final`; `final` contains the same final-update weights as step 200. Compare both candidate checkpoints:

```bash
python infer_qwen_asr.py --model runs/asr-pilot/step-000100 \
  --manifest prepared/validation.jsonl --device cuda \
  --out runs/pilot-100-validation.jsonl
python infer_qwen_asr.py --model runs/asr-pilot/step-000200 \
  --manifest prepared/validation.jsonl --device cuda \
  --out runs/pilot-200-validation.jsonl
```

Inspect those `.metrics.json` files alongside `runs/base-validation.jsonl.metrics.json` and listen to the error slices. Set `SELECTED` to the actual validation winner. The following assignment is an example, not a claim that step 100 will win; if the base is better, set it to `models/qwen3-asr-0.6b` instead:

```bash
SELECTED=runs/asr-pilot/step-000100
python infer_qwen_asr.py --model "$SELECTED" \
  --manifest prepared/test.jsonl --device cuda \
  --out runs/selected-test.jsonl
```

Evaluate saved checkpoints on validation with exactly the same inference settings as the baseline. Select the checkpoint using your declared criterion, including non-speech and domain-critical errors. Only then run the selected checkpoint once on the untouched test split. If validation degrades, keep the base model; do not deploy the newer file merely because training finished.

The example saves full inference checkpoints and processors. It does **not** save Adam state, shuffled-data position, or RNG state. The starter deliberately accepts only the pinned base provenance; continuing from an adaptation would require a separate explicitly designed continuation/resume mode. Loading saved weights alone would be further training with a fresh optimizer, not exact resumption. Add a complete trusted-local resume mechanism only after the initial experiment works.

<a id="a-realistic-24-gb-planning-budget"></a>
### A realistic 24 GB planning budget

The total FP32 weights alone are approximately 3.75 GB decimal. If every one of the 0.938B parameters were trained with FP32 gradients and Adam's two moment buffers, the simple parameter-state subtotal would be about 15.0 GB decimal before activations and temporary tensors. Freezing the acoustic tower removes its gradient and optimizer buffers; the script prints the actual trainable count rather than assuming the model's marketing name gives it. These are arithmetic bounds, not measured allocator peaks.

For this short-clip, microbatch-1, frozen-tower project, a 24 GB RTX 3090/4090-class card is a plausible target to test. We have **not measured a peak VRAM number or training speed**. The first run records both peak allocated and peak reserved CUDA memory. Leave several GB of headroom; close unrelated GPU applications. If it fails, shorten correctly aligned clips, reduce accumulation only to reduce CPU staging rather than expecting major GPU savings, and inspect logits/activation length. Increasing accumulation changes effective batch; it does not shrink a single forward pass.

Plan roughly 16-32 GB host RAM, several GB for downloaded weights, and about 3.75 GB per FP32 exported checkpoint before packaging overhead. Keeping ten full checkpoints can consume tens of GB. Start with two. Eight-second 16 kHz PCM16 mono audio is about 256 KB before container overhead; one hour is about 115 MB. Save the unmodified recordings separately only as long as your retention policy permits.

Measure wall time for 20-50 warmed-up updates. If your measured average is `t` seconds per optimizer update, 200 updates take approximately `200 × t` plus setup, exports and evaluation. For example, 3 seconds would imply around 10 minutes of update time; 12 seconds would imply around 40 minutes. These are arithmetic illustrations, not claimed RTX benchmarks. Generation-based validation may take longer than a loss-only pass.

<a id="evaluate-recognition-not-just-readable-output"></a>
## Evaluate recognition not just readable output

<a id="wer-cer-and-a-worked-error"></a>
### WER CER and a worked error

**Word error rate (WER)** is `(substitutions + deletions + insertions) / reference_words`, after an explicitly chosen normalization and tokenization. If the reference is “turn the pump off” and the hypothesis is “turn pump on,” deleting “the” and replacing “off” with “on” gives 2/4 = 50%. The dangerous negation error matters more operationally than the harmless article omission, even though both count as one edit.

**Character error rate (CER)** uses character units instead. Our helper uses NFC-normalized Unicode code points after removing whitespace; it does not claim to implement grapheme-cluster segmentation. CER is useful for scripts where whitespace is an unreliable word delimiter. Chinese `你好世界` versus `你好世间` has one changed character out of four, or 25% CER. A whitespace WER for that pair treats each whole string as one word and is much less informative.

Aggregate edit counts and reference lengths across the corpus; do not simply average utterance WERs, which lets a one-word clip weigh as much as a long sentence. WER can exceed 100% when the model inserts many words. For an empty reference, the denominator is zero: report invented-output counts separately instead of manufacturing a conventional percentage.

<a id="raw-and-normalized-scores-answer-different-questions"></a>
### Raw and normalized scores answer different questions

The supplied scorer reports:

- Raw WER/CER, preserving case and punctuation after Unicode and whitespace normalization
- A transparent lexical variant that casefolds and replaces Unicode punctuation with spaces
- Empty-reference false positives and inserted words
- Separate language, domain and speaker slices

This simple normalizer is **not** the exact scorer used by either vendor's leaderboard. It splits apostrophes when stripping punctuation and performs no number expansion. Use it consistently to debug your own experiment; use the dataset's published scoring rules for a benchmark comparison. Inspect punctuation/capitalization separately if they matter to the product. A lexical WER of zero does not mean the result is publication-ready.

For non-English evaluation, decide whether script variants, diacritics, spacing, numerals and code-switches represent acceptable alternatives or meaningful mistakes. Report each language rather than hiding a weak language in a large English average. In addition to WER/CER, count domain term errors, missed negations, changed quantities, and correction time on a blind sample. These application metrics are original project design, not a new universal ASR score.

<a id="silence-noise-and-hallucination-probes"></a>
### Silence noise and hallucination probes

Include exact digital silence, room tone, music without intelligible words, keyboard sounds, a distant speaker, clipped speech, an unfamiliar accent, and very quiet speech. Use empty references only for genuinely non-speech clips. Check whether the model emits a plausible sentence despite no speech.

**Voice activity detection (VAD)** predicts regions likely to contain speech. It can prevent unnecessary ASR calls, but false negatives erase speech before the recognizer sees it. Tune and evaluate VAD on validation audio; measure quiet-speech recall and boundary truncation as well as non-speech suppression. A raw amplitude threshold is not a reliable speech detector. The Cohere card explicitly highlights silence-related hallucination and VAD/noise-gate mitigation. [S04](#source-s04)

A deployment policy might flag repetition, output-token limits, empty audio, extreme duration-to-text mismatch, or high disagreement between model versions for review. These are triage signals. They cannot certify correctness. For important instructions, quantities, legal records or clinical content, preserve human verification rather than silently turning generated text into authoritative evidence.

<a id="save-once-run-on-cpu-and-gpu"></a>
## Save once run on CPU and GPU

Use the `SELECTED` path chosen above for deployment, rather than assuming the last checkpoint is best. In a new terminal, reactivate `.venv-qwen-asr` and set `SELECTED` again. Each exported model directory contains model weights, configuration, tokenizer/processor files, and the run record. Keep the dataset manifest hashes, model revision, package versions and scoring policy with it. Do not publish private source paths, transcripts or recordings when sharing the model. Retest inference after moving the directory to its intended deployment machine.

```bash
# CPU: FP32, low concurrency, suitable for checking a small local file
python infer_qwen_asr.py --model "$SELECTED" \
  --audio new_note.wav --device cpu --language English \
  --out runs/new-note-cpu.jsonl

# GPU: BF16, one inference example at a time
python infer_qwen_asr.py --model "$SELECTED" \
  --audio new_note.wav --device cuda --language English \
  --out runs/new-note-gpu.jsonl
```

Expect CPU latency to depend strongly on hardware and audio length; this chapter promises no real-time rate. CPU and GPU kernels/precision can produce slightly different token choices. Compare a representative corpus, not only one sentence, before declaring them equivalent. The project requests no timestamps and loads no forced aligner.

<a id="optional-cohere-local-comparison"></a>
### Optional Cohere local comparison

After you personally complete the model's access requirements and obtain an authorized native-compatible local snapshot, use the separate Cohere environment and `infer_cohere.py`. Its candidate stack is PyTorch 2.10.0, Transformers 5.4.0, NumPy/SciPy for audio loading, and the tokenizer dependencies required by that snapshot, including SentencePiece/Protobuf. The snapshot must match native configuration and weight-key conventions, including `encoder_config`; an older remote-code snapshot is not interchangeable. The versioned documentation includes a converted revision example, while current cards advertise native support. The loader rejects obviously incompatible layouts. Perform a real local load test before calling the environment validated. [S04](#source-s04) [S12](#source-s12) [S23](#source-s23)

```bash
python infer_cohere.py --model /path/to/cohere-transcribe-snapshot \
  --audio new_note.wav --language en --device cpu
python infer_cohere.py --model /path/to/cohere-transcribe-snapshot \
  --audio new_note.wav --language en --device cuda
```

Use the same human references and scoring policy when comparing its outputs with Qwen. Do not compare a vendor's reported leaderboard average directly with your workshop validation WER. For the Arabic checkpoint, repeat the comparison by dialect and mixed-language condition. This script is source/API-reviewed only; neither Cohere weights nor its CPU/GPU inference were executed here.

<a id="what-was-tested-what-you-still-need-to-prove"></a>
## What was tested what you still need to prove

During authoring, 11 CPU tests passed for WAV scaling, stereo conversion, duration-preserving resampling, anti-aliasing, NaN rejection, split/consent checks, preparation output, Unicode handling, edit counts, punctuation normalization, empty-reference behavior and WER above 100%. The environment was Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. All supplied ASR Python files compiled. The exact test log is in the companion's validation materials.

PyTorch, Transformers, Qwen-ASR and SoundFile were absent. No new packages, pretrained weights, accounts, access-gate agreements, GPU runs, neural forwards/backwards, model reloads, or CPU/GPU numerical comparisons were performed. Source review and syntax validation do not establish a successful training run. Before spending hours, execute the two-update smoke test, inspect masks and counts, reload its export, and measure memory on your own machine.

<a id="your-next-experiment"></a>
### Your next experiment

Compare three conditions with the same untouched validation audio: the pinned base, a 200-update frozen-audio adaptation, and a lower-learning-rate adaptation. Keep everything else fixed. Write down which words improved, which new errors appeared, whether silent clips became worse, and whether gains remain for unseen speakers. Only expand data or trainable layers when this evidence tells you what problem remains.

You have now completed the recognition half of the audio story: waveform and transcript pairs become a supervised objective and, eventually, a deployable transcriber. The audio-diffusion project changes the target completely: the output is a waveform or audio latent, and generation quality must be evaluated as sound.
