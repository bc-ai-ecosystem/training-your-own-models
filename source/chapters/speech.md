<a id="speech-recognition-train-a-small-model-to-hear-your-domain"></a>
# Project: teach a small model to hear your domain

You are building an offline tool for workshop notes. Someone says "replace the Orrip bracket on pump three" and the tool writes the words. A good public speech model already gets "replace the" and "on pump three" right. It has never met an Orrip bracket, so it writes something that sounds similar. The obvious fix is to train it on your words. This chapter does that, and first asks whether you need to.

> **Principle.** The target must be exactly what is in the input. Cut a recording and you must cut its transcript at the same place. Then judge the model by what it writes on its own, never by its loss while you hand it the right answer so far.
>
> **Use it when** one signal has to become another: speech to text, a scanned page to fields, a sensor trace to a list of events. **It misleads when** the test speakers or the test phrases also appear in training, because then you measure memory.

<a id="the-project-accurate-workshop-voice-notes"></a>
<a id="asr-application-patterns"></a>
## What the model does, and what it does not

**Automatic speech recognition (ASR)** turns recorded speech into written words. The model here is Qwen3-ASR-0.6B, which its makers publish under Apache-2.0 with a documented training path [S01](#source-s01) [S25](#source-s25). The "0.6B" counts only the language half. With the part that listens, the file holds 782,426,112 parameters. (The first edition said 938 million. That count included one shared table twice.) The companion loads `Qwen/Qwen3-ASR-0.6B-hf`. New downloads pin the processor and weights together at `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`. The archived weights, tokenizer, configuration files and chat template match that snapshot by file hash. [U22](#source-u22)

Several neighboring jobs need other tools:

- **Diarization** says who spoke when. A transcript does not.
- **Forced alignment** estimates when each known word was said. It does not check that the words are right.
- **Summaries and rewrites** come after the transcript. A smooth rewrite can hide a recognition mistake, so keep the recording, the raw transcript and the edited version as three separate things.
- **Voice commands** need a confirmation step. A plausible transcript is not permission to start a pump.

<a id="what-the-model-learns-from-an-audio-text-pair"></a>
## From sound to something a network can read

<a id="waveforms-frames-and-log-mel-features"></a>
### Samples, frames and log-Mel features

A recording is a list of numbers. Each number says how far the microphone's membrane had moved at one instant. The **sample rate** is how many of them there are per second. At 16,000 samples per second, a 3-second note is 48,000 numbers.

You must know the rate, because the numbers do not say it. Take a recording made at 48,000 samples per second, write "16,000" in the file header, and it plays three times slower. Nothing was converted. **Resampling** makes a new list for the new rate. Going down also needs a filter first: a rate of 16,000 can only carry tones up to 8,000 Hz, and any higher tone comes back disguised as a lower one. That disguise is **aliasing**. The companion's `load_audio` uses SciPy's filtered resampler [S14](#source-s14), and a test checks it: a 12,000 Hz tone recorded at 48,000 must nearly vanish at 16,000, not reappear at 4,000.

Nobody recognizes words from 48,000 raw numbers directly. The usual preparation takes four steps:

1. Cut the sound into short overlapping windows, called **frames**. Here a window is 400 samples (25 ms), and a new one starts every 160 samples (10 ms). Three seconds give about 300 frames.
2. For each frame, measure how much energy sits at each pitch. Stacked side by side, these columns are a **spectrogram**.
3. Add up the energy in 128 bands that are narrow for low pitches and wide for high ones, roughly as hearing does. These are **Mel** bands.
4. Take the logarithm, so a whisper and a shout differ by a step and not by a factor of thousands.

![A waveform above its log-Mel spectrogram, with time running left to right. Loud parts of the waveform line up with bright columns below, and most of the energy sits in the lower bands.](assets/figures/speech-log-mel.png)

*One training clip, "Replace the Orrip bracket on pump three." It has 45,200 samples. They become 282 frames of 128 bands, and the listening half turns those into 37 vectors for the language half.*

The result, a **log-Mel spectrogram**, is a grid of 128 rows by 300 columns for a 3-second note. A frame is not a word, or even a letter: "circlip" spans about fifty of them. Always use the processor that ships with the model. Another library's Mel bands have the same shape and different contents, which is the hardest kind of mistake to see.

<a id="ctc-versus-autoregressive-transcription"></a>
### Three hundred frames, seven words

The transcript says which words were spoken but not when. There are two common ways to live with that.

**Connectionist temporal classification (CTC)** makes one guess per frame, including a special "nothing new here" symbol called the blank. To read the result, first merge repeats, then drop blanks: `c c _ a _ t t` becomes `cat`. The blank also separates real doubles, so `o _ o` stays `oo` while `o o` becomes `o`. Many frame sequences spell the same word, and training adds up the probability of all of them [S17](#source-s17).

**Autoregressive** models write the transcript one token at a time, like the language models in {{ch:mini-language-model}}, while looking at the sound. Qwen3-ASR works this way. Its listening half, the **audio encoder**, turns the spectrogram into a short row of vectors. Those vectors take the place of placeholder tokens in the prompt of an ordinary language model, which then writes the words [S15](#source-s15).

The difference shows in how they fail. A CTC model that hears nothing tends to write nothing. An autoregressive model is a language model, and a language model can always think of a next word. Given silence, it may write a fluent sentence nobody said.

<a id="one-concrete-training-row"></a>
### One training row

A row pairs one sound file with exactly the words in it. In the JSONL file each row is one line:

```json
{"id":"train_13_00","audio":"audio/train_13_00.ogg","text":"Replace the Orrip bracket on pump three.",
 "language":"English","speaker_id":"af_aoede","session_id":"train-af_aoede","source_id":"train_13_00",
 "domain":"trained terms","split":"train","consent":true,
 "rights":"Synthetic voice af_aoede from Kokoro-82M, Apache-2.0; no person was recorded for this clip"}
```

The model sees the sound and a short header naming the language. It is scored on the transcript and on the end marker after it. The end marker matters: a model that never learns to stop will keep writing.

During training the model always gets the correct earlier words, whatever it would have written itself. This is **teacher forcing**. It makes training simple and it hides a whole class of failure, because in use the model reads its own earlier words, mistakes included. The same gap appears whenever a model feeds on its own output, and {{ch:dynamics-and-rollouts}} treats it as a principle of its own. Here the consequence is a rule: measure loss if you like, but choose the model by the transcripts it generates.

<a id="build-the-dataset-before-touching-the-optimizer"></a>
## Build the data before touching the optimizer

<a id="start-small-then-earn-more-data"></a>
### The practice set, and what its voices are not

You need recordings you may use. Colleagues' voices are personal data: ask first, write down what they agreed to, and remember that a trained model can keep names and phrases from its training clips. Permission to record a meeting is not permission to train on it, publish it, or send it to someone's API. *Dataset Production* covers consent and licenses in full.

So that you can run the project today, the companion includes 384 short clips. **Every voice in them is synthetic.** A text-to-speech model, Kokoro-82M under Apache-2.0, read written sentences aloud in 17 of its built-in voices [S26](#source-s26). Do not use a tool like this to copy a real person's voice, for this project or any other.

A second, separate check set comes from another program, MMS-TTS English. Its license is CC-BY-NC-4.0: **no commercial use** [S27](#source-s27). You can leave it out with `--skip-mms`. We use it only to test, never to train.

Nobody was recorded for this book, and the manifest marks every clip `synthetic_voice`. Such voices have hard limits. They are clean, close and patient. They never mumble, never turn away from the microphone, and never speak over a compressor. A gain here says the method works. It does not say your colleagues will be understood. For that you need your colleagues.

The set has 24 terms. Twelve are real workshop words, such as *circlip* and *trunnion*. Twelve are invented house names, such as *Quillbar* and *Orrip bracket*, whose spelling nobody could guess. Three things are held out:

| Held out | Training | Validation | Test |
|---|---|---|---|
| Voices | 10 | 3 others | 4 others |
| Sentence patterns | 12 | 3 others | 5 others |
| Terms | 16 | the same 16, plus 8 never trained | the same 16, plus the same 8 |
| Clips | 192 | 72 | 120 |

The eight untrained terms are the interesting column. They show whether the model learned to listen better, or learned sixteen words.

<a id="segment-and-align-never-blindly-crop-the-pair"></a>
### Never cut the sound without cutting the words

Suppose a two-minute recording holds ten sentences, and you keep the first eight seconds. If the row still carries all ten sentences, the target asks for nine sentences that are not in the sound. The only way for the model to lower its loss is to invent. You have trained the exact failure you will later call a hallucination.

Cut at pauses, keep each piece with its own words, and listen to both ends of the cut. Cutting only where it is quiet loses soft consonants and whispers. For long recordings, forced alignment proposes the cut points and you check the doubtful ones. The project refuses clips longer than 8 seconds; it never shortens one for you. Eight seconds is this project’s limit. The publisher also describes long recordings and streaming. Test streaming separately for delay and revisions to earlier words. [S01](#source-s01)

<a id="make-leakage-difficult"></a>
### Split by speaker and by session

Two clips from one phone call share a voice, a room and a topic. Put one in training and one in test, and the test asks what the model remembers. Move whole speakers and whole sessions together. If two people talk in one recording, they and all their other recordings form one group.

`prepare_audio.py` refuses a manifest where a `speaker_id`, `session_id` or `source_id` appears in two splits, or where two files are byte-for-byte the same. That needs at least three speakers. If your tool will serve one person only, you want a different test: that person's later sessions. Keep noisy or altered copies of a clip in the same split as the original.

For your own project, start with 20 to 50 clips to prove that the steps work. A pilot worth believing needs a few hours from several people. Both numbers are starting points and guarantee nothing.

<a id="preserve-transcript-policy"></a>
### Decide how words are written down

Is it "M8" or "M eight"? Do you write "um"? If half the labels say one and half say the other, the model is told both are right and the score punishes it either way. Decide before labeling, write the decision down, and keep the original label when you change one. Do not strip accents or merge letters of another writing system to make a score look better.

<a id="environment-and-artifact-plan"></a>
<a id="run-preparation"></a>
### Unpack the set and check it

From the companion folder, with the environment from {{ch:workspace}}:

```bash
python -m zipfile -e examples/asr/workshop_speech.zip data/speech
python examples/asr/prepare_audio.py data/speech/raw/manifest.jsonl data/speech/prepared
python examples/asr/make_probes.py --out data/speech/probes
```

The second command converts every clip to one channel at 16,000 samples per second, records its length, loudness and hash, and applies the split rules. The third makes the check sets: {{m:speech-adaptation:clips_ordinary}} clips of people reading books aloud, from LibriSpeech under CC BY 4.0 [S28](#source-s28), {{m:speech-adaptation:clips_nonspeech}} clips with no speech in them at all, and the {{m:speech-adaptation:clips_other_engine}} clips from the other program.

With your own recordings, write a manifest in the same format and start at the second command. If your files are stereo, listen first: averaging two channels is wrong when each channel holds a different person.

<a id="the-pinned-adaptation-experiment"></a>
## Try the free fix first, then train

<a id="establish-the-unadapted-baseline"></a>
### Two baselines, and one of them is strong

The first baseline is the unchanged model. The second costs one line. Qwen3-ASR accepts a text hint before the sound, and its card suggests using it for unusual words [S25](#source-s25). So give it the word list:

```text
Vocabulary: circlip, Nyloc nut, spudger, … Kobbin jig.
```

No training, no new files, and next week's part name is one edit away. An adapter has to beat this as well as the bare model.

<a id="what-is-actually-updated"></a>
### Train an adapter on the writing half

The language half learns; the audio encoder stays frozen. The reasoning is that the sounds are ordinary English sounds. What is missing is which letters to write for them. If your problem were a strange microphone or an accent the model cannot follow, the encoder would be the place to look.

```bash
python examples/asr/train_asr.py --out runs/asr-seed7 --seed 7
```

The script adds a rank-8 LoRA adapter ({{ch:adapters}}) to the attention layers of the language half: {{m:speech-adaptation:trainable}} trainable numbers beside {{m:speech-adaptation:total}} in all. Each update uses eight clips, one at a time, and adds up their gradients.

There is a small trap in that adding up. The loss of one clip is an average over its tokens. If you then average the eight losses, a clip of 5 tokens pulls as hard as a clip of 20. The script weights each clip by its token count, so every token counts the same:

```text
clip A:  5 tokens, mean loss 2.0      plain average of clips:  (2.0 + 0.4) / 2           = 1.20
clip B: 20 tokens, mean loss 0.4      weighted by tokens:      (5 × 2.0 + 20 × 0.4) / 25 = 0.72
```

Every 24 updates it scores the 72 validation clips in two ways: the loss with the right words handed over, and the error rate of transcripts the model writes itself. It keeps the adapter from every such point. The one with the lowest validation error rate wins, and ties go to the earlier one.

Choose on validation, then open the separate workshop test clips once. Both passes reuse the ordinary speech and nonspeech clips as regression probes. If they influence settings, collect fresh probes before claiming generalization.

```bash
python examples/asr/evaluate_asr.py --adapters runs/asr-seed7/best --out runs/asr-validation
python examples/asr/evaluate_asr.py --adapters runs/asr-seed7/best --out runs/asr-test --final-test
```

<a id="evaluate-recognition-not-just-readable-output"></a>
## Count the mistakes, then read them

<a id="wer-cer-and-a-worked-error"></a>
### Word error rate, by hand

Line up what was said with what was written, and count the fewest single-word changes that turn one into the other:

```text
said:     turn  the  pump  off
written:  turn       pump  on
                ^deleted   ^replaced
```

**Word error rate (WER)** is (replaced + deleted + inserted) ÷ words said. Here it is 2 ÷ 4 = 50%. Notice what the number cannot tell you: losing "the" is harmless and turning "off" into "on" is dangerous, and they count the same. So report the overall rate, and count the words you care about separately. This project calls that **term recall**: the share of clips in which the special term was written correctly.

Three rules keep the number honest. Add up the mistakes and the words over all clips before dividing, because an average of per-clip rates lets a one-word clip weigh as much as a long sentence. Expect values over 100% when a model inserts a lot. And when nothing was said there is nothing to divide by, so count the invented words instead.

**Character error rate (CER)** does the same with characters. Use it for writing systems without spaces: `你好世界` written as `你好世间` has one wrong character in four, 25%, while a word count would call the whole line wrong.

<a id="raw-and-normalized-scores-answer-different-questions"></a>
### Decide what counts as the same word

"Pump three." and "pump three" are the same to a mechanic and different to a computer. The scorer reports two versions: *raw* keeps capitals and punctuation, *lexical* ignores both. Neither knows that "3" and "three" match, or "Mr" and "mister". Public leaderboards use longer lists of such rules, so never compare your number with theirs. Comparing your own runs with one fixed scorer is fine.

<a id="what-the-speech-run-showed"></a>
## What the run showed

{{receipt:speech-adaptation}}

Take it one question at a time.

**The trained words worked.** With voices and sentences it had never heard, the adapter wrote every one of the sixteen trained terms correctly, for all three seeds. The unchanged model managed {{m:speech-adaptation:base_terms_trained}} and the word list {{m:speech-adaptation:wordlist_terms_trained}}.

**The untrained words got worse.** The model did not learn to listen better. On the eight terms it never trained on, it fell from {{m:speech-adaptation:base_terms_held_out}} to {{m:speech-adaptation:adapter_terms_held_out}}. Reading the transcripts shows how. Four of the eight are real words, such as *clevis pin* and *sprag clutch*, and the unchanged model knew them. After training it wrote "Clavus pin", "Spragg clutch" and "glan nut". It seems to have learned that a workshop note contains an odd name, and so it wrote odd names. Counted over both speech programs, the real words fell from {{m:speech-adaptation:base_held_out_words}} to {{m:speech-adaptation:adapter_held_out_words}}. The invented names hardly moved from a low start, {{m:speech-adaptation:base_held_out_names}} to {{m:speech-adaptation:adapter_held_out_names}}.

**The averages hid it.** Look at the first check, after 24 updates. In all three runs validation loss had dropped by two thirds and word error rate by more than half. The untrained terms had already lost a third of their score or more. If you watched only the first two numbers, you would call that a clean success.

**The word list is the better tool here.** Its overall error rate, {{m:speech-adaptation:wordlist_wer}}, is close to the adapter's {{m:speech-adaptation:adapter_wer}}, and it helps with all 24 terms because it can name all 24. With the other speech program, whose voice is further from the training clips, it won clearly: {{m:speech-adaptation:wordlist_other_engine_wer}} against {{m:speech-adaptation:adapter_other_engine_wer}}.

**Ordinary speech paid a little, perhaps.** The error rate on book readings went from {{m:speech-adaptation:base_ordinary_wer}} to {{m:speech-adaptation:adapter_ordinary_wer}}. All three seeds went the same way, but the difference is a handful of words. No workshop term turned up in a book reading.

So when is training worth it? When the list grows to hundreds of words and no longer fits comfortably in a prompt. When the problem is accents, noise or a manner of speaking, which no list can describe. And then put real words that must *not* change in the training set, next to the new names. That last advice follows from the failure above. We have not tested it.

<a id="silence-noise-and-hallucination-probes"></a>
### Give it nothing, and see what it writes

A transcriber in a workshop hears mostly not-speech. So the evaluation includes silence, hiss, mains hum, hammer-like taps, and real speech played backwards: sound with the rhythm of a voice and no words. The right transcript for all of them is empty.

No version passed. In five clips of pure silence, the unchanged model wrote things like "Okay." and "I'm not sure." Over all {{m:speech-adaptation:clips_nonspeech}} clips it invented {{m:speech-adaptation:base_nonspeech_words}} words, and the adapters about as many. The word list was far worse, at {{m:speech-adaptation:wordlist_nonspeech_words}} words. With nothing to hear, the model read its hint back: "Vocabulary: circlip, Nyloc nut, spudger, jubilee clip…", and so on to the end of the list, for every silent clip. The best tool for speech was the worst one for silence. You would never see it in a test set made only of speech.

For your own tool, add room tone from the real place, a distant speaker, a clipped recording and a whisper. A **voice activity detector (VAD)** in front of the model can skip empty stretches, and with a word list in the prompt you need one. It makes the opposite mistake: anything it wrongly calls silence is lost before the recognizer hears it. Test it on quiet speech too.

Repeated phrases, or many words for a short clip, are good reasons to send a transcript to a person. They prove nothing about the others. The model's own token probabilities are not a calibrated confidence, for the reasons in {{ch:decisions}}.

<a id="a-realistic-24-gb-planning-budget"></a>
### What it cost

Training took about {{m:speech-adaptation:train_minutes}} for each seed on a shared card, much of it spent writing validation transcripts, and held at most {{m:speech-adaptation:train_peak}} of GPU memory. The frozen model needs 2 bytes per number, about 1.6 GB; the adapter with its gradients and optimizer state adds a few tens of megabytes; the rest is activations for one short clip at a time. Training every weight in 32-bit numbers instead would need about 0.78 billion × 16 bytes = 12.5 GB before activations. Measure a complete update and evaluation before deciding whether that fits 24 GB.

The adapter file is about 9 MB. You can keep one for each site or customer beside a single copy of the model.

<a id="save-once-run-on-cpu-and-gpu"></a>
## Use it on one recording

```bash
python examples/asr/transcribe.py note.wav --adapter runs/asr-seed7/best --device cpu
python examples/asr/transcribe.py note.wav --vocabulary "circlip, Orrip bracket" --device cpu
```

The CPU is enough for single notes. A 3-second clip took two to four seconds on this busy computer, after loading. CPU and GPU use different number formats and can choose a different word now and then, so compare a whole set of clips before you call them equal. Keep the adapter together with its base model name, `receipt.json` and your transcript policy. Before you share an adapter, remember whose voices and phrases it was trained on.

<a id="what-was-tested-what-you-still-need-to-prove"></a>
### What you still have to prove

The clips are synthetic, the room is silent and the speakers never hesitate. Before anyone relies on your version, record a few people in the real place, with permission, and score those clips by hand. Report trained terms, untrained terms, ordinary speech and silence as four separate numbers.

<a id="your-next-experiment"></a>
<a id="exercises-speech"></a>
## Try it

1. Said: "close the red valve on tank two". Written: "close red valve on tank to now". Work out the word error rate by hand. Then say which of the mistakes could hurt someone.
2. Add fifty made-up words to the word list and score validation again with `--vocabulary`. Predict two things first: will the 24 real terms suffer, and what will the silent clips contain?
3. Train with one voice: keep only the `af_aoede` rows of `train.jsonl` in a copy of the prepared folder. Predict which falls more on validation, the trained terms or the untrained ones.
4. The principle does not need sound. A program learns to fill in a form from support emails: product, date, problem, wanted outcome. Long emails are cut to their first 300 words, and the form stays complete. What will the program learn? How would you prepare the rows instead?

**Checkpoint.** You can say why cutting a clip without its words teaches invention, work out a word error rate by hand, and name a number that got worse while the loss got better.

<a id="current-cohere-models-know-which-category-you-are-studying"></a>
## Other speech models, as of October 2026

Nothing in this section was run for this book. It comes from model cards and published code read on 2 October 2026, and it will age.

One vendor's name can cover models for quite different jobs. Cohere is a good example. Read the input and output columns before you look for a training recipe.

| Model | Input to output | Size and terms |
|---|---|---|
| Cohere Transcribe 03-2026 | Speech to text, 14 languages | 2B, Apache-2.0, asks for contact details before download [S04](#source-s04) |
| Cohere Transcribe Arabic 07-2026 | Arabic or English speech to text | 2B, Apache-2.0, same request [S06](#source-s06) |
| North Micro Vision Instruct | Images and text to text | 2.4B, Apache-2.0 [S08](#source-s08) |
| Tiny Aya global | Text to text, many languages | 3.35B, CC-BY-NC-4.0 [S09](#source-s09) |
| Command A+ 05-2026 | Text and images to text | 218B in total, 25B used per token, Apache-2.0 [S10](#source-s10) |
| Embed v5.0, Rerank v4.0 | Vectors; ranking | Offered as services; no public weights found [S07](#source-s07) |

Four separate questions hide behind "can I use it?": may you download it, does the license allow your use, does the code support training, and does it fit your card. An open license does not remove a download form, and an API does not give you weights to train.

<a id="what-cohere-transcribe-actually-does"></a>
### What Cohere Transcribe actually does

Its encoder is a **Conformer**, which mixes short local filters with attention across the whole clip, because speech has both quick sounds and long dependencies [S11](#source-s11). A smaller decoder writes the text one token at a time, like the model in this chapter [S05](#source-s05). The card says it has no word timings and does not name speakers, that switching languages mid-sentence is difficult, and that it may write text for sounds that are not speech [S04](#source-s04).

<a id="is-cohere-locally-trainable"></a>
<a id="optional-cohere-local-comparison"></a>
### Is Cohere locally trainable

The Transformers code accepts labels and returns a loss, so a training step should be possible [S12](#source-s12). We found no tested recipe for a single card. The vendor's own fine-tuning repository lists text models only [S13](#source-s13). Updating all 2 billion weights with AdamW in 32-bit numbers needs about 2 × 16 = 32 GB before any activations, so on 24 GB you would freeze the encoder or train an adapter, as this chapter does. To compare it with your model, give both the same clips and the same scoring. A leaderboard average and your workshop error rate are not on the same scale.
