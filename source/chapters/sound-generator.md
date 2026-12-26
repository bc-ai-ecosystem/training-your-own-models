<a id="project-build-a-tiny-sound-generator-from-random-weights"></a>
# Project: build a tiny sound generator from random weights

You want a hundred different pings for a game, not one ping a hundred times. In {{ch:diffusion-principles}} a network turned noise into points in a plane. Here the same method makes half-second sounds, and every part of it is trained by you, from random weights, in minutes.

The hard part is not getting a loss to fall. It is finding out whether the sounds are any good, and whether they are new.

> **Principle.** Judge a generator by its output: measure generated examples and real held-out examples in exactly the same way, class by class, and compare the spread as well as the middle. The training loss cannot tell you how the result sounds.
>
> **Use it when** any answer from a whole range is right. **It misleads when** your measurements miss what a listener notices, so always listen as well.

<a id="one-diffusion-model-several-audio-jobs"></a>
## One method, several audio jobs

- **A class to a family of variations.** This project. A class number is a finite choice; the model does not understand sentences.
- **A text prompt and a duration to a sound effect.** The same method, with a text encoder and far more data.
- **Audio with a gap to repaired audio.** Needs a model trained with that input. This one was not.
- **Acoustic features to a waveform.** A **vocoder**. The feature settings must match its training exactly.

For transcription, detection or speaker recognition, use a model trained to recognize ({{ch:speech}}). A generator is the wrong tool.

<a id="audio-project-step-1-listen-to-the-training-problem"></a>
## Step 1: listen to the training problem

From the companion folder:

```bash
python examples/diffusion/make_tiny_sfx.py --out data/tiny_sfx --per-class 800
```

You now have 2,400 mono WAV files that a formula made: thumps, pings and hisses. 1,920 are for training, 240 for validation, 240 for the test. Play several from each folder at low volume. If you cannot tell the classes apart, a model has no chance.

<a id="waveform-sample-rate-channels-and-duration"></a>
### What the network sees

{{Ch:speech}} explains [waveforms and sample rates](#waveforms-frames-and-log-mel-features). Each clip here is 8,192 samples at 16,000 per second, so 0.512 seconds. One batch is a tensor of shape `[batch, 1, 8192]`: one channel, 8,192 numbers between -1 and 1. The clips are created at 16 kHz, so nothing needs resampling.

Length is expensive. Ten seconds of stereo at 44.1 kHz is 882,000 numbers, 108 times as many as one of these clips.

One row of the manifest:

```text
path,label,split,group,source,rights,sha256
ping/ping_0000.wav,ping,train,ping_0000,synthetic_book_generator_seed_123,generated_locally_no_recorded_people,<actual checksum>
```

The trainer checks every file against its checksum before use. A `group` names the original recording. All windows cut from one recording belong to one split; {{ch:data}} shows what goes wrong otherwise.

Look at the numbers too, not just the shape. The loudest sample in the set is 0.8, but a typical one is much smaller: the standard deviation over all training clips is 0.10. The noise we will add has a standard deviation of 1. Remember that; it comes back.

<a id="audio-project-step-2-the-smallest-useful-full-training-loop"></a>
## Step 2: train the whole network

First prove that the parts fit together, with one update and one clip:

```bash
python examples/diffusion/tiny_audio_ddpm.py train --data data/tiny_sfx --out runs/audio-smoke --steps 1
python examples/diffusion/tiny_audio_ddpm.py sample --checkpoint runs/audio-smoke/step-1.pt \
  --class-name ping --n 1 --out samples/audio-smoke
```

The clip will be noise. That is fine: shapes match, the checkpoint loads and a valid WAV file comes out. Then the real run:

```bash
python examples/diffusion/tiny_audio_ddpm.py train --data data/tiny_sfx --out runs/audio
```

The trainer prints how many parameters there are and how much of a clip one output can see. Every 500 updates it prints the error on training data and on a fixed set of noisy validation clips, for each class. To stop early and go on later, pass the latest checkpoint with `--resume` and the same `--out`. It refuses to resume if the data, the code or a setting that matters has changed.

<a id="read-the-audio-training-loop-in-ordinary-language"></a>
### The contract for this model

| Part | Here |
|---|---|
| Data | Waveforms times 8, in `[-6.4, 6.4]`, spread 0.82 |
| Target | Velocity, `a * noise - s * clip`, with `a² + s² = 1` |
| Loss | Mean squared error, all 256 noise levels equally often |
| Schedule | Cosine: signal and noise power add to 1 at every level [D17](#source-d17) |
| Sampler | DDPM: 256 steps, each adding a little fresh noise back [D01](#source-d01) |

Each update takes a batch of clips and their class numbers, draws one noise level per clip, mixes, replaces about one label in ten by "no label", and asks the network for the velocity. The class is a hint. It is never the target, and nothing teaches the model to turn a hiss into a ping.

The network is a **U-Net**. It shortens the waveform three times by a factor of four, works on the short version, where one step covers a long stretch of time, and then expands it again. Skip connections carry the fine detail across. The noise level and the class adjust the features in every block. DiffWave is a well-known larger model that also works directly on waveforms [D18](#source-d18).

<a id="why-these-audio-hyperparameters-are-small"></a>
### Why these settings

- **8,192 samples.** Long enough for one short event, far too short for a phrase or a room.
- **Batch 32, learning rate 0.0002, 6,000 updates.** That is 192,000 clips drawn with replacement, about 100 passes over the training set.
- **256 noise levels.** They have nothing to do with the number of updates.
- **A slow copy of the weights.** After each update a second network moves 0.1% of the way toward the trained one (an exponential moving average). It is steadier, and it is the one that generates. In the first few hundred updates it lags far behind.
- **Label hidden in 10% of clips.** This allows [guidance](#ask-for-something-conditioning-and-guidance) later.
- **Velocity, a gain of 8, and layers that see the whole clip.** The first edition had none of the three, and its model was poor. The story is in [the next step](#the-first-recipe-failed-quietly).

<a id="audio-project-step-3-generate-and-compare-every-class"></a>
## Step 3: generate and compare every class

```bash
python examples/diffusion/tiny_audio_ddpm.py sample \
  --checkpoint runs/audio/step-6000.pt --n 64 --out samples/audio
python examples/diffusion/audit_audio.py \
  --data data/tiny_sfx --samples samples/audio --out runs/audio-audit
```

Listen first, quietly. A bad generator can be loud. The sampler writes files at the level the model produced and does not make each one equally loud, so level problems stay visible.

<a id="an-audio-evaluation-sheet-that-answers-the-task"></a>
### What the audit measures

The audit asks three questions of the generated clips, and asks the same of real clips the model never saw:

1. **Is it the class you asked for?** A small classifier, fitted on real training clips, sees only brightness, tone against noise, and length.
2. **Does it cover the range?** Strongest pitch, length, loudest sample, and two signs of a dirty signal: background level in the first 4 ms, before any real sound starts, and **offset**, the average of the waveform. A clean waveform swings around zero.
3. **Is it a copy?** Its similarity to the closest training clip.

For each feature the **gap** is the empirical Kolmogorov–Smirnov distance. Sort the values and find the largest difference between the two fractions at or below a cutoff. Two real samples give about 0.1 here. A sample compared with itself gives zero.

{{receipt:sound-generator}}

![Spectrograms, real above generated, the first four clips of each class. Generated thumps look like real ones. Generated pings show the same two lines as real pings, with a slight wobble and a fainter upper line. Generated hisses fade like real ones.](assets/figures/sound-generator-spectrograms.png)

These are the first four clips of each class, not the best four. A **spectrogram** shows time to the right, pitch upward, and energy as darkness. Hear the first clip of each class, at low volume to begin with:

| Class | Real | Generated |
|---|---|---|
| Thump | <audio controls preload="none" src="assets/audio/sound-real-thump.wav" aria-label="Real thump"></audio> | <audio controls preload="none" src="assets/audio/sound-generated-thump.wav" aria-label="Generated thump"></audio> |
| Ping | <audio controls preload="none" src="assets/audio/sound-real-ping.wav" aria-label="Real ping"></audio> | <audio controls preload="none" src="assets/audio/sound-generated-ping.wav" aria-label="Generated ping"></audio> |
| Hiss | <audio controls preload="none" src="assets/audio/sound-real-hiss.wav" aria-label="Real hiss"></audio> | <audio controls preload="none" src="assets/audio/sound-generated-hiss.wav" aria-label="Generated hiss"></audio> |

Take the good news first. Every generated clip is recognized as the class you asked for. Pitch covers nearly the same range as in real clips: the middle 90% of the generated pings lie between {{m:sound-generator:ping_peak_hz_p5}} and {{m:sound-generator:ping_peak_hz_p95}}, the real ones between {{m:sound-generator:ping_peak_hz_real_p5}} and {{m:sound-generator:ping_peak_hz_real_p95}}. The hisses are close in pitch, length and loudness.

Now what is still wrong:

- **Pings are short and quiet.** Their median length is {{m:sound-generator:ping_length_ms}} against {{m:sound-generator:ping_length_ms_real}} for real ones, with a gap of {{m:sound-generator:ping_length_ms_gap}}. The upper tone fades too fast, and the pitch wobbles where a real ping is perfectly steady.
- **Nothing is silent.** Real pings and hisses start after a few milliseconds of true silence. Generated ones have a faint noise there: {{m:sound-generator:ping_lead_in_db}} relative to the peak for the median ping. That is quiet, and it is not silence. The gap is 1.00: a detector that listened only to the first 4 ms could tell every generated ping and hiss from a real one.
- **No listener has rated them.** All of this comes from measurement. A panel of a few people, with shuffled files and no labels, is the next honest step.
- **The classifier no longer helps.** It says 100% for real and generated clips alike. It answered its question, and the remaining faults lie outside it. When a measure reaches its ceiling, you need a stricter measure.

<a id="the-first-recipe-failed-quietly"></a>
### The first recipe failed quietly

The first edition of this book printed a recipe for this model that nobody had run on a GPU: noise as the target, no gain, batch 4, 10,000 updates. Its loss fell smoothly to a small number. Then we measured the sounds.

![Spectrograms of four pings each. Real pings show two steady lines. Pings from the first recipe are smeared patches with a dark line at the very bottom, and one contains two separate onsets. Pings from the new recipe show two lines again, slightly wavy.](assets/figures/sound-generator-pings.png)

This is the first of those pings from the first recipe:

<audio controls preload="none" src="assets/audio/sound-first-recipe-ping.wav" aria-label="Ping from the first recipe"></audio>

{{receipt:sound-generator-recipes}}

The hisses were fine. The pings were hopeless: no steady pitch, and one clip has two of them. Many clips sat on a large offset, a constant push that makes a loudspeaker click. We changed three things, each for a reason.

**What does a small error become?** This is the weak end of the noise target from {{ch:diffusion-principles}}, in numbers. At the noisiest level the mix holds a fraction `a = 0.006` of the clip. Suppose the predicted noise is off by 0.01 on average. In the loss that is `0.01² = 0.0001`, and nobody will notice it. To get the clip, the sampler divides by `a`: `0.01 / 0.006 = 1.6`. The first guess is off by more than the loudest sample a file can hold. The velocity target needs no such division, so the same error stays 0.01.

**How loud is the data next to the noise?** The clips have a standard deviation of 0.10 and the noise has 1. Halfway through the schedule, where both get the same factor, the noise carries 100 times the power of the sound. Most training examples then teach nearly nothing about the sound. Multiplying every clip by 8 before mixing brings the two close (0.82 against 1). Dividing by 8 after sampling also makes a leftover error 8 times quieter. Karras and colleagues build the spread of the data into their models for a similar reason [N03](#source-n03). The gain is part of the contract, so it is stored in the checkpoint.

**Can the network see enough?** One output of the old network depended on 171 ms of a 512 ms clip. We were sure that this explained the clip with two pings: a part that cannot see the first ping cannot know that it has happened. Two extra layers that look further apart raise the reach to 571 ms, the whole clip.

Then we took each change out of the new recipe again, one at a time.

- Without the gain, only {{m:sound-generator-recipes:nogain_ping}} of the pings were recognized, and the background was much louder.
- With noise as the target, it was {{m:sound-generator-recipes:noise_ping}}, with about ten times the offset.
- With the short reach, it was still {{m:sound-generator-recipes:short_ping}}. The pings came out shorter, and that was nearly all.

So the reason we were surest of was the least important one. A likely reason, which we did not test: the sampler calls the network 256 times, and what one call cannot see can travel a little further with each call. The class number tells every part of the clip what to expect as well. We kept the longer reach because the lengths were better, and we no longer believe the story we told about it.

Nor does the gain work alone. Added to the first recipe with nothing else changed, it made the offset larger ({{m:sound-generator-recipes:firstgain_offset}} of the peak), and only {{m:sound-generator-recipes:firstgain_ping}} of the pings were recognized. Repairs interact. Test the whole recipe, then take parts away.

The losses in these runs cannot be compared with each other, because the target and the gain change what the loss measures. The first recipe ended with the smallest loss of all and some of the worst sounds. Only the audit, which looks at finished clips, can choose between them.

<a id="is-it-copying"></a>
### Is it copying?

Compare each generated clip with all 1,920 training clips and keep the closest match. The number alone means little. Two thumps are alike because thumps are alike. What you need is the same number for real clips the model never saw:

| Similarity to the closest training clip, highest value | Generated | Real, held out |
|---|---:|---:|
| Thump | {{m:sound-generator:thump_near_max}} | {{m:sound-generator:thump_near_real_max}} |
| Ping | {{m:sound-generator:ping_near_max}} | {{m:sound-generator:ping_near_real_max}} |
| Hiss | {{m:sound-generator:hiss_near_max}} | {{m:sound-generator:hiss_near_real_max}} |

These maxima compare 64 generated clips with 80 real clips per class. The larger sample has more chances for a close match. No generated maximum exceeded its real counterpart here. Inspect close pairs by ear, especially similar thumps that make copies hard to spot.

<a id="audio-inference-on-gpu-and-cpu"></a>
## Use it without the GPU

Add `--device cpu` to the training and sampling commands only. The audit takes no device flag. Each clip needs 256 passes through the network, so on a processor you wait minutes for a handful of clips. That is fine for a check. Shapes, weights and arithmetic (32-bit floats) are the same on both devices, but the results need not match digit for digit.

Nothing else has to travel with the model. There is no tokenizer, codec or vocoder. The checkpoint stores its side of the contract: classes in order, length, sample rate, schedule, target and gain. The loader reads them, and refuses a checkpoint whose classes, length or schedule differ from the code. Map reordered labels back to the saved order before loading. A new clip length needs a separate compatibility check.

<a id="audio-project-step-4-replace-synthesized-clips-carefully"></a>
## Step 4: use your own sounds

A good next experiment is a narrow set of your own non-vocal sounds: keyboard clicks, hand percussion, doors, small tools. A folder of songs is a much harder task, with other people's rights attached.

The loader accepts one format: mono, 16-bit, 16 kHz, exactly 8,192 samples. It refuses anything else, so that a sample-rate mistake cannot quietly train the wrong thing. Write a new manifest and change `CLASSES` in both scripts. A checkpoint only fits the class list it was trained with.

1. Keep the original recordings unchanged, with a note on where they came from and who allowed what.
2. Check the channels before you average stereo to mono. Channels in opposite phase cancel out.
3. Resample with a real resampler, and write down both rates.
4. Cut windows around the event. A random window may hold only silence.
5. Pad short clips only if you must. This model treats padding as part of the sound and will learn to generate it.
6. Drop damaged and clipped files. Never divide a silent clip by its tiny peak.
7. Use one gain for the whole set. Setting every clip to the same peak erases loudness differences and lifts background noise.
8. Split by recording session first, then cut windows. Listen to the finished files.

Half a second at 16 kHz cannot hold cymbal shimmer, stereo space or a long decay. If your sound needs those, choose the length, rate and channels before the long run, and measure memory again.

<a id="voice-music-and-dataset-provenance"></a>
### Voices and music

A recorded voice identifies a person even when the file name does not. Get informed permission for training and for generation, and be able to find and delete that person's recordings later. A public video is not permission. Do not generate words in a real person's voice and let anyone think they said them.

Music carries several rights at once: the composition, the performance and the recording. *Dataset Production* covers licenses and records. The sounds in this project come from a formula, which is why they are free of all this.

<a id="after-the-tiny-project-pretrained-audio-adaptation"></a>
## Pretrained audio models, as of October 2026

Larger systems turn text into sound with three parts: an autoencoder that compresses the waveform, a text encoder, and a denoiser that works on the compressed form. {{Ch:image-adapter}} shows the same structure for pictures. Before you adapt the denoiser, pass your own sounds through the autoencoder and back. If metallic clicks come out dull, no amount of denoiser training will fix them.

We inspected these on 2 October 2026 and ran none of them.

| Model | What its card or code says | Before you train it |
|---|---|---|
| Stable Audio Open 1.0 | Text to stereo, 44.1 kHz, up to 47 seconds [D19](#source-d19) | Training code exists in `stable-audio-tools`, without a tested recipe for one card [D21](#source-d21) |
| Stable Audio Open Small | Up to 11 seconds, few sampling steps after **distillation** [D20](#source-d20) | A distilled model has a different contract; ordinary noise-prediction training may break it |
| Stable Audio 3 | Separate base models for training and finished models for use [D22](#source-d22) | Its `train_lora.py` accepts only base models [D24](#source-d24) |

Stable Audio 3 is the one with an official adapter route. If you try it:

1. Use a separate environment; the project pins its own PyTorch [D25](#source-d25). Record the commit and the model revision.
2. Read the license and access terms. The small sound-effects model also carries Gemma terms for its text encoder [D26](#source-d26).
3. Run `python scripts/train_lora.py --help` and pick a listed base model.
4. Start with a few seconds of audio, batch 1 and a small adapter. Demo generation can use a longer clip than your training crop, so watch its memory separately.
5. Compare with the unchanged base: same prompts, durations and seeds, including prompts outside your domain.

Its published memory figures come from different settings and partly from data-center inference [D22](#source-d22) [D23](#source-d23). They do not tell you what your training run needs. Measure one step.

<a id="read-a-public-training-process-after-building-your-own"></a>
### Read someone else's training code

Open the original DDPM repository [D28](#source-d28) and find three functions: one that mixes in noise, one that builds the target, one that takes a sampling step. Its environment is from 2020, so read it rather than run it. Then find the same three in DiffWave, and see where its mel features enter [D29](#source-d29). You are looking for the five parts of the contract.

<a id="try-it-sound-generator"></a>
## Try it

Predict first, then run or calculate.

1. **By hand.** At one noise level the mix holds a tenth of the clip (`a = 0.1`). A network that predicts noise is off by 0.02 on average at that level. How far off is its guess at the clip? How loud is that error in the file, with a gain of 1 and with a gain of 8? Compare both with a typical clip, which has a standard deviation of 0.10.
2. **Turn up the guidance.** Sample the finished model with `--guidance 3` and run the audit again. All classes are already recognized. So what can still change, and for which class would you worry?
3. **Read a claim.** A colleague says: "I added the gain and the velocity target, and 100% of my pings are recognized. The gain did it." Which of our runs supports that, which one speaks against it, and what would you run next?
4. **Other data.** You train the same kind of model to produce plausible heating curves: 24 hours of room temperature, one value per minute, for "weekday" and "weekend". What must the network's reach be? Name one measure for a single curve, one for the range of curves, and one for copying, each with its comparison to real data.

<a id="end-of-project-checklist"></a>
## End of project checklist

You are ready to move on when you can answer these questions without memorizing a model list:

1. What is the shape and numeric range of a clean example?
2. What condition is given to the network, and what exact target does its loss compare against?
3. Which components are frozen and which are optimized?
4. What does one optimizer step mean, and how many examples does it represent?
5. Which noise schedule and sampling rule interpret the network's outputs?
6. What can the validation experiment establish, and what remains untested?
7. What are the source rights and consent for the data?
8. What is the measured peak memory of the actual configuration, including evaluation?
9. Can you load a saved artifact in a fresh process and reproduce the evaluation setup?
10. Does the model do something useful beyond reproducing training examples?

If you can answer those, the next model family is a controlled engineering change rather than a new collection of unexplained flags.
