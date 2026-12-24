<a id="from-a-language-model-to-a-decision-model"></a>
# Project: turn a language model into a decision model

<a id="the-project-read-a-situation-score-the-allowed-answers"></a>
## The project read a situation score the allowed answers

Suppose your program receives this message:

> My parcel was delivered to the wrong building. Can you help me find it?

You want to choose one of three queues: billing, delivery, or account access. A chat model might generate a sentence, or spell a JSON object one token at a time. A decision model can instead return three numbers. Your program turns those numbers into a typed result.

That is the engineering goal in this chapter. It is narrower than building a general assistant, and more substantial than asking a chat model to write a confidence percentage. You will learn where those numbers come from, which existing weights can be reused, which new weights need training, and how to test whether the resulting probabilities mean anything useful.

<a id="jev-kev-clm-and-jepa-are-different-names"></a>
### Jev Kev CLM and JEPA are different names

TypeSafe's Jev is a hosted decision model. Its official launch describes finite typed outputs, parallel probability outputs, and a training method called Reinforcement Learning for Calibrated Decisions, or RLCD. The public pages inspected for this book do not establish a reproducible implementation of its internal architecture or RLCD. We therefore do not claim to reproduce Jev itself. Finite output types also do not guarantee correct decisions: a model can confidently choose the wrong permitted answer. [J01](#source-j01), [J02](#source-j02)

Kev is an open implementation with similar behavior. Its source exposes the model, formatting, training, and serving. It has a 0.8B release, which is relevant to our small-GPU scope. Kev cites a community reverse-engineering article; the article explicitly labels its account of Jev's internals as speculative. Evidence about Kev is not evidence that proprietary Jev has identical layers. [J03](#source-j03), [J04](#source-j04)

Contrastive-LM's CLM takes a different route: it separately represents a state and candidate actions, then compares their vectors. Its released reference encoder is Qwen3-8B, outside this book's training-example size limit. We study the idea and implementation without pretending that its learned head works unchanged on a smaller encoder. [J05](#source-j05)

JEPA, a joint-embedding predictive architecture, is a separate research concept. It is not an expansion of the name Jev. Nothing in the conversion below requires calling Jev a JEPA model.

The practical progression is:

1. Understand a small decoder backbone using Qwen3-0.6B as a concrete example
2. Replace text-generation readout with an option-scoring readout
3. Train and evaluate that decision model
4. Add independent questions and shared-prefix serving
5. Compare that design with a separately encoded, CLM-style scorer

<a id="run-the-complete-option-pointer-project-first"></a>
## Run the complete option pointer project first

The companion implementation is examples/decision_pointer/decision_pointer.py. It is an original educational conversion of Qwen3-0.6B, not a reproduction of private Jev training, the Kev checkpoint, or the CLM checkpoint. Start with the executable workflow, then use the architecture sections below to understand the changed head.

Open a fresh terminal at the companion root and create a separate Python 3.12 environment. The commands below use the same inspected torch 2.12.1 and Transformers 5.18.0 reference releases as the small-LLM project. Choose the official CUDA wheel only when the driver and GPU support it; a separate CPU environment can use the CPU index instead. Package resolution and model runtime were not executed during book preparation. [F15](#source-f15) [L04](#source-l04)

```bash
cd examples/decision_pointer
python -m venv .venv-pointer
source .venv-pointer/bin/activate
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install transformers==5.18.0

# CPU alternative in a separate environment:
# python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu

python make_toy_data.py
python test_numerics.py
```

The dependency-free tests can also be run before installing torch. They check thirty original toy records, group isolation, option indexing, shuffled-label alignment, overlength rejection, stable softmax/NLL, and probability metrics. They do not execute a neural model. A passing fixture prints PASS and an illustrative probability vector near [0.575975, 0.283995, 0.140029].

Each record contains id, group, state, question, options, and label. Options have an ID and text; label names the correct option ID. The numerical target is recomputed when training shuffles option order. Related records share a group and must stay in one split. The twelve training, six development, six calibration, and six test examples are deliberately tiny plumbing fixtures. Six calibration records cannot establish reliable real-world calibration.

<a id="train-a-head-and-then-the-complete-model"></a>
### Train a head and then the complete model

A useful first comparison freezes the backbone and trains the new pointer projections. The next run updates the entire backbone and head. Both use fresh output directories and the same immutable Qwen revision verified for the LLM project. [L03](#source-l03)

```bash
python decision_pointer.py train \
  --train data/train.jsonl --dev data/dev.jsonl \
  --run runs/head-smoke --epochs 1 --mode head \
  --max-length 256 --accum 8 --device cuda --precision bf16 \
  --revision c1899de289a04d12100db370d81485cdf75e47ca

python decision_pointer.py train \
  --train data/train.jsonl --dev data/dev.jsonl \
  --run runs/full-smoke --epochs 1 --mode full \
  --max-length 256 --accum 8 --device cuda --precision bf16 \
  --revision c1899de289a04d12100db370d81485cdf75e47ca
```

BF16 means supported CUDA autocast here. The backbone parameters and AdamW buffers remain FP32, so the memory inventory must include them. CPU training uses --device cpu --precision fp32 and may be slow even though the same mathematical task is supported. A strict pre-download parameter check rejects an accidentally oversized backbone. The code does not use device_map=auto as a training-memory workaround.

--epochs controls complete training traversals. --accum combines one-example microbatches and correctly scales the final partial accumulation group. --max-length is a hard limit including evidence, question, candidates, and readout; excessive inputs fail rather than silently losing evidence. --mode head or full chooses what changes. --pointer-width defaults to 256, setting the new projection dimension. --backbone-lr defaults to 0.00002 and --head-lr to 0.001 because a new random head and pretrained weights need not use the same update scale. These are starting settings to evaluate, not optimized claims.

--weight-decay defaults to 0.01. --warmup-fraction uses the first tenth of updates to ramp the rate, followed by decay. --clip caps gradient norm at 1.0. --seed controls initialization and shuffling. --checkpointing recomputes activations to reduce memory and is on by default. --device and --precision select execution and numeric policy. --revision pins the base checkpoint. --run names a new artifact directory.

The run saves its initial random-head development results as untrained_head_dev.json, then selects the lowest-development-NLL checkpoint. It writes backbone safetensors, tokenizer files, head.pt, configuration, training history, and metrics. The complete directory is required for inference. The random-head result is a plumbing baseline; meaningful quality claims should also compare an unchanged or restricted-label language-model baseline.

This short reference does not implement optimizer resume. An interrupted training experiment starts again in a new directory. Do not infer recovery support from the fact that an inference checkpoint exists.

<a id="calibrate-without-training-on-the-calibration-examples"></a>
### Calibrate without training on the calibration examples

Fit a positive temperature using only the dedicated calibration split, then evaluate the untouched test split:

```bash
python decision_pointer.py calibrate \
  --run runs/full-smoke --data data/calibration.jsonl \
  --output runs/full-smoke/calibration.json \
  --device cuda --precision bf16

python decision_pointer.py evaluate \
  --run runs/full-smoke --data data/test.jsonl \
  --calibration runs/full-smoke/calibration.json \
  --output runs/full-smoke/test.json \
  --device cuda --precision bf16
```

The calibrator searches 201 log-spaced temperatures from 0.1 to 10 to minimize calibration NLL. A result at the edge of that range needs investigation. The saved calibration is bound to the checkpoint identity and cannot be silently reused with another trained run. Do not choose a temperature again after looking at test outcomes.

The test report includes accuracy, negative log likelihood, multiclass Brier score, reliability-bin counts, and a coverage/error-rate example at probability 0.9. That threshold is an illustration, not an approved action policy. Replace the toy splits with sufficient independent evidence before selecting a real abstention rule.

<a id="predict-a-genuinely-new-decision-on-cpu-and-gpu"></a>
### Predict a genuinely new decision on CPU and GPU

Save the following one-line record as fresh.jsonl in this project directory. The label is omitted because inference does not know the answer.

```json
{"id":"fresh_001","group":"fresh_conversation_001","state":"The delivery notice says my parcel was left at a different building.","question":"Which queue should review this?","options":[{"id":"billing","text":"Payments and invoices"},{"id":"delivery","text":"Couriers and missing parcels"},{"id":"access","text":"Sign in and passwords"}]}
```

```bash
python decision_pointer.py predict \
  --run runs/full-smoke --data fresh.jsonl \
  --calibration runs/full-smoke/calibration.json \
  --output runs/full-smoke/fresh-cpu.json \
  --device cpu --precision fp32

python decision_pointer.py predict \
  --run runs/full-smoke --data fresh.jsonl \
  --calibration runs/full-smoke/calibration.json \
  --output runs/full-smoke/fresh-gpu.json \
  --device cuda --precision bf16
```

Both commands reconstruct the same formatting, tokenizer, backbone, pointer weights, and calibration. They return candidate probabilities and decisions rather than generating text. Compare top-choice agreement, probability differences, and threshold crossings across devices. A generic text-generation pipeline does not know this custom head, and exporting the base alone does not preserve the pointer.

The full neural workflow above is source-reviewed and syntax-checked, not runtime-tested on the authoring computer. Your acceptance test must include model loading, finite forward/backward, parameter updates, save/reload, and both intended inference targets. Now examine the architecture to understand why this code needs this particular input format and target.

<a id="revisit-the-backbone-before-changing-its-output"></a>
## Revisit the backbone before changing its output

A parameter is a learned number saved in a checkpoint. An activation is a temporary number produced while processing an input. A layer is a function that transforms activations, usually using parameters. A tensor is an array with a shape. The shape describes how many numbers lie along each axis.

We will write B for batch size, T for token count, D for hidden width, V for vocabulary size, and K for the number of allowed answers. A batch is simply several examples processed together. With B = 2, T = 128, and D = 1024, a hidden-state tensor has shape [2, 128, 1024]. It contains 262,144 numbers. Every token in every example has a vector of 1,024 numbers.

Those numbers are not a list of human-readable facts. One dimension does not reliably mean anger and another delivery. Meaning is distributed across many dimensions, and the useful representation changes from layer to layer.

<a id="1-tokenization-text-becomes-integer-ids"></a>
### 1 Tokenization text becomes integer IDs

A tokenizer splits text into pieces and maps each piece to an integer. Pieces can be words, fragments of words, punctuation, whitespace patterns, or special markers. Token count is not word count. Changing the tokenizer changes the mapping between text and embedding rows; it is therefore part of the model's identity.

Imagine a tiny vocabulary where `parcel` has ID 12 and `lost` has ID 19. Tokenization might turn a short sentence into [5, 12, 8, 19]. The real Qwen vocabulary is much larger; these four numbers are only a teaching example.

A padded batch is a rectangular array of IDs, shape [B, T]. Short examples receive padding IDs. A padding mask marks which positions contain real input. This mask is different from the causal mask that controls the direction in which information can flow.

<a id="2-embeddings-an-integer-becomes-a-vector"></a>
### 2 Embeddings an integer becomes a vector

The input embedding is a table E with shape [V, D]. Looking up token 12 retrieves row 12. The table is learned during training. If a miniature model had V = 20 and D = 4, its embedding table would contain 80 parameters.

For a toy token vector [0.2, -0.4, 0.1, 0.7], each coordinate is an ordinary floating-point number. Nothing is generated yet. We have only converted IDs into initial activations.

Qwen3-0.6B's published configuration has D = 1024 and V = 151936, so its input table contains 151936 × 1024 = 155,582,464 values. Its word embeddings are tied: the language-model output projection shares that table. Removing the output operation therefore does not remove the input table or save another independent copy of those weights. [J06](#source-j06)

<a id="3-positions-order-must-enter-the-computation"></a>
### 3 Positions order must enter the computation

The same words in different orders can mean different things. A model needs information about position. Some transformers add a learned position vector to each token embedding. Qwen3 instead uses rotary positional embeddings, RoPE, inside attention.

The basic rotation is easiest to see in two dimensions. A vector pair [a, b] is rotated by an angle theta into [a cos(theta) - b sin(theta), a sin(theta) + b cos(theta)]. Different positions receive different angles. For [1, 0], an angle of zero gives [1, 0]; an angle of pi/2 gives [0, 1]. Real RoPE applies coordinated rotations to many pairs of query and key coordinates. This makes attention comparisons sensitive to relative position.

You do not fix long-context behavior merely by increasing a number in a configuration file. The positional scheme, the training lengths, the attention implementation, and available memory must all support the new setting. [J07](#source-j07)

<a id="4-attention-a-token-reads-other-tokens"></a>
### 4 Attention a token reads other tokens

Attention mixes information across positions. Consider the word `it` in a sentence about a parcel. The network needs a way for the representation at `it` to use evidence from `parcel`. It learns three projections:

- Query: what information this position seeks
- Key: what information another position offers for matching
- Value: the information transferred when that position receives attention

These descriptions are intuitions, not literal labels assigned by the programmer. Each projection is a learned matrix multiplication.

For a toy query q = [1, 0], two keys k1 = [1, 0] and k2 = [0, 1] have dot products 1 and 0. Divide by the square root of the key width, sqrt(2). The scores become approximately [0.7071, 0]. Softmax turns them into weights approximately [0.6698, 0.3302]. With values v1 = [2, 0] and v2 = [0, 4], the weighted sum is [1.3396, 1.3208]. This is how a position receives a learned mixture of information.

Softmax is a transformation of scores into positive numbers summing to one: exp(score_i) divided by the sum of all exp(scores). These attention weights are internal mixing weights. They are not the final probability that a decision is correct. [J08](#source-j08)

Multiple attention heads make several such mixtures. In grouped-query attention, several query heads share key/value heads, reducing stored keys and values. [J09](#source-j09)

For Qwen3-0.6B, the actual shapes are worth checking carefully. The configuration uses 16 query heads, 8 key/value heads, and head dimension 128. The query projection expands a width-1024 vector to 16 × 128 = 2048 values. The key and value projections each produce 8 × 128 = 1024 values. Do not assume that hidden_size divided by num_attention_heads must equal head_dim: this model explicitly specifies a different head dimension. The output projection returns the attention result to width 1024. Qwen3 also normalizes queries and keys before applying rotary positions. [J10](#source-j10)

<a id="5-masks-who-is-allowed-to-read-whom"></a>
### 5 Masks who is allowed to read whom

In causal attention, position t may read positions up to and including t, but not later positions. With four tokens, allowed connections look like this; rows are readers, columns are sources:

```
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

An additive mask implements this by adding zero to an allowed score and a very negative value to a blocked score before softmax. A blocked score then receives effectively zero probability. Some APIs instead accept Boolean masks, and APIs differ in whether True means allowed or blocked. Check the specific API rather than transferring a mask blindly.

Bidirectional attention permits positions to read both earlier and later input positions. This is useful for some encoders, but it is not required for a decision model. A final decision position in a causal model can already read the whole preceding state and option list.

Removing a pretrained model's causal mask changes the function it learned. It is an architecture experiment requiring suitable adaptation and evaluation, not a free quality improvement. It can also break the exact prefix-caching assumptions developed below.

<a id="6-mlp-transform-features-at-each-position"></a>
### 6 MLP transform features at each position

The feed-forward network, often called an MLP, does not directly mix token positions. It transforms each token's vector separately, using the same weights at every position. Attention has brought contextual information into the vector; the MLP can now transform combinations of those features.

A SwiGLU-style block calculates two expanded vectors, applies the SiLU nonlinearity to one, multiplies them coordinate by coordinate, and projects back to the original width. SiLU(x) = x / (1 + exp(-x)). The multiplication acts like a learned gate. Qwen3-0.6B uses an intermediate width of 3072, so both expanded vectors have 3072 coordinates before returning to 1024. [J11](#source-j11)

<a id="7-normalization-and-residual-connections"></a>
### 7 Normalization and residual connections

RMSNorm rescales a token's vector using its root-mean-square magnitude, then applies learned coordinate scales. Ignoring the small numerical-stability epsilon, [3, 4] has RMS sqrt((9 + 16)/2) = 3.5355. Dividing by that RMS gives approximately [0.8485, 1.1314]. Normalization helps control magnitudes while training. [J12](#source-j12)

A residual connection adds a block's output back to its input. In a simplified pre-normalized decoder layer:

```
u = h + Attention(RMSNorm(h))
next_h = u + MLP(RMSNorm(u))
```

This preserves a path along which information and gradients can travel. A transformer stacks many such blocks. Tokens can be processed together within an attention layer when all input tokens are known, but layer 2 still depends on layer 1. Parallel input processing does not mean that all model computation happens at once.

<a id="8-the-output-head-decide-what-the-vector-means"></a>
### 8 The output head decide what the vector means

After the final decoder layer and normalization, a language-model head maps each chosen hidden vector to V vocabulary scores, or logits. A logit is an unrestricted number, not yet a probability. Softmax over the vocabulary gives a next-token distribution.

For training on text, the target at position t is usually token t+1. With tokens [A, B, C, D], the model's predictions after [A, B, C] are compared with [B, C, D]. Causal masking prevents the prediction at A from reading B while training.

During generation, the program selects one token, appends it, calls the model again, selects the next, and repeats. That feedback loop is autoregressive decoding. A causal backbone used once to compute a decision distribution has causal information flow without an autoregressive output-generation loop.

This distinction is the key to the rest of the chapter: the backbone and the output behavior are separate design choices.

<a id="the-first-conversion-replace-spelling-with-scoring"></a>
## The first conversion replace spelling with scoring

There are three useful levels of conversion. Start with the simplest and measure before adding complexity.

<a id="level-a-restricted-next-token-baseline"></a>
### Level A restricted next token baseline

Keep the ordinary LM head. Put the options in the input and ask for one of several verified single-token labels, such as A, B, and C. Read the logits for those exact token IDs, normalize within that permitted set, and return the result from ordinary code.

This can be a cheap baseline. It does not reproduce the training of a purpose-built decision model. Tokenization matters: an apparently single character can have different token IDs with leading whitespace or in different contexts. Verbalizers can carry prior biases. Renormalizing a tiny subset can produce a confident choice even when the model assigns almost no total vocabulary mass to those labels. Measure that behavior before using the result as uncertainty.

A second baseline scores the complete token sequence of each candidate. That uses conditional token log probabilities, requiring a documented aggregation rule and care with answer-length bias. It is not equivalent to comparing one-token labels or to training a new pointer head.

<a id="level-b-fixed-label-classifier"></a>
### Level B fixed label classifier

Remove the vocabulary readout and attach a learned matrix W of shape [D, K], plus an optional bias of shape [K]. If h is the last real input token's vector, compute z = hW + b. For D = 1024 and K = 3, this requires 3,075 head parameters including the bias.

This is appropriate when the labels always mean billing, delivery, and account access. The same output column must keep the same meaning throughout training and inference. Adding a fourth category changes the head and requires further training. A fixed-label classifier does not automatically become a general question-answering model just because its backbone was a language model.

<a id="level-c-a-pointer-over-options-supplied-in-the-input"></a>
### Level C a pointer over options supplied in the input

Instead of giving output column 0 a permanent category, let every request supply its own options. Build one causal sequence containing the state, the question, every option, and a final readout position. Record an index at the end of each option and another at the final readout position.

For teaching, imagine token positions arranged as follows. The text spans are schematic; real token boundaries come from the tokenizer:

```
state ...
question ...
option 0: billing ... [option-end]
option 1: delivery ... [option-end]
option 2: account ... [option-end]
[readout]
```

The model supplies one hidden vector at every position. Gather the three option-end vectors into H_options, shape [3, D], and the final vector into h_readout, shape [D]. Two small learned projections put them in a common width P:

```
q = decision_projection(h_readout)       # [P]
keys = option_projection(H_options)     # [K, P]
logits = keys @ q / sqrt(P)             # [K]
probabilities = softmax(logits)          # [K]
```

This is a dynamic choice head. K may change between examples. The output indexes the supplied options, so application code maps index 1 back to the string delivery. There is no need for the network to spell delivery or construct JSON.

For D = 1024 and P = 256, two affine projections contain 2 × (1024 × 256 + 256) = 524,800 trainable values. That is less than one million new parameters, although training the backbone can still require gradients for hundreds of millions of values.

The end of an option comes after its text, so a causal representation can include that option. The final readout comes after every option, so it can consider the whole list. Earlier options do not see later ones directly; later options may see earlier options. Consequently, question isolation does not imply option-order invariance. Shuffle options during training and measure sensitivity to order at evaluation.

This pointer formulation is a concrete open architecture, not a claim about undisclosed Jev weights. Kev implements such a readout, jointly training a head and, for its small released models, LoRA adapters. Its code also supports a distinct full-weight path. [J13](#source-j13)

<a id="a-decision-and-a-learning-update-with-numbers"></a>
## A decision and a learning update with numbers

Use pointer width P = 2 so we can calculate by hand. Suppose the projected readout is [1, 0] and the option keys are [1, 0], [0, 1], and [-1, 0]. The dot products are [1, 0, -1]. Dividing by sqrt(2) gives [0.7071, 0, -0.7071]. Softmax gives approximately [0.5760, 0.2840, 0.1400].

If option 1 is the correct answer, the cross-entropy loss is -log(0.2840), approximately 1.2588. If option 0 is correct, the same prediction has loss approximately 0.5514. The loss penalizes assigning little probability to the known answer.

For a one-hot target, the derivative of cross-entropy with respect to each logit is predicted_probability minus target_probability. With option 1 correct, the derivatives are approximately [0.5760, -0.7160, 0.1400]. Gradient descent moves against these derivatives: it tends to lower the wrong options' scores and raise the correct option's score. Backpropagation carries that signal through the two projections and, if enabled, the backbone.

A single example does not define a useful model. The numerical exercise only shows the mechanism. Your dataset must teach the intended relation between states, questions, options, and labels over many representative cases.

<a id="what-changes-in-the-program"></a>
## What changes in the program

<a id="input-and-labels"></a>
### Input and labels

Store each decision as a record with state, question, ordered options, correct option index, and a stable example or group ID. The index refers to the order in that particular record. When you shuffle options, update the label index too. Keep the answer out of the text fed to the model.

For multiple questions about one state, keep them in the same split. If a single customer's conversation produces ten decisions, splitting those decisions randomly can leak almost identical evidence from training into testing. Split by conversation, source document, event, or other appropriate independent unit.

Include near misses, missing facts, irrelevant content, negation, numeric boundaries, and questions whose answer changes when one fact changes. If all correct options are longer, appear first, or contain a recurring cue, the model may learn the shortcut.

If none of the supplied actions is valid, the model still has to distribute probability somewhere. Include an explicit abstain or insufficient-information option when the task permits it. A distribution over a closed set does not prove the closed set is complete.

<a id="forward-pass"></a>
### Forward pass

Use the decoder's hidden states, not the vocabulary logits. Gather exactly the intended positions. With padding, the final array position may be padding rather than the readout token; explicit indexes avoid this common bug. Assert that each option index precedes the readout and points to real input.

Start with one question per row. This requires only ordinary causal attention and avoids custom-mask compatibility issues. The cost is repeated state processing when many questions share a state. Optimize that after the one-row reference implementation is correct.

Reject an overlength record with a clear error. Blind truncation can remove an option marker, the readout token, or the evidence required for the label. If you design a truncation policy, record it and evaluate it as part of the model.

<a id="loss"></a>
### Loss

Use cross-entropy over the K option logits for single-answer questions. Do not compute next-token loss over every input token and assume you have trained a decision head. These are different tasks.

For genuinely soft labels, use a cross-entropy or KL-divergence objective appropriate to a target distribution. For independent yes/no labels that may all be true, independent binary heads or separate two-option questions are suitable; a single softmax across all labels incorrectly forces them to compete. Ordered ratings can use a categorical distribution and expected index, but the numeric spacing of levels is an assumption. Other ordinal losses are possible and should be compared explicitly.

<a id="what-gets-updated"></a>
### What gets updated

- Head-only training freezes the entire backbone and updates the new head
- Adapter training freezes the original backbone weights but trains inserted adapter weights and the head
- Full fine-tuning updates the backbone and head together

Head-only training is inexpensive, but a pooled representation might not expose the distinction your task needs. Full fine-tuning has more freedom and greater memory cost; it can also overfit or damage previously useful representations. It does not promise a better result on a small dataset. Compare interventions with the same honest evaluation split.

<a id="inference"></a>
### Inference

Run the backbone once, score the options, apply any fitted calibration, and return typed values using normal application code. Do not call generate(). Disable dropout with eval mode and disable gradient recording for inference. Measure preprocessing, GPU work, transfer, and serialization separately when profiling.

<a id="saving-the-model"></a>
### Saving the model

The artifact must contain more than a file named head.pt. Save or identify the exact backbone revision, tokenizer files and revision, new head weights, head dimensions, formatting rules, marker IDs if any, label convention, maximum input length, normalization or pooling rule, calibration value, and library versions. Save training metadata and evaluation results separately from inference weights.

For full fine-tuning, save the changed backbone. For LoRA, save the adapter and the exact base identity it modifies. A custom decision head is not automatically served by a generic text-generation server or GGUF exporter. Your inference program must know how to reconstruct the readout and formatting.

<a id="many-questions-without-questions-contaminating-each-other"></a>
## Many questions without questions contaminating each other

Suppose state tokens occupy positions 0, 1, and 2. Question A occupies positions 3 and 4; question B occupies positions 5 and 6. The branch mask should permit each branch to read the state and its own earlier tokens, but not the other branch:

```
reader/source: S0 S1 S2 A0 A1 B0 B1
S0             1  0  0  0  0  0  0
S1             1  1  0  0  0  0  0
S2             1  1  1  0  0  0  0
A0             1  1  1  1  0  0  0
A1             1  1  1  1  1  0  0
B0             1  1  1  0  0  1  0
B1             1  1  1  0  0  1  1
```

Position IDs are [0, 1, 2, 3, 4, 3, 4]. B restarts immediately after the shared state, matching how it would be positioned if asked alone. Merely concatenating all questions with a normal causal mask fails: B can then read A. Merely resetting position IDs also fails: positions do not block attention.

Before trusting a packed implementation, compare its logits against the simple reference that runs [state + A] and [state + B] separately. In evaluation mode, they should agree within a documented numerical tolerance on an architecture where the mask fully controls cross-token mixing. Test changing and reordering unrelated questions. Test varying padding. Test a batch of different lengths.

An ordinary attention implementation may materialize an L × L mask. This can become expensive even when many entries are blocked. A theoretical reduction in allowed connections does not prove the chosen kernel avoids work on blocked connections.

<a id="the-hybrid-model-trap"></a>
### The hybrid model trap

Not every decoder mixes tokens only through standard attention. Qwen3.5-0.8B's official text configuration alternates three linear-attention layers with a full-attention layer, repeated across 24 layers. Its recurrent mixing needs additional care. [J14](#source-j14)

A block attention mask does not by itself reset recurrent or convolution state between branches. If such state carries information from A into B, your supposedly isolated questions are not isolated. For an initial portable implementation, independent rows are the safe reference. Serving can branch a properly copied prefix state if the model's cache implementation supports it.

This is why a technique that works on Qwen3 cannot be ported to Qwen3.5 by changing only the repository name. Inspect model_type, layer_types, cache classes, tensor widths, supported masks, and exact library version. Prove parity before claiming shared-prefix support. Kev's tests are a useful real example of the necessary comparisons. [J15](#source-j15)

<a id="kv-caching-reuse-computation-without-changing-the-answer"></a>
## KV caching reuse computation without changing the answer

For ordinary causal attention, each layer produces keys and values for every processed position. Saving them is a KV cache. New tokens can read the cached keys and values instead of recalculating the prefix's layer activations.

If the state does not read future question text, its cached representations are the same no matter which question follows. Run the state once, retain its cache, and give each question its own continuation from that cache. Do not let one branch mutate the shared cache seen by another. With hybrid models, the cache may also contain recurrent and convolution states that need correct copying and resetting.

The question still reads the state, so some work scales with state length for every question. Caching avoids rebuilding the state; it does not make the state free. Cache lookup and memory traffic also have costs.

For a standard attention cache, a useful estimate in bytes is:

```
2 × layers × batch × cached_tokens × KV_heads × head_dimension × bytes_per_value
```

The leading 2 counts keys and values. With Qwen3-0.6B's 28 layers, 8 KV heads, head dimension 128, one row, 2048 tokens, and two bytes per value, this is 234,881,024 bytes, or 224 MiB. This is an arithmetic cache estimate, not a measured total GPU allocation. It excludes parameters, workspace, other buffers, and any replicated branches. A hybrid cache has different terms. [J16](#source-j16)

Training generally disables an inference KV cache. Backpropagation needs the right computation graph, and a persistent detached cache can silently stop gradients through the prefix. A differentiable shared-prefix training implementation is a separate optimization that must be checked against the unoptimized gradient results.

<a id="calibration-probabilities-need-testing"></a>
## Calibration probabilities need testing

The probabilities [0.9, 0.05, 0.05] are a prediction. They are not proof that the first option is correct 90% of the time. Calibration asks whether predicted probabilities match observed frequencies on relevant data. If 100 comparable decisions are assigned about 0.9 probability and only 65 are right, the model is overconfident there.

A simple calibration method fits one positive temperature T on a held-out calibration set and uses softmax(logits / T). T greater than 1 softens a distribution; T below 1 sharpens it. Positive temperature leaves the highest-scoring option unchanged. It can improve probability quality without improving top-1 accuracy. Fit it after model selection, without using the final test set. [J17](#source-j17)

For a dataset with many related records, dedicate independent groups to training, model selection, calibration, and final test where data permits. If data is small, cross-validation can help, but document every use of every example. Never repeatedly adjust thresholds after observing final-test failures and continue calling that set untouched.

Measure at least:

- Accuracy: how often the highest-probability option is right
- Negative log likelihood: how much probability the model gives the actual answer
- Brier score: squared error between the whole probability vector and the target vector; document whether you sum or average across classes
- Reliability by probability range, with counts so tiny bins do not look authoritative
- Selective accuracy or risk-coverage: quality on the fraction of decisions retained above a threshold
- Errors by task, input length, source, and important edge-case group
- Sensitivity to equivalent option reordering and unrelated questions
- Latency and peak memory with cold and warm caches reported separately

A low average calibration error can hide severe failure on a rare class or shifted data. A confidence transformation supplied by an API is not automatically an empirical accuracy estimate. Keep uncertainty reporting separate from the application policy that decides whether to act, abstain, or ask a person.

<a id="the-clm-route-encode-the-sides-separately"></a>
## The CLM route encode the sides separately

A jointly contextualized option scorer lets the option vectors depend on the state and usually on part of the option list. This can express detailed interactions, but changing the state requires recomputing those contextual option representations.

A dual-encoder design computes a state representation and a candidate representation separately. Denote a frozen backbone encoder by f, a learned state projection by g_s, and a learned action projection by g_a:

```
u = normalize(g_s(f(state_and_question)))
v_i = normalize(g_a(f(candidate_i)))
score_i = scale × dot(u, v_i)
```

Normalization divides a vector by its length so dot products become cosine similarities. The two sides can share backbone weights while using different projection heads. The backbone need not be loaded twice merely because there are two logical encoder roles.

The inspected CLM reference uses Qwen3-8B last-token representations, separately learned projections, normalized projected vectors, and a learned score scale. The head checkpoint is tied to that encoder and pooling rule. It is not a generic attachment for arbitrary language models. [J18](#source-j18)

A candidate vector can be cached until its text or model identity changes. If a system chooses among the same 100 actions repeatedly, this can save considerable work. But if candidate text embeds state-specific details, or you change the encoder, head, formatting, or normalization, the relevant cache entries must be regenerated. [J19](#source-j19)

The representational trade-off is real. Compressing a long state and a long candidate into two fixed vectors can lose detailed token-to-token relationships. Joint scoring is often more expensive but can inspect those interactions. Neither architecture wins every workload. Compare them on the actual candidate count, candidate reuse, context length, and required discrimination.

<a id="contrastive-learning-in-one-small-batch"></a>
### Contrastive learning in one small batch

Take B = 3 matched state-action pairs. Encode states as three rows and actions as three rows. Multiply their projected vectors to produce a [3, 3] score matrix. Entry [i, j] says how compatible state i is with action j. The diagonal contains the matched pairs.

For each row, cross-entropy teaches the model to prefer its diagonal action over the other batch actions. A symmetric objective also applies cross-entropy to the transposed matrix, matching actions back to states. This is bidirectional matching loss. It does not mean the backbone uses bidirectional token attention.

Other batch answers are not always genuine negatives. If two states have the same valid action, blindly treating one copy as wrong creates a false-negative training signal. Use group-aware batching, multiple positives, or an appropriate loss mask. Hard negatives should be plausible but demonstrably incorrect, not merely different wording of a valid answer. [J20](#source-j20), [J21](#source-j21)

Does CLM autoregress? The inspected serving path obtains representations and scores candidates without generating a token sequence. Its backbone originates as a causal language model. Those two facts are compatible. A causal encoder can be evaluated on a known text in a forward pass, even though that same backbone could also support an autoregressive text-generation loop in a different program.

Calling negative scores energies is a possible mathematical notation, but it does not establish a separate energy-based training recipe or explain Jev's undisclosed internals. Specify the actual score function, normalization, loss, and serving loop instead of relying on a label.

<a id="would-granite-work-as-the-evaluator"></a>
## Would Granite work as the evaluator

In principle, a compatible decoder can supply hidden representations to a newly trained decision head. IBM's current Granite 4.2-3B card identifies a dense decoder-only transformer. That makes the broad conversion plausible. It does not establish that Granite is better than Qwen for your decisions, that no training is necessary, or that an existing Qwen-trained head will transfer. [J22](#source-j22)

Inspect the exact checkpoint. Architecture families change: some releases are hybrid, some are dense attention-only, and their widths, norms, scaling conventions, and cache structures differ. A file may load because its tensor sizes happen to match while remaining semantically incompatible with the new backbone. Even equal-width representations can use different coordinate systems.

For a strict parameter ceiling, count the actual parameters. A rounded model name is not a precise budget: the Granite card says 3B while the Hub's displayed parameter category rounds differently. Keep this as a broader architecture comparison rather than a core full-fine-tuning exercise under the book's one-billion-parameter practical limit.

The transferable skill is the conversion procedure: inspect the representation boundary, choose a readout, train the correct objective, preserve the input contract, and evaluate against a baseline.

<a id="a-one-24-gb-gpu-plan"></a>
## A one 24 GB GPU plan

Begin the full-weight experiment with an attention-only model below one billion parameters, such as Qwen3-0.6B, a single question per row, short inputs, and a very small batch. The exact memory depends on implementation. A useful conservative starting calculation for fp32 parameters, fp32 gradients, and two fp32 Adam moment buffers is 16 bytes per trainable parameter. At roughly 0.6 billion parameters that is about 9.6 GB before activations and temporary buffers. At 3 billion it is about 48 GB before those additional costs. These are decimal-byte arithmetic estimates, not measurements.

Autocast can run many operations in bf16 while keeping optimizer-owned parameters in fp32. Do not add a separate fp32 master copy to a budget that already counts fp32 parameters. Other mixed-precision implementations may really have a separate master copy; inspect yours. Gradient checkpointing trades extra forward computation for fewer saved activations. Gradient accumulation emulates a larger effective batch across several small microbatches but does not shorten an individual sequence.

A practical initial experiment is sequence length 256, microbatch 1, gradient accumulation 8, gradient checkpointing on, and no inference cache during training. These are deliberately conservative proposed settings, not a measured fit guarantee. Test one forward/backward/update cycle, then measure allocated and reserved peak memory before scaling.

The removed vocabulary readout can avoid large vocabulary-logit activations. For B = 1, T = 128, and V = 151936, a full [B, T, V] bf16 tensor alone is about 38.9 MB. But optimized generative inference may already compute only the last-position logits. Do not claim the full-sequence saving applies to every baseline.

Kev-0.8B offers a real released small decision checkpoint, but its reported training recipe uses adapters. Its card is useful for understanding how data, replay, calibration, and evaluation are documented; it is not proof of the speed or memory of your own full-weight run. [J23](#source-j23)

A finished experiment should answer: did the trained decision model improve the task; are its probabilities usable; is its peak memory below the measured limit; does it beat a simpler baseline on quality or latency; and can a fresh process reload it and reproduce the result? Fitting into VRAM is only one of these questions.

<a id="exercises-with-checks"></a>
## Exercises with checks

1. A fixed classifier has D = 512 and K = 7. How many weights and biases does its affine head need? Answer: 512 × 7 + 7 = 3,591.
2. Can the final readout token in a causal model read every preceding option? Answer: yes, assuming the mask permits them and the options fit in the context.
3. Does resetting position IDs isolate two concatenated questions? Answer: no. You must control all cross-branch information paths.
4. A distribution is [0.1, 0.2, 0.7], with true answer index 0. What is cross-entropy? Answer: -ln(0.1), about 2.3026.
5. Does temperature scaling change which option wins? Answer: a finite positive scalar temperature preserves the ordering of logits.
6. Can you reuse a 4096-input CLM head on a 1024-width decoder? Answer: not directly. The dimensions differ; even matching dimensions would not establish representation compatibility.
7. You changed one unrelated question and another answer changed substantially. What should you inspect? Answer: masks, recurrent-state leakage, position IDs, dropout, batching, formatting, cache mutation, and numerical precision, before attributing the change to intelligence.
8. Does a three-option model remain safe when all three options are wrong? Answer: no. The application needs an appropriate abstention mechanism and testing for incomplete candidate sets.

<a id="verification-status-for-this-chapter"></a>
## Verification status for this chapter

Repository code, model cards, configurations, and original papers were inspected on 2 October 2026. Numerical examples and branch-mask arithmetic can be checked without a GPU. The book's local environment did not have PyTorch or Transformers installed for this chapter's preparation; no GPU training, speed, memory-fit, or task-accuracy measurement is claimed. Pin source revisions and record your actual package versions when you run the companion experiments.

<a id="study-a-small-typed-decision-service"></a>
## Study a small typed decision service

<a id="what-this-category-does-2"></a>
## What this category does

A decision model answers a bounded question about supplied evidence. Its output is a label, a yes/no probability, a distribution over candidate actions, or a rating on a defined scale. It can route a ticket, shortlist a relevant file, flag a message for review, or choose which existing tool should handle a request. It does not have to generate prose to do those jobs.

The useful unit of application design is: evidence, question, allowed answers, estimated probabilities, and an explicit policy. The neural model estimates a judgment. Ordinary code validates the input, applies thresholds, checks permissions, and performs any authorized action. Returning a valid label solves a formatting problem; it does not prove that the judgment is true.

Start with a harmless project: suggest a support queue for fictional tickets. Do not start by giving a newly trained model authority to delete files, approve transfers, or make consequential decisions about people. Keep the first result as a recommendation shown beside the original ticket.

This chapter is an inference and architecture study of the published Laya interface, not a reproduced Laya training project. The following chapter supplies the complete local training, calibration, evaluation, and CPU/GPU inference workflow using an original Qwen-derived decision head. Treat the Laya snippet as a source-reviewed study example until its official environment and model download pass your local checks.

<a id="why-laya-is-a-useful-first-study-model"></a>
## Why Laya is a useful first study model

The exact model here is convaiinnovations/laya. The root English checkpoint is approximately 421M parameters, using a fully fine-tuned ModernBERT-large backbone and an additional decision head. It fits comfortably below the book's one-billion-parameter example ceiling, although memory and runtime must still be measured for the chosen training settings. The multilingual and typed-decisions variants are distinct checkpoints with different intended uses and limits. [J24](#source-j24)

This gives a useful progression: first observe a trained classifier; then inspect its input and output shapes; then adapt it on a focused dataset; finally construct a similar interface using a causal language-model backbone. Small does not mean trivial: the data recipe, readout, calibration, and evaluation remain central.

<a id="run-the-idea-before-studying-all-the-internals"></a>
## Run the idea before studying all the internals

After using the project's official installation instructions in an isolated environment, a source-reviewed inference example is:

```python
from laya import Router

router = Router(device="cpu")
result = router.predict(
    "The courier delivered my parcel to the wrong building.",
    {
        "queue": {
            "type": "choice",
            "instructions": "Which team should investigate this request?",
            "criteria": {
                "billing": "Payments, receipts, invoices, unexpected charges",
                "delivery": "Couriers, tracking, late or missing parcels",
                "access": "Passwords, sign-in, locked accounts",
                "review": "Insufficient information or a different problem",
            },
        }
    },
    model="english",
)
print(result["answers"]["queue"])
```

Record the installed Laya, Transformers, PyTorch, and tokenizer versions and pin the model revision in the supported loader configuration. The first call can download weights. This example has not been executed in the book's preparation environment. The repository's API and dependencies are moving, so inspect the pinned release's constructor and loader signature before execution. The inspected repository describes Python 3.10+ and separate CPU/GPU setup paths. [J25](#source-j25)

Now vary only one thing at a time: replace delivery evidence with a billing problem; remove the critical sentence; add irrelevant text; rename the option IDs while keeping descriptions; change the order of options. Record which changes should and should not change the answer. These probes tell you which architecture and training questions are worth studying.

<a id="what-laya-reads-and-what-the-head-computes"></a>
## What Laya reads and what the head computes

The shipped model code builds a sequence containing question type and instructions, an option marker before each option, and the state. Its encoder is bidirectional, so a marker before an option can receive information from later option text and later state text. After the encoder, a learned question-type vector is added, additional transformer layers refine the sequence, and a scorer maps each gathered option-marker vector to one logit. A separate head produces act/escalate logits. [J26](#source-j26)

For one illustrative batch with B = 2 questions, padded length T = 128, and D = 1024, the encoder emits [2, 128, 1024]. If each question has K = 3 options, gathering their marker positions produces [2, 3, 1024]. The option scorer maps that to [2, 3]. Softmax is applied independently across each row's three candidates. Padded candidate positions must receive no probability. The width-1024 value is grounded in ModernBERT-large's configuration; 128 and 3 are our teaching choices. [J32](#source-j32)

A key contrast with the later Qwen project is marker placement. In a causal decoder, a marker placed before the option cannot read the option's later text. We will instead read an option-end position and a final decision position. Copying the Laya layout into an unchanged causal decoder would remove information from the readout.

ModernBERT mixes local and global bidirectional attention. A small diagram that permits every token to read every other token is an intuition, not a complete implementation diagram of every ModernBERT layer. Read the backbone paper after the first inference probes make the role of attention concrete. [J31](#source-j31)

<a id="training-data-is-part-of-the-architecture"></a>
## Training data is part of the architecture

Every training question needs a state, instructions, option text, and a target aligned with those options. Labels can be a single correct choice or an explicitly sourced target distribution. If a teacher model supplies probabilities, these are teacher beliefs, not automatically ground truth. A model can learn the teacher's blind spots.

For yes/no, keep a stable convention for which index means false and which means true. For ordered ratings, order is meaningful: shuffling levels without preserving their semantics invalidates an ordinal target. For ordinary categories, randomizing option order can discourage position shortcuts, but the target must be permuted with the options.

The shipped English configuration gives a maximum length of 512 and an option/question budget of 192. Those are distinct from the backbone's architectural maximum. Giving many lengthy labels the same finite option budget can truncate away the words that distinguish them. Inspect what the tokenizer actually keeps. [J27](#source-j27)

Treat changes to prompts, label descriptions, ordering, truncation, or tokenizer as changes to the input contract. Re-evaluate them as carefully as a changed weight file. A better input representation may improve quality more than increasing model size.

<a id="what-the-public-training-example-really-optimizes"></a>
## What the public training example really optimizes

The inspected single-process training script perturbs logits, scores the resulting probability distributions, forms a relative-reward policy-gradient term, and combines it with supervised cross-entropy. It updates encoder and head parameter groups at different learning rates and supports activation checkpointing. It also reserves a subset of encoded items for calibration. This is more precise than saying only that it uses RL. The script is written for MPS/CPU; do not paste its device command unchanged into an NVIDIA training guide. [J28](#source-j28)

A strictly proper scoring rule rewards reporting the true distribution at its ideal population optimum. That mathematical property is not a guarantee that a finite neural network, trained on limited or biased data, will be calibrated on a new domain. Clipping, finite optimization, sampling, and distribution shift also require empirical checks. Start a training comparison with cross-entropy, then add the more complex objective only if it helps a held-out metric.

The upstream Kaggle notebook is a useful public training walkthrough. The repository specifically warns about its calibration samples coming from training items. The separate current MPS script does reserve items, but questions from the same source can still leak across item-level splits. Split whole source records before expanding their questions. Keep model-selection, calibration, and final-test roles distinct. [J29](#source-j29) [J25](#source-j25)

<a id="read-the-limitations-as-carefully-as-the-headline"></a>
## Read the limitations as carefully as the headline

The Laya card reports substantial zero-shot weakness on its typed-decisions test, gains from task-specific fine-tuning, overconfidence, label sensitivity, and an act_probability output with poor decision value. These findings make it a good study of why empirical validation matters. They do not justify treating every probability field as calibrated correctness. Its published comparisons with Jev also use third-party Jev results rather than a same-run controlled comparison. [J24](#source-j24)

For this project, ignore the act/escalate output until it passes a separate held-out evaluation. Fit any probability temperature on calibration data, choose the abstention policy on appropriate held-out data, and test both risk and coverage. Never promote a threshold such as 0.9 from a tutorial into a universal safety rule.

<a id="cpu-and-gpu-are-two-deployments-of-the-learned-function"></a>
## CPU and GPU are two deployments of the learned function

Inference does not need gradients, optimizer moments, or training activations. This makes deployment much lighter than full training. A 421M-parameter model has a raw fp32 weight-size estimate of roughly 1.68 GB, or roughly 0.84 GB at two bytes per parameter, before runtime buffers and duplicate copies. Those are arithmetic estimates. An actual loader can temporarily hold more memory.

CPU inference is useful for low-volume testing and small deployments, but throughput depends on CPU vector instructions, memory bandwidth, threading, and implementation. A GPU usually becomes more attractive for larger batches and repeated calls. Tiny batches can be dominated by transfers and launch overhead. Do not compare a warm GPU batch with a cold CPU model load.

For the book's custom Qwen pointer program, use CPU fp32 as the conservative portability path and CUDA bf16 autocast only when supported. For Laya and Kev, follow the pinned runtime's dtype/device support rather than assuming the custom program's choices are universal. An exported quantized model must preserve the custom head and formatting and pass probability-parity tests. Refit or verify calibration after a representation-changing export.

<a id="useful-application-patterns"></a>
## Useful application patterns

The user-provided Ten Levels of Jev repository is an application lab, not a training recipe or proof of Jev's internal architecture. Its original progression includes bounded classification, multi-question scoring, routing, confidence gates, file selection, and integration into a coding agent. It uses live hosted services and an explicit offline mock. The associated video is a useful walkthrough of that codebase. [J33](#source-j33) [J37](#source-j37)

Here is a small, safe progression for your own trained model:

1. Queue suggestion: evidence is one ticket; candidates are named queues plus review; output is a suggestion beside the evidence
2. Multi-question triage: separately estimate queue, urgency, and whether required information is missing; deterministic code combines those answers into a worklist
3. Selective automation: on a held-out set, choose a threshold that meets a stated error budget; send remaining items for review and measure the retained fraction
4. Model routing: choose between a deterministic handler, a small text model, a larger reasoning model, and a person; evaluate final task success and total cost, including routing mistakes
5. Retrieve, then judge: use an embedding model to shortlist documents, then a decision scorer to assess relevance; measure retrieval misses separately from judging mistakes
6. Candidate verification: generate a small set of possible solutions, then rank them against the original requirements; compare chosen-solution success with random selection and the generator's first answer
7. Agent observation: inspect tool results or change summaries and flag suspicious cases; preserve sandbox restrictions and independent authorization controls regardless of the model's confidence

These are application designs, not automatic evidence that any checkpoint is good at them. Build labels matching the intended decision, including failure cases. A candidate verifier cannot recover a correct candidate that the generator never supplied. A router can save model calls while lowering overall task accuracy if it sends hard examples to the wrong handler.

<a id="keep-the-service-boundary-honest"></a>
### Keep the service boundary honest

The inspected Ten Levels client separates an explicit mock provider from live providers, validates requests, imposes a total timeout, limits retries, and records provider/model metadata. It distinguishes reported, estimated, and unknown cost. Those are practical integration ideas worth retaining when replacing hosted Jev with a local model. Passing mock tests validates application behavior, not model accuracy. [J34](#source-j34)

Its published confidence-gating example contains hardcoded thresholds, including one that permits destructive actions above a confidence bar. Treat that as a demonstration of branching logic, not a security design to copy. Model confidence must never replace permissions, least-privilege execution, deterministic path boundaries, confirmations required by the application, or human review for high-impact actions. [J35](#source-j35)

An API-compatible server is not a checkpoint-compatible model. Similar JSON fields across Laya, Kev, and CLM can carry differently defined confidence values, preprocessing, context limits, and performance. Build contract tests and a shared labeled evaluation before substituting one backend. Pin model IDs instead of moving latest aliases when results must be reproducible. [J36](#source-j36)

<a id="reading-and-watching-order"></a>
### Reading and watching order

First run the harmless ticket exercise. Then watch the Ten Levels video with the repo open, inspecting how model outputs enter ordinary control flow. Next read Laya's implementation and the ModernBERT paper to explain the input and gathered-marker tensors. Finally study the Qwen pointer capstone and compare it to Kev. Karpathy's build-GPT video is a complementary code-first lesson on decoder construction; nanoGPT is useful historical source, but its README now marks it deprecated and points to nanochat. [J37](#source-j37) [J38](#source-j38) [J39](#source-j39)

The published Laya browser-agent adaptation is a later case study in how data and input formatting affect a working application. Its author-reported outcome is not our reproduction; use its data-generation and evaluation methodology as material to critique before attempting browser control. [J30](#source-j30)
