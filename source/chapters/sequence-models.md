<a id="how-a-language-model-becomes-a-prediction-machine"></a>
# How a sequence model becomes a prediction machine

Your earlier models took inputs of a fixed shape: four sensor readings, one image. Text has no fixed shape. The word that settles the meaning of a sentence may sit one place back or a hundred. If you give every position its own weights, "lamp" learned at position 3 is unknown at position 4.

You want a model that accepts a sequence of any length up to a limit, uses the same learned rules at every position, and still knows what came before what. This chapter builds one, part by part, with numbers small enough to check on paper. {{Ch:mini-language-model}} trains it.

> **Principle.** A sequence model repeats two moves. Each position gathers information from the positions it is allowed to see, then works on what it gathered. The same weights do this at every position.
>
> **Use it when** the meaning of one item depends on other items: words, notes, sensor readings over time. **It misleads when** the answer lies outside what a position can see. No amount of training reaches evidence that is not in the input.

A few letters save space from here on. **B** is the number of sequences in a batch, **T** the number of positions in each, **D** the **width** (how many numbers describe one position) and **V** the size of the vocabulary. The model's working state is an array of shape `[B, T, D]`. With B = 2, T = 128 and D = 1024 it holds 262,144 numbers. These temporary numbers are **activations**. The parameters are the learned ones.

<a id="from-text-to-token-identifiers"></a>
<a id="1-tokenization-text-becomes-integer-ids"></a>
## Text becomes integer IDs

A model calculates with numbers, so text is first cut into pieces and each piece is replaced by a whole number. The pieces are **tokens**, the numbers are **token IDs**, and the program that converts between them is the **tokenizer**. A token can be a word, part of a word, punctuation, some whitespace, a single byte, or a special marker. The full set of tokens is the **vocabulary**.

If `parcel` has ID 12 and `lost` has ID 19, a short sentence might become `[5, 12, 8, 19]`. The IDs are labels. Token 19 is not "more" than token 12.

Three consequences matter in practice:

- **Token count is not word count.** Code, rare names and many languages use more tokens per word. Count with the tokenizer you will train with.
- **The tokenizer is part of the model.** Swap it, and every ID points at the wrong meaning. Save it with the weights.
- **The vocabulary has a price**, which you will see in a moment.

The next project uses the simplest tokenizer there is: the bytes of the text, IDs 0 to 255. You can read its input by eye. The price is length. A tokenizer that knows common word pieces packs the same text into far fewer positions.

<a id="the-embedding-table-turns-ids-into-vectors"></a>
<a id="2-embeddings-an-integer-becomes-a-vector"></a>
## An embedding table turns IDs into vectors

An **embedding table** has one row per token and D columns, all of them parameters. Token 34 fetches row 34. The rows start random. Training moves them until they are useful to the calculations that follow.

Single columns rarely have a meaning you could name. What a token "means" is spread over the row, and over what the later layers do with it.

A vocabulary of 32,000 tokens at width 512 needs 16,384,000 parameters before the model has done any thinking. In a small model, the table can be most of the weights. Many models therefore use the same table twice, once to read IDs in and once to score IDs at the output. That is **weight tying**. Qwen3-0.6B does it: V = 151,936 and D = 1024 give one shared table of 155,582,464 values. [J06](#source-j06)

<a id="order-must-be-represented-somehow"></a>
<a id="3-positions-order-must-enter-the-computation"></a>
## Order has to be put in

"The dog chased the cat" and "the cat chased the dog" fetch the same rows. Something has to say which came first.

The simple way is a second learned table with one row per position, added to the token rows. The next project does this. It has a hard limit: a table with 128 rows has nothing to say about position 129.

Many current models use **rotary position embeddings** (RoPE) instead. They turn pairs of numbers inside the attention calculation by an angle that grows with the position. Turning `[1, 0]` by 0 leaves `[1, 0]`; turning it by a quarter circle gives `[0, 1]`. When two turned vectors are compared, the difference between their angles counts, so the comparison depends on how far apart the two positions are. [J07](#source-j07)

A learned table runs out of rows at its indexing limit. With some relative position schemes you can extend context at inference time. Test retrieval at increasing distances before relying on it. [U06](#source-u06)

<a id="attention-lets-a-position-combine-information"></a>
<a id="4-attention-a-token-reads-other-tokens"></a>
## Attention lets a position read other positions

Take the word "it" in a sentence about a parcel. To work on "it", the model needs something from "parcel". **Attention** is how it gets there. Every position produces three vectors, each by multiplying its state by a learned matrix:

- a **query**: what this position is looking for
- a **key**: what this position offers to others that are looking
- a **value**: what it hands over when it is chosen

Those descriptions are a way to think, and nobody programs them in. The matrices are ordinary parameters, and training decides what they look for.

One attention step has four parts. Compare the reader's query with every key, using a dot product. Divide by the square root of the key width. Turn the scores into weights that add up to 1, with softmax. Add up the values, each multiplied by its weight.

<a id="an-attention-step-by-hand"></a>
### One step by hand

Three positions, width 2. Suppose the matrices have produced these vectors:

| Position | Query | Key | Value |
|---|---|---|---|
| 1 | [1, 0] | [1, 0] | [2, 0] |
| 2 | [0, 1] | [0, 1] | [0, 4] |
| 3 | [1, 1] | [1, 1] | [6, 6] |

Calculate the new state of position 2. It may read positions 1 and 2, not 3; the next section says why.

| Step | Source 1 | Source 2 |
|---|---:|---:|
| Query · key | 0×1 + 1×0 = 0 | 0×0 + 1×1 = 1 |
| Divide by √2 | 0 | 0.7071 |
| exp(score) | 1 | 2.0281 |
| Divide by their sum, 3.0281 | 0.3302 | 0.6698 |

The output is 0.3302 × [2, 0] + 0.6698 × [0, 4] = **[0.6605, 2.6790]**. Position 2 kept two thirds of its own value and took one third from position 1.

Check it, and see the other two rows:

```bash
python examples/tiny-transformer/attention_by_hand.py
```

The script does the same steps in numpy, one line each, then compares the result with PyTorch's own attention function. The two agree to about 15 digits.

**Why divide by the square root?** A dot product adds D products, so its typical size grows with √D. The last line of the script shows it: for random vectors of width 256, the dot products spread by about 16, which is √256. Softmax of numbers that far apart gives nearly all the weight to one source and nearly no gradient to the rest. Dividing by √256 brings the spread back to about 1. The original Transformer paper gives the same reason. [F03](#source-f03)

**Attention weights are mixing weights.** They are not the probability that an answer is right, and they do not fully explain why the model said something.

<a id="many-heads"></a>
### Many heads

One set of weights can answer one kind of question. So a layer splits its width into several **heads**, each with its own queries, keys and values, runs them side by side, and joins the results through one more matrix. In the next project, width 128 is split into 4 heads of 32.

Some models give several query heads one shared set of keys and values, which saves memory when generating. [J09](#source-j09) Do not guess head sizes from the width. Qwen3-0.6B has width 1024 and 16 query heads, yet each head is 128 wide, not 64: the queries expand to 2,048 numbers. [J10](#source-j10)

Every position compares itself with every earlier one, so the number of scores grows with T². Good implementations avoid storing them all. They still have to compute them.

<a id="5-masks-who-is-allowed-to-read-whom"></a>
## The mask decides who may read whom

A language model is trained to predict the next token. If a position could look ahead, it would copy the answer. The **causal mask** forbids that: position t reads positions up to and including t.

![A grid of six readers by six sources. Each row may read the present position and those before it; every later cell is blocked.](assets/causal-mask.png)

With four positions, rows as readers and columns as sources:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

A blocked score is set to minus infinity before softmax, so its weight is exactly 0. Functions differ in what they expect from you. Some want numbers to add, some want True for "allowed", some True for "blocked". Read the documentation of the one you call. [F11](#source-f11)

A wrong mask rarely crashes. It gives you a beautiful training loss and a model that cannot write. {{Ch:sequence-training}} makes that mistake on purpose and measures it.

Not every sequence model needs a causal mask. If the whole input exists before the model starts, as when you label a finished recording, positions may read in both directions. If you take a pretrained causal model and remove its mask, you have changed the function it learned, so evaluate it and expect to need adaptation. LLM2Vec gives a worked example. [U07](#source-u07)

<a id="6-mlp-transform-features-at-each-position"></a>
<a id="7-normalization-and-residual-connections"></a>
<a id="a-block-gathers-then-works"></a>
## A block gathers, then works

Attention only mixes. The work on the mixture is done by a small network of the kind you met in {{ch:parameters-and-networks}}, usually called the **MLP** or feed-forward network. It widens each position's vector, applies a curve that is not a straight line, and narrows it again. It handles every position separately, with the same weights. Some models multiply two widened copies together so that one acts as a gate for the other. [J11](#source-j11)

Two supports make it possible to stack many blocks:

- **Normalization** rescales each position's vector so its size stays in a steady range. One kind, RMSNorm, divides by the root of the mean square: [3, 4] has √((9 + 16)/2) = 3.54, so it becomes [0.85, 1.13]. [J12](#source-j12)
- A **residual connection** adds a layer's output to its input. The layer learns a correction, and the original passes through untouched. Gradients get a short way back too.

A whole block is two lines:

```text
x = x + attention(normalize(x))
x = x + mlp(normalize(x))
```

A transformer is that block, repeated. The positions of one layer can be computed together. The layers have to wait for each other.

<a id="the-output-head-decides-what-is-predicted"></a>
<a id="8-the-output-head-decide-what-the-vector-means"></a>
<a id="revisit-the-backbone-before-changing-its-output"></a>
## The output head decides what is predicted

Everything so far, from IDs to the last block, is the **backbone**. It ends with one vector per position. The **head** gives those vectors a job.

For a language model, the head multiplies each vector by a D × V matrix and gets V scores, or **logits**: one for every token that could come next. Softmax makes them probabilities.

Another head makes another machine from the same backbone. One vector to three scores is a classifier. A few scores at every position is a tagger. {{Ch:decisions}} builds a head that chooses between options you list at run time. What the model reads and what it predicts are two separate choices.

<a id="next-token-prediction-creates-many-examples"></a>
## One sequence gives many examples

Where do the right answers come from? From the text itself, moved by one place. If the text is `[12, 34, 56, 78]`:

| Position | May read | Must predict |
|---|---|---|
| 1 | 12 | 34 |
| 2 | 12, 34 | 56 |
| 3 | 12, 34, 56 | 78 |

One pass gives three predictions and three losses, and nobody labeled anything. The causal mask is what makes this honest: position 1 is in the same calculation as the token it must predict, and cannot see it.

The loss at a position is the negative logarithm of the probability given to the right token, the same cross-entropy you used for classes. Its unit here is **nats** per token. A model that spreads its guess evenly over 256 bytes scores ln 256 = 5.55. A perfect one scores 0, and text that contains real surprises never lets it get there.

This objective rewards likely continuations. It does not reward truth, or doing what you ask. Whether the model does your job has to be measured separately, as the next chapter does.

<a id="training-and-generation-use-different-controls"></a>
## Generating is a loop

In training, all the right tokens are known, so all positions are predicted at once. In use, only the beginning exists. The program predicts one token, appends it, and runs the model again. That loop is **autoregressive generation**.

The loop has controls of its own. None of them changes a weight.

- **Greedy decoding** takes the top score every time.
- **Temperature** divides the logits before softmax. Below 1, the favorites gain. Above 1, the long shots do.
- **Top-k** and **top-p** throw away the unlikely tail before drawing: keep k tokens, or keep the fewest tokens whose probabilities add up to p.

A **KV cache** saves earlier keys and values so a causal generator can reuse them. Full-history storage grows with length. Sliding and chunked layers can stop adding entries at their limits. Estimate training memory separately. [U08](#source-u08)

<a id="base-models-and-instruction-models"></a>
## Base models and instruction models

A model trained only to continue text is a **base model**. Ask it a question, and it may answer with more questions, because that is how lists of questions go on. An **instruction model** has had further training on examples of requests and replies.

Instruction models expect a format: markers for who is speaking and where a turn ends. That format is part of the model, like the tokenizer. A home-made layout that looks clear to you may be noise to it. {{Ch:adapters}} shows how to use the official one.

<a id="a-useful-architecture-reading-checklist"></a>
## Read a model with this list

You can now read most of a model's configuration file. Look for the vocabulary size, the width, the number of blocks, the number and size of the heads, the kind of positions, the longest context it was trained for, and the head. For each, ask what would change if it doubled. {{Ch:reading-a-model}} does this with a real model, and {{ch:memory-and-compute}} turns the answers into bytes.

<a id="exercises-6"></a>
## Try it

1. In the worked example, change the query of position 3 to [0, 0]. Predict its attention weights and output before you edit `attention_by_hand.py` and run it. What does a query of zeros ask for?
2. A window holds the five tokens `the red lamp is on`, and the token after it is a full stop. Write down every prediction the model makes and what each may read. If position 2 could read position 3, what would happen to the loss, and what would happen when you generate?
3. Count the embedding parameters for 256 tokens at width 128, and for 50,000 tokens at the same width. Which model would you rather train on a hundred pages of text, and why?
4. You have hourly temperatures and want to predict the next hour. There is no vocabulary. What replaces the embedding table, the head and the loss? Which parts stay as they are? Now you want to fill a gap in the middle of an old recording instead. What changes?

<a id="sequence-models-checkpoint"></a>
## Checkpoint

You can follow one token from ID to vector, through a block, to a next-token score. You can calculate one attention output by hand, and say what the causal mask prevents.
