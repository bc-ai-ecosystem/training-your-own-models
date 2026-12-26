<a id="choose-a-model-by-its-actual-structure-and-files"></a>
# Choose a model by its actual structure and files

You want to start from a model somebody else trained. Its name ends in a size, "0.6B" or "1B", and it is tempting to plan your memory from that. The size in a name is a label chosen by a publisher. It can leave out half the stored numbers, count only the parts that are active at one time, or round 1.6 down to 1. The configuration file is less friendly and does not lie.

> **Principle.** Count what is instantiated, not what the name says. A configuration file is an engineering document: with multiplication and addition you can turn it into a parameter count, a memory plan and a list of parts you may train.
>
> **Use it when** you choose a starting model, or somebody tells you a model "fits". **It misleads when** you treat the count as quality. It tells you what the model costs, never what it can do.

<a id="read-a-configuration-as-an-engineering-document"></a>
## Read a configuration as an engineering document

Open `config.json` of `Qwen/Qwen3-0.6B`, the model used in the next chapters. These fields matter first:

| Field | Value | What it tells you |
|---|---:|---|
| `vocab_size` | 151,936 | Rows in the [embedding table](#the-embedding-table-turns-ids-into-vectors), and the width of every prediction |
| `hidden_size` | 1,024 | Numbers in the vector that represents one token |
| `num_hidden_layers` | 28 | How many times that vector is transformed |
| `intermediate_size` | 3,072 | Width of the feed-forward step inside each layer |
| `num_attention_heads`, `head_dim` | 16, 128 | Queries: 16 heads of 128 numbers |
| `num_key_value_heads` | 8 | Keys and values: only 8 heads |
| `tie_word_embeddings` | true | The table that reads tokens also predicts them |

[L34](#source-l34)

Two rules turn this into a count. A linear map has input width × output width weights, plus one bias per output if it uses biases. An embedding table has vocabulary × width.

One layer of this model holds:

- Queries, 1,024 → 16 × 128 = 2,048 numbers: 2,097,152 weights
- Keys, 1,024 → 8 × 128 = 1,024: 1,048,576. Values: the same again
- The attention output, 2,048 → 1,024: 2,097,152
- Three feed-forward maps between 1,024 and 3,072: 9,437,184
- Four small normalization vectors: 2,304

That is 15,730,944 per layer and 440,466,432 for 28 layers. The embedding table adds 151,936 × 1,024 = 155,582,464, and one last normalization adds 1,024. Total: 596,049,920. "0.6B" is an honest name this time.

The eight key and value heads are **grouped-query attention**, GQA: several query heads share one key head and one value head. That saves weights here and saves more in the [cache used while generating](#training-and-generation-use-different-controls). It does not shrink every activation you must keep during training.

<a id="count-the-model-you-will-actually-load"></a>
## Count the model you will actually load

The companion script does this arithmetic for you. It builds the model with shapes and no numbers, so it needs no GPU and downloads only small text files:

```bash
cd examples/llm
python inspect_model.py
```

{{receipt:model-inspection}}

Now a puzzle you can solve by hand. The model's page reports 751,632,384 stored entries, not 596 million. [L03](#source-l03) Subtract the two numbers and you get 155,582,464: exactly one embedding table. The input table and the output head are **tied**, meaning one matrix does both jobs, but the file lists it under both names. An optimizer updates it once. Plan training memory from unique parameters, and download size from the stored entries.

The table answers a second question. {{m:model-inspection:embedding_share}} of this model is the embedding table. In a model with a similar vocabulary and smaller layers, the table can be the larger part: `gemma-3-270m` is published as about 170M of embeddings and 100M of transformer blocks. [L38](#source-l38) Two models of "the same size" can put their capacity in very different places.

The last lines of the script's output look ahead. **LoRA**, the method of {{ch:adapters}}, trains a small correction beside frozen weights, and the script prints how many numbers that correction has. The full-training figure, sixteen bytes per parameter, is explained in {{ch:memory-and-compute}}.

<a id="total-active-and-effective-are-not-synonyms"></a>
## Total active and effective are not synonyms

A **dense model** uses nearly all of its weights for every token. A **mixture of experts**, or MoE, sends each token through a few of its many expert networks. That reduces the arithmetic per token. The unused experts still have to be stored.

`Qwen3-30B-A3B` shows both numbers in its name: 30.5B total, 3.3B active. [L50](#source-l50) Suppose you store all 30.5B in four bits, half a byte each. That is 15.25 GB before any other cost. Active count hints at arithmetic per token. Memory traffic and kernels also determine speed. It says nothing useful about whether the model fits.

Another label is "effective". The card of Gemma 4 E2B gives 2.3B effective parameters and 5.1B with embeddings. [L51](#source-l51) When you read a size, ask which question it answers:

| Number | Question it answers |
|---|---|
| Unique, total | What must be stored, and what could be trained? |
| Stored entries | How big is the download? |
| Active | How much arithmetic does one token need? |
| Effective | Whatever the publisher defined. Read the card |

<a id="structure-decides-what-your-code-must-know"></a>
## Structure decides what your code must know

Parameter count is only the first check. Before you point a training script at a new model, find the answers to these:

1. **Which layers?** Most small language models repeat attention and feed-forward layers. A **hybrid** replaces some attention with convolutions or a recurrent state. The usual memory formulas and the usual list of adapter targets then miss parts of it.
2. **Which tokenizer?** Count tokens on your own text, including your part numbers and your languages. A larger vocabulary enlarges the table and may shorten the sequence. Measure it. Never swap a pretrained tokenizer: row 812 of the table means whatever token 812 meant during training.
3. **Which chat template?** The markers that separate roles were learned. {{Ch:adapters}} shows how to print them.
4. **Which context length did you test?** `max_position_embeddings` is what the code accepts, not what fits your card or works on your data.
5. **Which license?** Read it for the exact checkpoint. Two sizes from one family can differ.
6. **Which file format?** Prefer original weights, usually `safetensors`. Transformers can dequantize supported GGUF checkpoints for training, but discarded detail is gone. {{Ch:shipping}} exports a digit classifier to ONNX. [U19](#source-u19)

The scripts in this part of the book were checked with Qwen3 text models only. Another family needs the same checks again: print a rendered example, print the target, print the names of the trainable parameters, then do a short run and reload it.

<a id="exercises-reading-a-model"></a>
## Try it

1. Change `num_key_value_heads` from 8 to 16 on paper. Predict how many parameters the model gains, then work it out.
2. A model card says "1B". Its configuration has `vocab_size` 256,000, `hidden_size` 2,048 and untied embeddings. How much is spent before the first layer? What does that leave for the layers?
3. Pick a model you would like to use. Predict its largest group of parameters, then run `inspect_model.py --model <name> --revision <commit>`. If the script fails, write down which assumption broke.
4. The same habit works outside language. An image classifier has one 3 × 3 convolution from 512 to 512 channels and one final linear layer from 25,088 to 4,096 features. Which is larger? Guess before you multiply.

**Checkpoint.** You can take a configuration file and say how many unique numbers the model has, where most of them are, and why its download size or its name may disagree.

<a id="models-as-of-october-2026"></a>
## As of October 2026

This list dates quickly, and no other chapter needs it. It records cards and configurations read on 2 October 2026. It does not say which model is newest or best.

<a id="a-short-list-with-the-size-traps-made-explicit"></a>
### A short list with the size traps made explicit

| Checkpoint | Published size and structure | What to notice |
|---|---|---|
| `Qwen/Qwen3-0.6B` | Dense, 28 layers, GQA, Apache-2.0 | Used in this book [L02](#source-l02) |
| `Qwen/Qwen3-1.7B` | Dense, 28 layers, GQA | Same template and code, larger [L35](#source-l35) |
| `Qwen/Qwen3.5-0.8B`, `Qwen3.5-2B` | Vision encoder plus a hybrid language model | Needs different loading and adapter targets; count every component [L36](#source-l36) [L37](#source-l37) |
| `google/gemma-3-270m-it` | 270M, about 170M of it embeddings | Small blocks, large vocabulary [L38](#source-l38) |
| `google/gemma-3-1b-it` | Text only, Gemma terms | Check the license and the exact count [L39](#source-l39) [L40](#source-l40) |
| `ibm-granite/granite-4.0-350m`, `-h-350m` | Dense and hybrid versions, Apache-2.0 | One letter in the name, different layers inside [L41](#source-l41) [L42](#source-l42) |
| `ibm-granite/granite-4.0-1b` | 1.6B in its own table | The name drops more than a third of it [L43](#source-l43) |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | Dense, with published training resources | A good second baseline [L46](#source-l46) |
| `meta-llama/Llama-3.2-1B-Instruct` | Dense, GQA, community license | "1B" is rounded; the license is not Apache [L47](#source-l47) |

Names ending in "3B" are rounded too. Count before you rely on a three-billion limit. [L48](#source-l48) [L49](#source-l49)

<a id="liquid-models-offer-a-small-hybrid-comparison"></a>
### Liquid models offer a small hybrid comparison

LiquidAI publishes exact counts for its LFM2 cards: 354,483,968 parameters for the 350M model and 742,489,344 for the 700M one. [L55](#source-l55) The successor `LiquidAI/LFM2.5-350M` has 16 layers: ten short convolutions with input-dependent gates and six grouped-query attention layers. [L56](#source-l56) A short convolution mixes a few neighboring tokens; the attention layers carry information across long distances. [L60](#source-l60)

Next-token training works on such a model without new labels. The code around it changes: the cache, the padding behavior, the adapter targets, and the tool-call format, which looks like Python by default instead of JSON. Never run text a model produced through `eval`. Parse a small, fixed call syntax and check it against a list of allowed tools. [L57](#source-l57) [L58](#source-l58) [L59](#source-l59) The models use Liquid's own license.

Two later reading exercises, checked December 26, 2026. Liquid’s October 27 LFM3 1.7B base combines 13 short convolutions, five windowed attention layers and six global attention layers. Which keep a fixed history and which grow with the prompt? For December’s Qwen4-35B-A3B, budget roughly 35 billion main parameters plus about 20.5 billion in the ten-million-entry n-gram table. Neither checkpoint was run here. [U20](#source-u20) [U21](#source-u21)
