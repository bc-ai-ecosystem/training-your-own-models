<a id="project-make-related-text-easy-to-retrieve"></a>
# Project: make related text easy to retrieve

Someone types "Walter is burning up again". The article they need is titled "Badge printer: overheating protection". The two texts share no word, so keyword search finds nothing. You know they belong together, because you work there and everybody calls the badge printer Walter. How does a model come to know it?

> **Principle.** A contrastive model learns only from comparisons: this text belongs with that one, more than with the others in front of it. What you put next to a pair teaches as much as the pair itself.
>
> **Use it when** you have pairs that belong together and the words on the two sides differ. **It misleads when** some of "the others" also belong, or when a batch is too small to contain the confusion you want to remove.

<a id="what-an-embedding-represents"></a>
## What an embedding represents

An **embedding model** reads a text and returns one list of numbers, always the same length. Think of the list as a direction. Texts that belong together should point in nearly the same direction.

Scaling every vector to length one is called **L2 normalization**. After it, the **cosine similarity** of two texts is their dot product: 1 for the same direction, 0 for unrelated directions. Searching is then simple. Compute a vector for every document once and store them. For each question compute one vector, take the dot products, sort.

A network produces one vector per token, so something has to turn many into one. That step is **pooling**. **Mean pooling** averages the real tokens and leaves out the padding. **Last-token pooling** takes the final token, which in a causal model has read all the others. A pretrained model was trained with one of these. Use that one.

"Similar" has no fixed meaning. Two photographs can show the same product, the same color or the same room. The pairs you train on decide which of these the vectors will mean.

<a id="contrastive-learning-turns-a-batch-into-a-classification-problem"></a>
## Contrastive learning turns a batch into a classification problem

Take three questions and their three documents. Compute all nine similarities:

| | document 1 | document 2 | document 3 |
|---|---:|---:|---:|
| question 1 | **0.80** | 1.00 | 0.00 |
| question 2 | 0.96 | **0.60** | 0.80 |
| question 3 | 0.60 | 0.00 | **1.00** |

The pairs that belong together are on the diagonal. Now treat each row as a small exam: which of these three documents is yours? The right answer for row i is document i, and everything else in the row is a **negative**. No one labeled the negatives. They are there because they were in the batch.

Multiply the row by a **scale**, apply softmax, and take −ln of the probability on the diagonal. With scale 5:

| | probability of each document | loss |
|---|---|---:|
| question 1 | **0.268**, 0.728, 0.005 | 1.318 |
| question 2 | 0.619, **0.102**, 0.278 | 2.279 |
| question 3 | 0.119, 0.006, **0.876** | 0.133 |

The batch loss is the mean, 1.243. Question 2 has the most to learn: it prefers both of the other documents to its own. The gradient pulls its vector toward document 2 and pushes it away from document 1 first, because that is the bigger mistake. This is called **multiple-negatives ranking loss**, or InfoNCE. [M14](#source-m14), [J20](#source-j20)

The scale sets how sharp the exam is. At scale 20, common in practice, question 1's loss becomes 4.018, and nearly all the push goes to the single closest wrong document. Some libraries write a **temperature** instead, which is one divided by the scale.

An older relative is **triplet loss**: one anchor, one positive, one chosen negative, and a demand that the positive be closer by some margin. It stops teaching once the margin is met, so somebody has to keep finding harder negatives. [M23](#source-m23)

<a id="batch-size-means-something-different-here"></a>
## Batch size means something different here

Take document 2 out of the batch. Question 1 now chooses between document 1 (0.80) and document 3 (0.00), gets a probability of 0.982, and a loss of 0.018. It still prefers the wrong document. Nothing in this batch can show it.

So the batch is part of the question you ask, and that changes a habit from {{ch:training-loop}}. There, if a batch did not fit in memory, you split it into pieces and added up the gradients, and the result was the same. Here it is not. **Accumulation is not a larger batch**, because the other batch members are the negatives. Eight accumulated batches of 16 give each question 15 negatives, eight times over. One batch of 128 gives it 127 at once.

A batch of one pair has no negatives. Its loss is zero whatever the model does.

If you need more negatives than fit in memory, a **gradient cache** can help: it computes all vectors first, then recomputes the network in pieces with the right gradients. You pay in time. [M16](#source-m16)

<a id="train-a-tiny-encoder-from-nothing"></a>
## Train a tiny encoder from nothing

Before touching a pretrained model, watch the idea work where nothing else can explain the result.

`tiny_encoder.py` writes its own data. A document is three words from a manual: `faucet leaking bathroom`. A question is three words from a customer: `loo tap dripping`. There are 12 things, 12 faults and 12 places, with two words for each on each side, and no word is ever used on both sides. Keyword search scores exactly zero for every pair, right or wrong.

The encoder looks up one vector of 64 numbers per word, averages the three, passes them through a small network and normalizes. {{m:tiny-encoder:parameters}} parameters, all random at the start. It is told which question goes with which document and nothing else. The 1,728 combinations of thing, fault and place are divided: 1,200 for training, 200 for validation, 328 for the test. So a test document is a combination it has never met, made from words that it has.

```bash
cd examples/embeddings
python tiny_encoder.py --out runs/tiny
python tiny_encoder.py --out runs/tiny-sweep --sweep
python tiny_encoder.py --out runs/tiny-final --final-test
```

Predict before you look: how often will the right document come first among the 328?

{{receipt:tiny-encoder}}

The word vectors for `loo` and `bathroom` started as unrelated noise and ended up doing the same job, because the pairs left no other way to lower the loss. Nobody wrote a synonym list.

The same table shows the edge of it. Replace one word in each question by a synonym the encoder never met in training, such as `restroom` or `spout`, and it falls to {{m:tiny-encoder:test_unseen_word}}. A model trained from nothing knows the words it was shown. This is what you buy with a pretrained model: it has already met the words.

<a id="what-the-batch-did"></a>
### What the batch did

The sweep trains five seeds for each setting, all with 150 updates except one row.

| Batch | Pairs seen | Validation recall@1 |
|---|---:|---:|
| 2 | 300 | {{m:contrastive-batch:batch-2-recall@1}} |
| 8 | 1,200 | {{m:contrastive-batch:batch-8-recall@1}} |
| 16 | 2,400 | {{m:contrastive-batch:batch-16-recall@1}} |
| 64 | 9,600 | {{m:contrastive-batch:batch-64-recall@1}} |
| 128 | 19,200 | {{m:contrastive-batch:batch-128-recall@1}} |
| 16, accumulated 8 times | 19,200 | {{m:contrastive-batch:batch-16-accumulated-8-recall@1}} |
| 16, with 1,200 updates | 19,200 | {{m:contrastive-batch:batch-16-updates-1200-recall@1}} |

Larger batches win partly because they show more pairs, so compare the last three rows, which all show 19,200. Accumulating helps a lot over plain 16: the gradient is steadier. It does not reach the real batch of 128. And with this model it was better to spend the same pairs on eight times as many updates than to accumulate them. Accumulation solves a memory problem. It does not supply negatives.

These are small differences on an easy, artificial task, and one learning rate served every row. Take the direction from it and leave the numbers.

<a id="false-negatives-hard-negatives-and-leakage"></a>
## False negatives, hard negatives and leakage

The loss assumes that every other document in the batch is wrong. Suppose your knowledge base has two articles about resetting a password. When both are in a batch, the loss punishes the model for finding the second one useful. That document is a **false negative**.

The sweep forces this. In "2 copies" every meaning appears twice in the batch, in different words; in "4 copies", four times.

| | Final loss | Validation recall@1 |
|---|---:|---:|
| 2 copies, taken as wrong | {{m:contrastive-batch:copies-2-loss}} | {{m:contrastive-batch:copies-2-recall@1}} |
| 2 copies, hidden from the loss | {{m:contrastive-batch:copies-2-hidden-loss}} | {{m:contrastive-batch:copies-2-hidden-recall@1}} |
| 4 copies, taken as wrong | {{m:contrastive-batch:copies-4-loss}} | {{m:contrastive-batch:copies-4-recall@1}} |
| 4 copies, hidden from the loss | {{m:contrastive-batch:copies-4-hidden-loss}} | {{m:contrastive-batch:copies-4-hidden-recall@1}} |

Look at the loss first. A perfect model gives four equally good documents a probability of ¼ each, and −ln(¼) = 1.386. The loss cannot go below that, however long you train. If your contrastive loss gets stuck well above zero, look for duplicates before you change the learning rate.

The damage to the ranking is real, and smaller than the loss suggests. Here the copies are random, so their errors partly cancel. In real data they do not: the same popular article is the false negative over and over.

What to do about it: give equivalent documents the same group and never put two of a group in one batch, or hide them from the loss as the sweep does. In evaluation, list every correct document. "Nobody marked it as relevant" does not mean "irrelevant".

A **hard negative** is wrong but tempting: the right fault for the wrong machine, or last year's policy. It teaches more than a random one. The usual way to find them is to search with a simple system and take the high-ranking wrong answers, and that is also the best way to find documents that are right and were never marked. Read a sample yourself before you train on them. And mine with training questions only. Mining with test questions carries the test into the training set.

**Leakage** has a special form here. The search index may contain documents whose questions are held out, because the index is the database, and a user could search it today. What must stay out of training is the link between a held-out question and its document. If you will search documents that do not exist yet, hold out whole families of documents, or a period of time. {{Ch:data}} covers groups.

<a id="replace-the-fixture-with-your-own-query-to-document-task"></a>
## A help desk with nicknames

Now the job from the first paragraph. `make_retrieval_data.py` writes a fictional equipment help desk: 30 machines, 12 problems each, 360 short articles. It comes as three files, and yours would look the same.

`corpus.jsonl` holds the documents:

```json
{"doc_id": "badge-printer/heat", "text": "Badge printer. Overheating protection. Clear the ventilation grille and let the unit cool for ten minutes. Error code BP-111.", "group": "badge-printer/heat", "split": "val"}
```

`queries.jsonl` holds questions with their correct documents. It is a list, because there may be several:

```json
{"query_id": "badge-printer/heat-jargon-0", "text": "Can someone tell me why Walter is burning up?", "relevant_doc_ids": ["badge-printer/heat"], "split": "val", "kind": "jargon"}
```

`train_pairs.jsonl` holds the training pairs. `positive` repeats the document's text exactly:

```json
{"query": "Help, Walter won't start!", "positive": "Badge printer. Unit does not power on. Reseat the mains lead and press the reset breaker. Error code BP-110.", "doc_id": "badge-printer/power", "group": "badge-printer/power"}
```

The questions come in kinds, and they are scored separately:

| Kind | Example | What it takes |
|---|---|---|
| code | What does error BP-111 mean? | Matching a string |
| plain | The gadget that makes ID cards is burning up again. | Knowing English |
| jargon | Walter is burning up again. | Knowing that Walter is the badge printer |
| jargon-new | The same, for six machines whose nicknames are never in training | Something no training pair contains |

There are 768 training pairs, all of them jargon, for 192 articles about 24 machines. Validation and test ask about other articles on the same machines, with descriptions of the problem that training did not use. A new nickname tests transfer. Shared descriptions of faults can still help.

<a id="what-the-keyword-baseline-represents"></a>
### Start with keyword search

**TF-IDF** counts the words of each document and gives rare words more weight than common ones. Ours also counts neighboring pairs of words. No network, no GPU, and you can see why each result came up.

<a id="fresh-environment-for-the-cpu-retrieval-baseline"></a>
```bash
python make_retrieval_data.py --out data/helpdesk
python lexical_baseline.py --data data/helpdesk
```

On validation it puts the right article first for every error code, and almost never for the other two kinds. A neural model has to earn its place next to that, kind by kind.

<a id="install-the-neural-runtime-then-run-a-smoke-experiment"></a>
### Adapt a pretrained embedder

The model is Qwen3-Embedding-0.6B, 596 million parameters, trained by its makers to embed text. [M30](#source-m30), [M33](#source-m33) That is thirty thousand times the tiny encoder. It comes with a contract, which `encoder.py` follows: [M31](#source-m31), [M32](#source-m32)

- A question gets an instruction in front: `Instruct: {task}`, a new line, then `Query:` and the question. A document gets nothing.
- Pooling takes the last token, so padding goes on the left.
- Vectors have 1,024 numbers and are normalized.

Break one of these and nothing crashes. The results just get worse. If you change the model, look all three up again.

There are three ways to adapt it, from least to most:

- `map` freezes the network and learns one 1,024 × 1,024 matrix that corrects the *question* vectors. The document vectors do not change, so a stored index stays valid.
- `lora` adds small adapters inside the network, as in {{ch:adapters}}.
- `full` trains every weight.

```bash
python train_embeddings.py --mode map  --epochs 20 --seeds 0 1 2 --out runs/map
python train_embeddings.py --mode lora --seeds 0 1 2 --out runs/lora
python train_embeddings.py --mode full --seeds 0 1 2 --out runs/full
python evaluate_saved.py --runs runs/map runs/lora runs/full --out runs/compare
```

<a id="the-embedding-experiment-controls"></a>
All use the loss from the start of the chapter with scale 20 and 32 pairs per batch. A batch never holds two pairs for the same article, because that would be a false negative by construction. The untouched model is scored first and stays in the running: if no epoch beats it on validation, it is what gets saved. The score that decides is the average over the kinds, which can hide a collapse on one kind. Set a minimum acceptable score per kind before choosing.

<a id="what-the-comparison-showed"></a>
### What the comparison showed

One more competitor, before the results. `make_retrieval_data.py` also writes `nicknames.json`, the list a colleague could type in ten minutes: Walter = Badge printer, and so on. The system called **list** swaps each nickname for the real name and then uses the untouched embedder. No training.

Once the settings were fixed on validation, everything was scored on the test questions:

```bash
python evaluate_saved.py --runs runs/map runs/lora runs/full --out runs/final --final-test
```

Right article first, out of 360:

| System | code | plain | jargon | jargon-new |
|---|---:|---:|---:|---:|
| keyword | {{m:embedding-adaptation:keyword-code-top1}} | {{m:embedding-adaptation:keyword-plain-top1}} | {{m:embedding-adaptation:keyword-jargon-top1}} | {{m:embedding-adaptation:keyword-jargon-new-top1}} |
| untouched embedder | {{m:embedding-adaptation:untouched-code-top1}} | {{m:embedding-adaptation:untouched-plain-top1}} | {{m:embedding-adaptation:untouched-jargon-top1}} | {{m:embedding-adaptation:untouched-jargon-new-top1}} |
| list + untouched embedder | {{m:embedding-adaptation:list-code-top1}} | {{m:embedding-adaptation:list-plain-top1}} | {{m:embedding-adaptation:list-jargon-top1}} | {{m:embedding-adaptation:list-jargon-new-top1}} |
| map | {{m:embedding-adaptation:map-code-top1}} | {{m:embedding-adaptation:map-plain-top1}} | {{m:embedding-adaptation:map-jargon-top1}} | {{m:embedding-adaptation:map-jargon-new-top1}} |
| lora | {{m:embedding-adaptation:lora-code-top1}} | {{m:embedding-adaptation:lora-plain-top1}} | {{m:embedding-adaptation:lora-jargon-top1}} | {{m:embedding-adaptation:lora-jargon-new-top1}} |
| full | {{m:embedding-adaptation:full-code-top1}} | {{m:embedding-adaptation:full-plain-top1}} | {{m:embedding-adaptation:full-jargon-top1}} | {{m:embedding-adaptation:full-jargon-new-top1}} |

{{receipt:embedding-adaptation}}

Read the table by column.

**Codes.** Keyword search got every code here. Combining keyword and embedding ranks, counting only positive scores from each system, moved untouched code top-one accuracy from {{m:embedding-adaptation:untouched-code-top1}} to {{m:embedding-adaptation:untouched+keyword-code-top1}}, while plain questions went from {{m:embedding-adaptation:untouched-plain-top1}} to {{m:embedding-adaptation:untouched+keyword-plain-top1}}. Test ambiguous and unfamiliar codes before sending a query to keyword search alone.

**Plain English.** The untouched embedder does what keyword search cannot, though it is no wizard: {{m:embedding-adaptation:untouched-plain-top1}} first, {{m:embedding-adaptation:untouched-plain-recall@5}} in the first five.

**Nicknames.** All three trained systems learned them. For the first `map` seed we looked at every test answer: all 96 came back with the right machine, and the 18 misses were the wrong *problem* on the right machine. "Has to be opened up to a new starter" found the article about a machine that does not start. The pairs delivered what they contained, and the next pairs to collect are about wording of problems, not about names.

**Nicknames never seen.** Training did nothing, as it should. The typed list works nearly as well for new machines as for old ones, because adding a machine is adding a line. If you can write the missing facts down, write them down first. Training earned its extra {{m:embedding-adaptation:map-jargon-top1}} against {{m:embedding-adaptation:list-jargon-top1}} by also learning how these people describe trouble.

Now look at what training cost. The 768 pairs were all about nicknames, and nothing in the loss asked the model to keep anything else. `lora` and `full` drove the training loss almost to zero and lost nearly all of the code search on the way. We would have missed that with one average score over nickname questions. `map` changed {{m:embedding-adaptation:map-parameters}} numbers instead of {{m:embedding-adaptation:full-parameters}}, needed {{m:embedding-adaptation:map-peak}} of GPU memory instead of {{m:embedding-adaptation:full-peak}}, came close on the nicknames and forgot the least. `full` has something to show too: it was best on plain questions.

We compared two learning rates for `lora` on validation and only one for the others, so do not read this as a ranking of the methods. Read it as a reason to try the small change first and to keep score on what you were not training.

<a id="evaluate-the-retrieval-product-not-just-its-loss"></a>
## Which number to look at

- **Top-1**: how often the first result is right.
- **Recall@k**: the share of the correct documents that appear in the first k. Use it when something after the search reads k results.
- **MRR@k**: one divided by the position of the first correct result, or zero if it is not in the first k, averaged. A correct result in place 3 earns ⅓.
- **nDCG@k**: gives credit for every correct result, less the further down it is. Use it when documents can be more or less relevant. [M18](#source-m18)

Always rank against the whole collection. Picking the right document out of ten hand-picked ones is a different and much easier job.

A cosine of 0.8 does not mean "80% likely to be right". It means whatever 0.8 means for this model on this kind of text. If your system has to say "I found nothing", choose that threshold on real questions, including some that have no answer in the collection.

When results matter, add a second stage. A **reranker**, also called a cross-encoder, reads the question and one document together and scores the pair. It sees details that two separate vectors lose, and it is slow, because nothing can be computed in advance. So search finds fifty candidates and the reranker sorts them. It cannot rescue a document that the search did not find. Measure the two stages separately.

<a id="use-the-trained-index-consistently"></a>
## Keep the index and the encoder together

A stored vector means something only to the encoder that made it. If you change the weights, the pooling, the instruction, the maximum length or the way documents are cut up, compute all the document vectors again. Mixing old and new raises no error. `map` is the one exception here, since it leaves the documents alone. `train_embeddings.py` writes a `contract.json` with every adapted encoder, and the loader refuses a different query format.

```bash
python search.py runs/lora/seed-0 "Walter is burning up again"
```

For a few hundred thousand documents, computing every dot product is fine. Beyond that, an approximate index is faster and misses some results. Compare it with the exact answer on a sample of questions.

Two rules have nothing to do with machine learning. Check permissions, dates and product versions with ordinary filters, before or after the search, because a vector search will happily return a private document that is very similar. And treat stored vectors as sensitive when the texts are: they are made from the text and can give parts of it away.

<a id="match-embedding-architecture-and-supervision-to-the-task"></a>
## What one vector cannot hold

One vector per text is cheap to store and compare. It is also a summary. A small, decisive detail in a long document may leave no trace in it. Cut long documents into passages, or use a model that keeps several vectors per document, at the price of a larger index.

If training is the answer, spend your time on pairs. A few hundred real questions with checked answers, including confusing ones, usually beat a flood of generated paraphrases, because the paraphrases contain nothing the model did not know. In the help desk, 768 pairs worked because they carried exactly the 24 facts that were missing. Look at a sample of misses before you collect more, and ask which fact would have fixed each one.

<a id="extend-embeddings-to-images-and-multiple-modalities"></a>
## Images and other kinds of data

Nothing in the loss mentions text. Replace one encoder by an image encoder, train on photographs with their captions, and you can search pictures with words. CLIP was trained this way. [M17](#source-m17) Two models that were never trained together do not line up, even if their vectors have the same length.

The batch rules carry over. A caption such as "a dog on a beach" fits many pictures in a large batch, and all but one of them count as wrong. For pictures alone, a pair is often two altered copies of one image, and the alterations decide what the vector ignores. If you crop hard enough to cut off the label on a bottle, you teach the model that labels do not matter.

A single vector for an image also gives up position. To mark where something is, see {{ch:spatial-outputs}}.

<a id="take-the-device-name-away"></a>
## Take the device name away

“Why is the caller just a silhouette during daytime meetings?” The article calls it a subject dark against a bright window. Try asking again with “camera” in front. Then try just the fault code, `C-192`. One article, three different ways to lose it.

The [companion](https://github.com/MrScripty/training-your-own-models-companion) at `d9abf76` has 24 invented articles in `projects/retrieval`. Keep the questions out of the index. Each has one designated answer. Recall at five here is the fraction of questions whose article appears in the first five results. Require 90% on **each** of those three kinds of question.

Start with word TF-IDF. Compare three ways to turn a sequence into one vector. MiniLM averages the real token vectors [U37](#source-u37). Our BGE recipe takes the first token [U38](#source-u38). Qwen3-Embedding takes the last real token [U39](#source-u39). Use the query instruction for each model that needs one. Normalize the vectors before taking dot products.

To combine word and vector search, let each list vote. A result at rank *r*, counting from one, gets 1 / (60 + *r*) votes from that list. Ignore nonpositive scores. Add the votes. This version of **reciprocal rank fusion** lets a second place in both lists beat a first place in one and no vote in the other. Work out 2 / 62 and 1 / 61 to see why. An irrelevant word match gets a vote too.

From the download run `python examples/studies/recheck.py search`. The replay counts hits from each correct article's saved rank. The companion also keeps every ordered list.

{{receipt:help-search}}

| Search | Code hits | Device named | Array bytes | Warm median ms |
|---|---:|---:|---:|---:|
| Words | {{m:help-search:lexical_code}} | {{m:help-search:lexical_named}} | {{m:help-search:lexical_bytes}} | {{m:help-search:lexical_ms}} |
| MiniLM | {{m:help-search:mini_code}} | {{m:help-search:mini_named}} | {{m:help-search:mini_bytes}} | {{m:help-search:mini_ms}} |
| BGE | {{m:help-search:bge_code}} | {{m:help-search:bge_named}} | {{m:help-search:bge_bytes}} | {{m:help-search:bge_ms}} |
| Qwen | {{m:help-search:qwen_code}} | {{m:help-search:qwen_named}} | {{m:help-search:qwen_bytes}} | {{m:help-search:qwen_ms}} |

These are exact scans of a tiny index on one CPU. The bytes exclude model weights, vocabulary and software overhead. Of the two qualifying searches, try MiniLM first for five suggestions. It put only {{m:help-search:mini_plain_first}} plain answers first. A short list for a person and a single automatic answer are different products.

Match a known code directly. If two different codes appear or one is unknown, ask for clarification. The project's separate lookup check covers those cases. It leaves the raw rankings alone so that a good dictionary cannot hide a bad search.

To test the same catalog on new questions and damaged identifiers, see {{ch:workshop-search}}.

<a id="reserve-the-test-set-for-one-final-comparison"></a>
## Try it

1. **By hand.** Add a fourth document to the worked example, with similarity 0.90 to question 3 (its own document scores 1.00). At scale 5, does question 3's loss go up or down? Predict, then compute it.
2. **Same pairs, tiny batches.** The default run shows the tiny encoder 38,400 pairs, in 600 batches of 64. Show it the same number in batches of 4: `python tiny_encoder.py --batch 4 --updates 9600 --seeds 0 1 2 --out runs/tiny-b4`. Does it catch up with the {{m:tiny-encoder:val}} of the default?
3. **Another kind of data.** You train on ten-second clips of songs, and a pair is two clips from the same song. A batch holds 64 songs by 20 bands. What are the likely false negatives, and what will the vectors learn to ignore?
4. **One answer.** Predict whether MiniLM still clears the plain-query floor when you show one answer. Check the replay. Then consider a new machine. A 31st machine arrives on Monday and staff call it Biscuit. Name two ways to make search work for it by Monday afternoon, and one reason to retrain later.

<a id="retrieval-checkpoint"></a>
## Checkpoint

You can compute a contrastive loss for a small table, and say why accumulating gradients gives a different answer from a larger batch. You can name what your training pairs contain that the pretrained model lacks. And you report each kind of question separately, next to keyword search.
