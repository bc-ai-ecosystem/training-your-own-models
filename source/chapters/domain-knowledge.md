<a id="teach-domain-conventions-without-turning-weights-into-a-database"></a>
# Teach domain conventions without turning weights into a database

"Teach the model our business" hides two requests. One is to understand how your world works: what the words mean, how the codes are built, which step follows which. The other is to answer questions about today: how many are left, where it is stored, which version of the policy applies. Training can help with the first. For the second, it produces a model that is right until Tuesday and does not know which Tuesday.

> **Principle.** Volatile facts belong outside the weights. Put in the weights what stays true, and give the model what changes at the moment it answers.
>
> **Use it when** you hear "fine-tune it on our documents". **It misleads when** a fact never changes and is needed in every answer; then the weights are a reasonable place for it.

<a id="start-with-the-questions-the-model-must-answer"></a>
## Start with the questions the model must answer

Write the test questions before you choose a method, and sort them by kind:

| Kind | Example | Where the answer should come from |
|---|---|---|
| Terms and conventions | "What does the letter in a bin code mean?" | Weights, or one fixed page of instructions |
| A changing fact | "Which bin holds P-508 now?" | A lookup, at the moment of asking |
| Reasoning over a document | "Which field is missing on this form?" | The document in the prompt, a skill in the weights |
| No evidence | "What does P-508 cost?" with no price source | Saying so |
| Two versions | Two manuals with different dates | Both documents, dates included |
| Outside the domain | "What is the capital of Peru?" | Whatever the model could do before |

Score them separately. A single average would let a gain on terms hide invented stock counts.

**Retrieval-augmented generation**, RAG, finds relevant documents and places them in the prompt when the question arrives. [L21](#source-l21) You can update a document without training, and you can show which one was used. It brings its own work: {{ch:retrieval}} builds and tests the search, and access rules must apply before a passage reaches the prompt.

<a id="continued-pretraining-changes-the-text-distribution"></a>
## Continued pretraining changes the text distribution

**Continued pretraining** takes pretrained weights and carries on with the original objective, predict the next token, on your own text. Every token is a target. Nobody has to write questions and answers. Studies of domain-adaptive pretraining found gains in the settings they tried; that is not a promise about your corpus. [L22](#source-l22)

Start from a **base model**, one that has not yet been turned into an assistant. Plain prose is what it was trained on. Train an instruction model on raw prose and it can drift back toward continuing text instead of answering.

A record is a document:

```json
{"source_id": "page-0-0", "text": "Harbour Street warehouse guide. Every bin whose code starts with C is in the paint store. P-960 lives in bin E-09. ..."}
```

Documents stay whole and separate, and the split is by document, or better by author or year. Two neighboring paragraphs in different splits are a leak.

<a id="facts-in-the-weights-then-the-facts-change"></a>
## Facts in the weights, then the facts change

A fictional warehouse has 60 parts. Each part sits in a bin, and the bin's letter says which room it is in. The letter rule is a **convention**: it is printed on the walls. The bin of a part is a **fact**: people move things.

The experiment trains `Qwen/Qwen3-0.6B-Base` on 400 short pages about the old warehouse. Then about half of the parts move. Each question is a sentence to finish, in wording the pages never use:

- the rule: `If a bin code begins with D, look for that bin in`
- the fact: `The bin that currently stores part P-508 is bin`
- the fact, with the current record in front: `Record for part P-508: bin D-22. The bin that currently stores part P-508 is bin`

One copy of the model is left alone. Three others are trained with a gentle, a medium and a strong learning rate, for the same number of updates. Predict before you read on: what does each copy know, and what will it say about a part that has moved when the new record is right in front of it? In this seed, 30 bins changed and five moves stayed within the same room. The record and stale-answer checks below exclude those five. The language probe uses ten sentences.

```bash
cd examples/llm
python facts_in_weights.py --out runs/facts --seeds 1
```

| Model | Knows the letter rule | Recites the bin before the move | Reads the record for 25 parts that changed rooms | Perplexity on ordinary sentences |
|---|---:|---:|---:|---:|
| Untouched | {{m:facts-in-weights:untouched_rule}} | {{m:facts-in-weights:untouched_memory}} | {{m:facts-in-weights:untouched_record}} | {{m:facts-in-weights:untouched_ppl}} |
| Gentle, `5e-6` | {{m:facts-in-weights:gentle_rule}} | {{m:facts-in-weights:gentle_memory}} | {{m:facts-in-weights:gentle_record}} | {{m:facts-in-weights:gentle_ppl}} |
| Medium, `1e-5` | {{m:facts-in-weights:medium_rule}} | {{m:facts-in-weights:medium_memory}} | {{m:facts-in-weights:medium_record}} | {{m:facts-in-weights:medium_ppl}} |
| Strong, `2e-5` | {{m:facts-in-weights:strong_rule}} | {{m:facts-in-weights:strong_memory}} | {{m:facts-in-weights:strong_record}} | {{m:facts-in-weights:strong_ppl}} |

Go down the columns.

**The rule came first.** Gentle training was enough. The rule is on almost every page, so it is repeated far more often than any single bin. That is typical of conventions, and it is why continued pretraining can teach them.

**The facts came last, and at a price.** To recite nearly all the bins, the model had to be trained so hard that ordinary English suffered. **Perplexity** is `e` to the power of the loss, and roughly the number of equally likely tokens the model hesitates between. Lower is better. On sentences about soup, rain and railways it went from {{m:facts-in-weights:untouched_ppl}} to {{m:facts-in-weights:strong_ppl}}.

**Then the parts moved.** From memory, the strong model gives the old bin for {{m:facts-in-weights:strong_stale}} of the parts that changed rooms. You probably expected that. The third column is the one to remember. Put the new record in the prompt, and the untouched model simply reads it. The strong model still names the *old* bin {{m:facts-in-weights:strong_record_stale}} of the time, and often a bin that belongs to neither version. Training the facts in did more than let them go stale. It spoiled the cure.

{{receipt:facts-in-weights}}

This is a small model, trained on one kind of page, with one seed. Mixing in ordinary text would probably soften the damage. The order of events is what to take with you: conventions first, facts late, and reading a record is an ability you can lose.

<a id="a-staged-domain-project"></a>
## A staged domain project

1. Collect licensed documents. Remove duplicates. Keep version and date with each one.
2. Hold out whole documents.
3. Measure the untouched model, bare and with retrieval, on every kind of question. Often you can stop here.
4. If terms and conventions are the gap, try a short continued-pretraining run on the base model. Count tokens before you choose a number of passes.
5. Add supervised examples that show how to *use* a record, with {{ch:adapters}}.
6. Compare fairly: base + supervised examples against continued pretraining + the same supervised examples. Without that pair you cannot tell which phase helped.

At every stage, re-measure something you did not train. **Catastrophic forgetting** is the usual name for losing an old ability while gaining a new one. Mixing ordinary text back into the training data is a common remedy to test, and its proportion is one more setting to choose on validation.

<a id="knowledge-editing-has-a-different-promise"></a>
## Knowledge editing has a different promise

Could you change just the one fact inside the weights? Methods such as ROME and MEMIT do targeted edits in the models they studied. [L23](#source-l23) [L24](#source-l24) They show that some associations can be changed more precisely than by retraining. They do not turn a network into a table with rows. Test any edit in four ways: does the answer change, does it change under a different wording, do other facts stay, and do the consequences follow? If P-508 moves to the attic, "which parts are in the attic?" has a new answer too.

For stock, prices, policies and permissions, use the store that already holds them. You also get a record of who changed what.

<a id="exercises-domain-knowledge"></a>
## Try it

1. Put the *old* record in the prompt of the trained model after the move. Then put both records in, each with a date. Predict which one it follows. Change `RECORD` in `facts.py` and look.
2. Train the model that already learned the old warehouse on `documents(new, ...)` as well. Predict whether the old bins disappear, and check the ordinary-text loss.
3. List ten facts from your own work. Mark each one "true in five years" or "may change this month". Which of them would you accept a wrong answer about?
4. The rule is not about language. A model predicts delivery times from address features and was trained when one bridge was closed. Which knowledge is a convention here, which is a fact, and how would you feed the fact in?

**Checkpoint.** For any sentence you would like the model to "know", you can say whether it belongs in the weights, in the prompt or in a database, and what goes wrong if you choose otherwise.
