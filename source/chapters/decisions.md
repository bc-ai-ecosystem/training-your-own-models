<a id="from-a-language-model-to-a-decision-model"></a>
# Project: turn a language model into a decision model

A customer writes: "My parcel was delivered to the wrong building. Can you help me find it?" Your program has to pick a team. You could ask a chat model and read its reply, but a reply is text. It can name a team you do not have, wrap the answer in an apology, or say "I am 90% sure" because that is the sort of thing people say. What you want is one number for each allowed answer, and some evidence about what the numbers are worth.

> **Principle.** The backbone and the output behavior are separate choices. A network trained to continue text already computes a rich description of what it has read; what you make it say with that description is up to you.
>
> **Use it when** the possible answers are known at the moment you ask. **It misleads when** you take a neat distribution over the allowed answers as proof that one of them is right, or that the list is complete.

<a id="the-project-read-a-situation-score-the-allowed-answers"></a>
## Read a situation, score the allowed answers

{{Ch:sequence-models}} follows a sentence through a transformer: tokens become vectors, layers let each position read the earlier ones, and at the end a **language-model head** turns the last vector into one score for every token in the vocabulary. Repeating that, one token at a time, is generation.

Only the last step belongs to text. Everything before it, the **backbone**, just produces a vector at each position. Take the head off, put something else on, and the same backbone can sort messages, rate answers or choose an action. It runs once and returns numbers. It has not stopped being a language model inside, and it no longer writes anything.

A raw score is called a **logit**: any number, positive or negative. **Softmax** turns a row of logits into positive numbers that add up to one. That makes them look like probabilities. Whether they behave like probabilities is a question for a test, further down.

<a id="the-first-conversion-replace-spelling-with-scoring"></a>
## Three levels of conversion

Start at the first level, and move up only when a measurement tells you to.

<a id="level-a-restricted-next-token-baseline"></a>
### Level A: keep the head, look at fewer tokens

Put the options in the prompt as A, B and C. Do not generate anything. Read the model's scores for the tokens `A`, `B` and `C` at the next position, ignore the rest of the vocabulary, and apply softmax to those three.

Nothing is trained, so this is the baseline to beat. Watch two things. A letter may have a different token when a space comes before it, so check which token your prompt really leads to. And three scores always normalize to a confident-looking answer, even when the model gave almost all of its probability to some other token. Look at the total before you throw the rest away.

You can also score the whole text of each option and compare. Longer options then collect more small penalties, so you need a rule for length, and the rule becomes part of the model.

<a id="level-b-fixed-label-classifier"></a>
### Level B: one output for each fixed label

Replace the vocabulary head with a small matrix that has one column per label. If the last vector has width D = 1,024 and there are K = 3 teams, the new head has 1,024 × 3 weights and 3 biases: 3,075 numbers.

Column 0 means billing for ever. That is right when the labels are stable. A fourth team means a new column and more training, and the model never sees the words that describe a team, so it cannot use them.

<a id="level-c-a-pointer-over-options-supplied-in-the-input"></a>
### Level C: point at an option in the input

Write the options into the input, and let the model point at one:

```text
Message:  ...
Question: ...
Option: Payments, receipts, invoices      <- last token: vector for option 0
Option: Couriers, late or missing parcels <- last token: vector for option 1
Option: Signing in, passwords             <- last token: vector for option 2
Decision:                                 <- last token: vector for the decision
```

Collect the vector at the end of each option and the vector at the end of `Decision:`. Two small matrices bring both kinds to a common width P, and the score of an option is a dot product:

```text
q      = decision_projection(vector at "Decision:")    [P]
keys   = option_projection(vectors at option ends)     [K, P]
logits = keys · q / sqrt(P)                            [K]
```

Now K can differ from one request to the next, and a new team is a new line of text. The output is a position in your list, so your program maps it back to an ID. The model cannot misspell it.

Placement matters. In a causal model a position reads only what came before it. The end of an option has read that option; a marker placed before the option would know nothing about it. `Decision:` comes last, so it has read everything. Earlier options have not read later ones, so the order of the list could affect the answer. We train with shuffled options, and then measure what is left of that effect.

With D = 1,024 and P = 256 the two projections hold 2 × (1,024 × 256 + 256) = 524,800 numbers.

<a id="a-decision-and-a-learning-update-with-numbers"></a>
## One decision and one update, with numbers

Take P = 2 so you can follow by hand. The decision vector is [1, 0] and the option keys are [1, 0], [0, 1] and [−1, 0].

| | Option 0 | Option 1 | Option 2 |
|---|---:|---:|---:|
| Dot product | 1 | 0 | −1 |
| Divided by √2 | 0.7071 | 0 | −0.7071 |
| Softmax | 0.5760 | 0.2840 | 0.1400 |

If option 0 is right, the **cross-entropy** loss is −ln(0.5760) = 0.5517. If option 1 is right, the same prediction costs −ln(0.2840) = 1.2588. The loss only asks how much probability the right answer got.

The gradient for each logit is the predicted probability minus the target, which is 1 for the right option and 0 for the others. With option 1 right:

[0.5760 − 0, 0.2840 − 1, 0.1400 − 0] = [0.5760, −0.7160, 0.1400]

Descent moves against the gradient: option 0 goes down most, option 2 a little, option 1 up. Backpropagation carries this into the two projections and, if you allow it, into the backbone.

<a id="what-changes-in-the-program"></a>
## The records

The project is a help desk again, with fictional messages. For each message there are three questions:

- **route**: which team? Three to seven options, drawn from eight teams with varying descriptions. In one record out of five the right team is not on offer, and the answer is "None of the teams listed here".
- **refund**: refunds are allowed up to N days after purchase; is this one inside the window? Yes, no, or the message does not say. Half of the cases with a date fall within three days of the limit.
- **contact**: has this customer written before? Yes, no, or the message does not say.

<a id="input-and-labels"></a>
### Input and labels

```json
{"id": "delivery-3-2-route", "group": "delivery-3", "kind": "route",
 "state": "My box has been sitting at the depot since Friday. It is a gift for my aunt.",
 "question": "Which team should handle this message?",
 "options": [{"id": "access", "text": "Trouble logging in"},
             {"id": "delivery", "text": "Getting an order to the right place"},
             {"id": "none", "text": "None of the teams listed here"}],
 "label": "delivery"}
```

`label` names an option by its ID and never by its position. When training shuffles the options, the position is looked up again, so label and option cannot drift apart. The model sees each option's text. It never sees the IDs or the label. `kind` is optional and only used in reports.

<a id="training-data-is-part-of-the-architecture"></a>
### The group is the unit

Every message starts from one of 128 hand-written opening sentences, and a **group** is everything built on one sentence: several messages, three questions each. Those records are near-copies, so a group stays in one split. Training has 64 groups and 1,536 records, dev (our validation split) 16 and 192, calibration 24 and 432, test 24 and 432. For the test, think 24 more than 432.

Dev, calibration and test each have their own ways of stating a date or an earlier contact, which training never shows. If the right option were always the longest, or first, or the only one with a comma, the model would learn that instead. Look for such shortcuts before you train. {{Ch:data}} explains how.

Two of the three questions have an explicit way to say "the message does not tell you", and the third can say "none of these". A closed list forces probability onto something. If you do not offer a way out, the model has to pick a wrong answer.

<a id="run-the-complete-option-pointer-project-first"></a>
## Run it

```bash
cd examples/decision_pointer
python -m unittest test_decisions
python make_decisions.py --out data/helpdesk
```

First the systems that a trained pointer has to beat:

```bash
python baselines.py words  --splits dev calibration --out runs/words
python baselines.py letter --splits dev calibration --out runs/letter
python baselines.py text   --splits dev calibration --out runs/text
python baselines.py rule   --splits dev calibration --out runs/rule
```

`words` is TF-IDF with logistic regression, trained on the same records. `letter` is level A with Qwen3-0.6B, untrained. `text` asks the same model to write the chosen option out, then looks for exactly one option in the reply. `rule` answers only the refund question, by finding two numbers and comparing them.

<a id="train-a-head-and-then-the-complete-model"></a>
### Train a head, then the complete model

```bash
python decision_pointer.py train --mode head --epochs 12 --head-lr 3e-4 --run runs/head-0
python decision_pointer.py train --mode full --epochs 4  --run runs/full-0
```

<a id="what-gets-updated"></a>
`head` freezes the backbone and trains only the two projections. `full` trains all 596 million weights as well, with a rate of 0.00002 for the pretrained weights and 0.001 for the new ones, which start from random numbers. For `head` we tried three rates on dev and kept 0.0003. Between them lies an adapter, as in {{ch:adapters}}: frozen weights, small trained additions, and the head.

<a id="forward-pass"></a>
The forward pass runs the backbone once for each record and picks out the positions it recorded while building the text. With padding, the last column of the array may be padding, so the program never assumes that the last column is the answer. A record that is too long is refused. Cutting it could remove the evidence, or an option.

<a id="loss"></a>
The loss is cross-entropy over the K option scores and nothing else. The next-token loss plays no part. Two variations you may meet: if several labels can be true at once, give each its own yes/no question, because one softmax makes them compete. And if a person gave you a distribution (seven of ten said billing), use it as the target instead of a single answer.

While it loads, the library reports that `lm_head.weight` is unexpected. That is the text head, and this is the moment it is thrown away. After every epoch the program scores the dev split, and it keeps the checkpoint with the lowest dev loss.


<a id="what-the-pointer-learned"></a>
### What the run showed

Everything was fixed on the dev and calibration splits. Then each system scored the 432 test records once.

Accuracy. The two pointers are means of three seeds:

| System | all | route | refund | contact |
|---|---:|---:|---:|---:|
| words | {{m:decision-pointer:words-accuracy}} | {{m:decision-pointer:words-accuracy_route}} | {{m:decision-pointer:words-accuracy_refund}} | {{m:decision-pointer:words-accuracy_contact}} |
| letter | {{m:decision-pointer:letter-accuracy}} | {{m:decision-pointer:letter-accuracy_route}} | {{m:decision-pointer:letter-accuracy_refund}} | {{m:decision-pointer:letter-accuracy_contact}} |
| letter, after six solved examples | {{m:decision-pointer:letter-6-accuracy}} | {{m:decision-pointer:letter-6-accuracy_route}} | {{m:decision-pointer:letter-6-accuracy_refund}} | {{m:decision-pointer:letter-6-accuracy_contact}} |
| text | {{m:decision-pointer:text-accuracy}} | {{m:decision-pointer:text-accuracy_route}} | {{m:decision-pointer:text-accuracy_refund}} | {{m:decision-pointer:text-accuracy_contact}} |
| pointer, `head` | {{m:decision-pointer:head-accuracy}} | {{m:decision-pointer:head-accuracy_route}} | {{m:decision-pointer:head-accuracy_refund}} | {{m:decision-pointer:head-accuracy_contact}} |
| pointer, `full` | {{m:decision-pointer:full-accuracy}} | {{m:decision-pointer:full-accuracy_route}} | {{m:decision-pointer:full-accuracy_refund}} | {{m:decision-pointer:full-accuracy_contact}} |
| rule | | | {{m:decision-pointer:rule-accuracy_refund}} | |

{{receipt:decision-pointer}}

**The knowledge was in the backbone.** Asked in words, this small model is close to guessing. The same weights with a trained head do far better, and with everything trained better still. Its written answers always named an option, so the format was never the problem.

**It is not good at everything.** Look at refund for each seed, and only at the questions that contain a date:

| | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Right, when there is a date | {{m:decision-pointer:dated-0}} | {{m:decision-pointer:dated-1}} | {{m:decision-pointer:dated-2}} |
| Training loss, last epoch | {{m:decision-pointer:loss-0}} | {{m:decision-pointer:loss-1}} | {{m:decision-pointer:loss-2}} |

Seed 0 learned to compare two numbers. Seed 1 tossed a coin, and its loss says so. Of the 1,536 training records, 391 are refund questions with a date. If the model knows everything else and guesses between yes and no on those, the average loss is 391 / 1,536 × ln 2 = 0.176. When a loss stops falling, work out which guess would produce it. Seed 2 was on its way: in later epochs it got more dev answers right. But it was so sure of its remaining mistakes that the dev loss went up, and the saved checkpoint is the one from epoch 1.

One seed would have told you that the method works, or that it does not, depending on which one you ran. And `rule`, a few lines of ordinary code, gets every one of these questions right. It was written for the way our generator states dates, and real customers are less tidy. Even so, a comparison of two numbers belongs in code.

**More ways of saying it.** Our first version of the data stated a date or an earlier contact in only three ways. Trained on three (`--wordings 3`), the model does well on its training sentences and badly on new ones. With ten ways, and not one record more, accuracy on contact went from {{m:decision-pointer:three-accuracy_contact}} to {{m:decision-pointer:full-accuracy_contact}}. The dev split shows the difference only because its wording is new as well. Repeat the training sentences there, and it has nothing to say about this.

<a id="calibration-probabilities-need-testing"></a>
## Calibration: probabilities need testing

Suppose you collect a hundred decisions that were made with about 0.9 probability, and 65 were right. The model is **overconfident**. A model is **calibrated** when the 0.9 decisions are right about nine times in ten, the 0.6 decisions six times in ten, and so on.

Three numbers describe this, and each sees something different:

- **Negative log likelihood**: the loss, averaged over held-out records. One very confident mistake costs a lot.
- **Brier score**: the squared difference between the probabilities and the truth, here added up over the options. It runs from 0 to 2.
- **Calibration error**: sort the decisions into ten bins by confidence, take the gap between average confidence and accuracy in each, and average the gaps, weighted by how many decisions are in the bin. Always look at those counts.

<a id="calibrate-without-training-on-the-calibration-examples"></a>
### One number, fitted on separate data

**Temperature scaling** divides every logit by one positive number T before softmax. T above 1 makes the probabilities more modest; T below 1 makes them bolder. The order of the options does not change, so accuracy stays exactly the same. [J17](#source-j17)

Fit T on the calibration split. The training split will not do: the model has nearly memorized it, and looks well calibrated there. Neither will the test split, since you would then be reporting a number you had tuned.

```bash
for s in calibration test; do
  python decision_pointer.py predict --run runs/full-0 --data data/helpdesk/$s.jsonl --out runs/full-0/$s.json
done
python evaluate.py --systems full=runs/full-0 --out runs/final --final-test
```

{{receipt:calibration}}

The fully trained model was overconfident, with a fitted temperature well above 1. After scaling, the loss and the calibration error both fell by a lot, and accuracy did not move, because it cannot. The head-only model was a different case. Its probabilities were already fair, and temperature did nothing for them: a calibration error of {{m:calibration:head-calibration_error_before}} before and {{m:calibration:head-calibration_error_after}} after. Modest probabilities and good decisions are different virtues.

Training longer can sharpen predictions even after training accuracy stops rising. That is one possible explanation. To check it, compare calibration across saved checkpoints on the same held-out groups.

<a id="know-when-not-to-answer"></a>
### Know when not to answer

Now you can choose a **threshold**: act when the highest probability is at or above it, otherwise pass the message to a person. Two numbers go together. **Coverage** is the share of decisions you act on. **Risk** is the share of those that are wrong.

We targeted 2% risk empirically on 24 calibration groups. The script scans every distinct cutoff and keeps the lowest qualifying one, including ties. An early error can be diluted by later correct answers. This gives no guarantee on new groups. Mean test risk was {{m:calibration:full-risk}}. Out of 432 decisions per seed we kept {{m:calibration:kept-0}} ({{m:calibration:coverage-0}}), {{m:calibration:kept-1}} ({{m:calibration:coverage-1}}) and {{m:calibration:kept-2}} ({{m:calibration:coverage-2}}).

So report both numbers, always. "Under 1% errors" is easy if you answer one message in thirty. And a threshold belongs to one model, one kind of data and one error budget. A 0.9 copied from somebody else's example means nothing here.

<a id="does-the-order-of-the-options-matter"></a>
### Does the order of the options matter?

It should not. We shuffled the options of every test record three times and asked again. The `full` pointer changed its answer in {{m:decision-pointer:full-order_changes_answer}} of the cases, `head` in {{m:decision-pointer:head-order_changes_answer}}, although both had been trained on shuffled options. An answer that depends on the order is an answer the model does not really have, so this check needs no labels and you can run it on live data.

If it matters, ask in several orders and average the probabilities. We did not test how much that helps.

<a id="a-one-24-gb-gpu-plan"></a>
## Will it fit?

Training all 596,574,720 weights takes four numbers of four bytes for each: the weight, its gradient, and two running averages kept by AdamW. That is 9.5 GB before a single activation. The run peaked at {{m:decision-pointer:full-peak}} with 16 short records in a batch. `head` keeps the backbone frozen in 16-bit numbers and peaked at {{m:decision-pointer:head-peak}}.

At three billion weights this full FP32 AdamW recipe needs 48 GB for parameter state. On this card consider an adapter, a different optimizer or offloading state. See {{ch:memory-and-compute}}.

<a id="what-this-category-does-2"></a>
## A model estimates; ordinary code authorizes

A decision has five parts: the evidence, the question, the allowed answers, the estimated probabilities, and a **policy** that says what happens next. The model owns one of them. Everything else is code you can read, test and change this afternoon.

The policy checks that the input is complete, applies the threshold, checks whether this user may do this thing at all, and then acts. A probability of 0.99 that a customer wants a refund is not permission to pay one. If an action needs a permission, a limit or a second person, it still needs them when the model is very sure.

The same goes for facts that code can work out. The refund question has an exact answer once two numbers are known. Let a model find the numbers in untidy text if you must, and let code compare them.

<a id="useful-application-patterns"></a>
### Where this is useful

- **Suggest a queue** beside the message and let a person confirm. Your first release should look like this. Every confirmation is also a label.
- **Ask several small questions** of one message, and combine the answers in code.
- **Automate the confident part**, with a threshold chosen on held-out data, and send the rest to people. Report how much was kept.
- **Choose a handler**: a rule, a small model, a large one, a person. Judge it by the final result, since a cheap handler given a hard case costs more than it saves.
- **Shortlist, then judge**: {{ch:retrieval}} finds twenty documents and a decision model scores each. Count what the shortlist missed separately from what the judge got wrong.

<a id="keep-the-service-boundary-honest"></a>
### Keep the service boundary honest

If a decision model runs as a service, hosted or your own, wrap it in a client that checks requests, sets a time limit, limits retries, and records the exact model version with every answer. Give tests a fake model that says it is fake. Tests that pass with the fake show that your program works. They say nothing about the model.

Two services with the same JSON fields are not interchangeable. `confidence` may be a calibrated probability in one and a raw softmax in the other. Score both on your own labeled records before you swap them.

<a id="predict-a-genuinely-new-decision-on-cpu-and-gpu"></a>
## Use it on a new message

Save one record as `fresh.jsonl`, on a single line and without a label:

```json
{"id":"fresh-1","group":"fresh-1","state":"The delivery notice says my parcel was left at a different building.","question":"Which team should handle this message?","options":[{"id":"billing","text":"Payments and invoices"},{"id":"delivery","text":"Couriers and missing parcels"},{"id":"access","text":"Sign in and passwords"}]}
```

```bash
python decision_pointer.py predict --run runs/full-0 --data fresh.jsonl --out fresh-gpu.json
python decision_pointer.py predict --run runs/full-0 --data fresh.jsonl --out fresh-cpu.json --device cpu
```

<a id="inference"></a>
The output is a row of logits. Divide by the temperature, apply softmax, compare with the threshold, and hand the result to your policy. There is no call to `generate()`.

<a id="cpu-and-gpu-are-two-deployments-of-the-learned-function"></a>
The CPU run uses 32-bit numbers and the GPU run 16-bit ones, so the logits differ slightly. A decision near the threshold can fall on the other side. Treat a new device, a new number format or a quantized copy as a new deployment: run the calibration split through it and compare before you trust the old threshold. {{Ch:shipping}} covers the rest.

<a id="saving-the-model"></a>
### What to save

The head alone is a file of numbers that mean nothing. Keep together: the exact backbone (or the adapter and the name of its base), the tokenizer, the head, the text format down to the line breaks, the longest allowed input, the temperature, and the threshold with the error budget it was chosen for. A generic text-generation server cannot load this. It does not know there is a head.

<a id="many-questions-without-questions-contaminating-each-other"></a>
## Many questions about one message

Our program reads the message three times for three questions. That is simple and correct, so keep it as the reference. When messages are long you will want to read the message once and let several questions branch off it.

Say the state occupies positions 0 to 2, question A positions 3 and 4, and question B positions 5 and 6. Each branch may read the state and itself:

```text
reads:   S0 S1 S2 A0 A1 B0 B1     position ID
S0        1  0  0  0  0  0  0         0
S1        1  1  0  0  0  0  0         1
S2        1  1  1  0  0  0  0         2
A0        1  1  1  1  0  0  0         3
A1        1  1  1  1  1  0  0         4
B0        1  1  1  0  0  1  0         3
B1        1  1  1  0  0  1  1         4
```

Two things are needed and they are easy to confuse. The **mask** stops B from reading A. The **position IDs** restart after the state, so B sits where it would have sat if asked alone. With an ordinary causal mask, B reads A and its answer can depend on a question it has nothing to do with. Restarting the positions alone does not stop that, because a position ID blocks nothing.

The test is simple: change question A, and B's logits must stay the same, apart from rounding.

<a id="the-hybrid-model-trap"></a>
### The hybrid model trap

A mask controls attention. Some decoders also carry information along the sequence in other ways, with recurrent or convolution layers between the attention layers. Qwen3.5-0.8B is one: three linear-attention layers for every full-attention layer. [J14](#source-j14) In such a model the state of A flows into B whatever the mask says. Give each question its own row, or copy the saved state of the prefix for each branch, and run the test above before you believe either.

<a id="kv-caching-reuse-computation-without-changing-the-answer"></a>
### KV caching: reuse the prefix without changing the answer

In causal attention the state never reads the question, so its keys and values are the same whatever you ask. Save them once, in a **KV cache**, and let each question continue from its own copy. The question still has to read the state, so a longer state still costs something for each question. What you save is building it again.

The size of a cache for plain attention is:

```text
2 × layers × rows × cached tokens × KV heads × head width × bytes per number
```

The 2 is for keys and values. Qwen3-0.6B has 28 layers, 8 KV heads and a head width of 128. One row of 2,048 tokens at two bytes takes 234,881,024 bytes, or 224 MiB. That is arithmetic about the cache only, without weights or working memory. [J16](#source-j16)

Switch the cache off while training. A saved prefix that is cut loose from the graph stops the gradient there, and nothing warns you.

<a id="the-clm-route-encode-the-sides-separately"></a>
## The other route: encode the two sides separately

The pointer reads the options together with the message, so every new message means reading all the options again. If you choose among the same hundred actions all day, you can do what {{ch:retrieval}} does: one vector for the message, one for each action, and a dot product. The action vectors are computed once and stored, until the encoder, the wording or the normalization changes.

The price is detail. Two vectors cannot compare the "14 days" in one text with the "10 days" in the other as closely as a network that reads both. The choice depends on how many options you have, how often they repeat, and how fine the distinctions are. Measure both on your own task.

<a id="contrastive-learning-in-one-small-batch"></a>
Training is contrastive, with the matching action as the positive. Beware of the usual trap: if two messages in a batch have the same right action, each one's action is marked wrong for the other. {{Ch:retrieval}} shows what that does. Often the loss is also applied in the other direction, from action to message. People call that bidirectional matching, which has nothing to do with bidirectional attention.

<a id="study-a-small-typed-decision-service"></a>
## Read someone else's decision model

You will meet published models and services that do this job. Their pages show a leaderboard first. Read for these things instead:

1. **What does the head read, and from where?** That tells you whether options can change per request.
2. **How long may the input be, and what happens beyond that?** Look for a separate limit on the options. Text that is cut quietly is evidence that is lost quietly.
3. **What was it trained on, and what did the labels mean?** If a larger model supplied the probabilities, they are that model's opinions.
4. **Which data fitted the calibration?** If it came from the training items, the calibration is flattering.
5. **What do the authors say it does badly?** A page with no such section is a page to be careful with.

<a id="decision-models-as-of-october-2026"></a>
## Decision models as of October 2026

These names and numbers date quickly. They come from the projects' own pages, inspected on 2 October 2026. None of these models was run for this book.

<a id="why-laya-is-a-useful-first-study-model"></a>
### Laya

Laya is an open model of about 421 million parameters: a ModernBERT-large encoder with a decision head, given a message and a set of typed questions. [J24](#source-j24), [J25](#source-j25)

<a id="what-laya-reads-and-what-the-head-computes"></a>
**What the head reads.** Laya puts a marker *before* each option and scores the vector at the marker. In our model that would fail, because the marker could not know what follows. Laya's encoder is bidirectional: every position can use later text, so a marker in front of an option describes it perfectly well. For two questions of three options, padded to 128 tokens, the encoder emits numbers in the shape [2, 128, 1024], picking the markers gives [2, 3, 1024], and the scorer gives [2, 3]. [J26](#source-j26), [J32](#source-j32) Attention in ModernBERT is a mixture of local and global layers, so "every position reads every other" is a sketch. [J31](#source-j31)

**Limits.** The English configuration allows 512 tokens in all, and 192 of them for the question and options. Many long labels compete for those 192. [J27](#source-j27)

<a id="what-the-public-training-example-really-optimizes"></a>
**Training.** The public script mixes ordinary cross-entropy with a policy-gradient term that rewards good probability scores. [J28](#source-j28) The reward is a proper scoring rule, which means that honest probabilities score best on average with unlimited data. It does not promise that a finite model on your data will be calibrated. The repository warns that the calibration samples in one of its notebooks come from the training items. [J29](#source-j29) Start with cross-entropy, and add the rest if a held-out number improves.

<a id="read-the-limitations-as-carefully-as-the-headline"></a>
**What its authors report.** Weak results without task-specific training, overconfidence, sensitivity to how labels are worded, and an `act_probability` output that is a poor guide to whether to act. [J24](#source-j24) That is a useful page, and a good example of why a field called probability needs a test.

<a id="run-the-idea-before-studying-all-the-internals"></a>
If you try it, follow the repository's installation, note the exact revision, and begin with probes rather than a score: remove the sentence that carries the evidence, rename the option IDs, shuffle the options. Decide beforehand which of these should change the answer.

<a id="jev-kev-clm-and-jepa-are-different-names"></a>
### Jev, Kev and CLM

- **Jev** is a hosted, closed decision service from TypeSafe with typed answers and probabilities. Its inner workings and its training method are not published, so nothing here reproduces it. [J01](#source-j01), [J02](#source-j02) An article that explains its architecture says itself that it is speculation. [J04](#source-j04)
- **Kev** is an open project with a similar interface. It uses a pointer over options, as in this chapter, trained with adapters for its small released models, one of them 0.8B. [J03](#source-j03), [J13](#source-j13), [J23](#source-j23) Its tests compare packed questions with questions asked alone, and are worth reading for that. [J15](#source-j15)
- **CLM** encodes messages and actions separately, using an 8-billion-parameter encoder with small trained projections. [J05](#source-j05), [J18](#source-j18), [J19](#source-j19), [J21](#source-j21) Its head belongs to that encoder and will not fit another.

**JEPA**, which sounds like a relative, is an unrelated research idea about predicting representations.

<a id="would-granite-work-as-the-evaluator"></a>
### Would another backbone work?

Usually, after training. Any decoder gives you vectors to put a head on. IBM's Granite 4.2-3B, for example, is a dense decoder. [J22](#source-j22) The head does not move with you: even if two models have vectors of the same width, their coordinates mean different things. Check the width, the layer types, the tokenizer and the real parameter count, then train a new head and compare it with the old model on the same split.

<a id="reading-and-watching-order"></a>
### More to read and watch

An application lab called Ten Levels of Jev shows decisions entering ordinary control flow, with an offline fake provider and separate records of reported, estimated and unknown cost. [J33](#source-j33), [J34](#source-j34), [J36](#source-j36), [J37](#source-j37) One of its examples lets a destructive action through when confidence is above a fixed bar. [J35](#source-j35) Read it as a demonstration of branching, and do not copy the rule. Laya's authors describe adapting it to a browser agent, with the data they made for it. [J30](#source-j30) To build a decoder by hand, Karpathy's video is still the clearest, though its companion repository is now marked as deprecated. [J38](#source-j38), [J39](#source-j39)

<a id="exercises-with-checks"></a>
## Try it

1. **By hand.** In the worked example, divide the logits by a temperature of 2 before softmax. Which option wins, and what happens to the loss when option 1 is right?
2. **Fewer wordings.** `python make_decisions.py --wordings 1 --out data/one` writes training data of the same size in which a date, or an earlier contact, is stated in only one way. Predict the training loss and the dev accuracy after training on it. Which one tells you about the problem?
3. **Another kind of data.** A camera over a conveyor belt sends each picture of a part to "ship", "rework" or "scrap". Which of the three levels fits? What is the group? What belongs in the policy and not in the model?
4. **Two questions in one sequence.** You pack two questions behind one message, restart the position IDs, and the answer to B changes when you edit A. List what you would check, in order.

<a id="verification-status-for-this-chapter"></a>
## Checkpoint

You can take the text head off a language model and say what to put in its place, for fixed labels and for options that change. You fit a temperature and a threshold on data that trained nothing, and report how many decisions you kept along with how many of those were wrong. And your program would still refuse a forbidden action if the model were certain.

For a comparison of four ways to turn a message into features for the same kind of head, see {{ch:model-selection}}.
