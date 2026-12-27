<a id="which-router-earned-the-job"></a>
# Which model earned the job?

“The bus never arrived. Please reverse the fare.”

You have four desks. One handles deliveries, one handles refunds, one sends invoices and one helps people sign in. Where would you send that message? Now cover the second sentence and read it again.

> **Principle.** Pick the challenger on validation data. Before you open the test set, write down how much better it must be to earn the extra work.
>
> **Use it when** several models can do the same job. **It misleads when** your sample leaves out the cases that cost you most.

<a id="a-customer-gets-two-turns"></a>
## A customer gets two turns

Suppose a router handles four messages from two customers. It gets three right. How many customers got the right desk both times? Exactly one. With two right out of four the answer could be one or zero. You need the case IDs to know.

Our little help desk has 64 invented customers. Each writes twice about one problem. Each message arrives alone. A follow-up can use quite different words. The router sees only the message. You keep the customer ID so you can find the pairs later.

Give each desk nine customers for training, three for validation and four for test. That gives you 72 training messages. If you split by message, a customer can explain the problem in training and ask about it again on the test. Keep the pairs together.

<a id="one-head-four-ways-to-read"></a>
## One head, four ways to read

The cheapest rule sends everyone to the most common desk. All four are tied here, so the alphabetical tie break sends everyone to access. Try drawing its confusion table before running anything.

For the next four methods, take a message and turn it into a row of numbers. Fit **logistic regression** on those rows. The head learns how much each number should count toward each desk. We use the same regularization setting for all four. The numbers it gets are quite different.

- **TF-IDF** counts words and gives more weight to unusual ones. Learn the vocabulary on training messages alone.
- **ModernBERT-base** can read in both directions. Average the final vectors over the real positions, skipping padding. [U33](#source-u33)
- **Qwen3-0.6B** reads from left to right. Take the last real position. It can see the whole message. [L03](#source-l03)
- **LFM2-350M** mixes short convolutions and attention. Take the last real position here too. [L55](#source-l55)

Leave all three pretrained models frozen. Scale each feature row to unit length when it is nonzero. We are comparing four recipes. They differ in vocabulary, training history, size and how we read out the answer. You cannot pick one of those differences and credit it with a win.

<a id="the-price-of-replacing-words"></a>
## The price of replacing words

We scored each desk by F1, twice the number of correct calls divided by the number sent there plus the number that belonged there. **Macro F1** averages the four scores equally. See {{ch:evaluation}} for the trade between precision and recall.

Our rule was to keep TF-IDF unless a pretrained method beat it by at least 0.05 in macro F1 and caught at least half the messages for every desk. Pick the highest qualifying validation score. Ask that one challenger to clear the same two bars on test. The margin is a teaching choice. For your service, price a misrouted request and a second of waiting before you set yours.

| Recipe | Validation F1 | Test F1 | Median time per message | Peak process memory |
|---|---:|---:|---:|---:|
| Training prior | {{m:routing-comparison:majority_dev}} | {{m:routing-comparison:majority_test}} | {{m:routing-comparison:majority_ms}} | {{m:routing-comparison:majority_rss}} |
| TF-IDF | {{m:routing-comparison:tfidf_dev}} | {{m:routing-comparison:tfidf_test}} | {{m:routing-comparison:tfidf_ms}} | {{m:routing-comparison:tfidf_rss}} |
| ModernBERT | {{m:routing-comparison:modernbert_dev}} | {{m:routing-comparison:modernbert_test}} | {{m:routing-comparison:modernbert_ms}} | {{m:routing-comparison:modernbert_rss}} |
| Qwen3 | {{m:routing-comparison:qwen_dev}} | {{m:routing-comparison:qwen_test}} | {{m:routing-comparison:qwen_ms}} | {{m:routing-comparison:qwen_rss}} |
| LFM2 | {{m:routing-comparison:lfm_dev}} | {{m:routing-comparison:lfm_test}} | {{m:routing-comparison:lfm_ms}} | {{m:routing-comparison:lfm_rss}} |

Each method ran in a fresh process on the same shared CPU. We timed one message at a time after a warm-up, including the work of turning text into numbers. Peak memory covers the whole process, including loading and fitting. LFM2 used the slower reference implementation of its convolution. Measure again on the machine that will handle your traffic.

LFM2 earned the test. Its lowest test recall was {{m:routing-comparison:lowest}}. Its gain was {{m:routing-comparison:gain}}. Round that gain to two decimal places before deciding and you will hire a model that missed our rule. Keep TF-IDF for now.

ModernBERT got the highest test F1. You have just discovered a promising challenger for a new trial. If you give it the job on this evidence, you have used the test to pick the winner. Collect new customers first.

<a id="count-the-pairs-yourself"></a>
## Count the pairs yourself

From the book download, run this with Python alone.

```bash
python examples/model-selection/recheck.py
```

Open `predictions.csv` beside the script. Find `c13-first`, the bus fare request, and then `c13-followup`. The second message asks “How can I get my fare back for a canceled route?” Now two of the fitted heads send it to refunds. Neither helped on the first attempt.

{{receipt:routing-comparison}}

TF-IDF got {{m:routing-comparison:tfidf_hits}} individual messages right. Now look at the number of customers it helped both times. If a transfer to another desk costs the customer an afternoon, you might choose the pair score as your primary metric next time. Changing it today would give you a different question after you already knew the answers.

<a id="refit-the-routing-heads"></a>
## Fit the heads yourself

The [project repository](https://github.com/MrScripty/training-your-own-models-companion) holds the training scripts, model revisions, per-case probabilities and experiment protocol. Use revision `b444bff`. From its root, start with the saved results.

```bash
cd projects/model-selection
python3 -m unittest
python3 replay.py
```

For a fresh Linux CPU run, use a separate Python 3.14 environment. Read the model terms linked in the project first. Allow about 3 GB for the three checkpoint downloads. Begin with validation.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-features.txt
python prepare.py runs/split
for method in majority tfidf modernbert qwen lfm
do
  python fit.py runs/split "$method" runs/dev
done
python evaluate.py runs/split runs/dev
```

The project README gives the separate final commands. This is a reproduction. For your own study, reserve fresh cases. An optional [Tuldok project](#tools-tuldok) tracks the split and the two classical validation runs.

Follow a second attempt, including an approach with no fitted weights, in {{ch:workshop-routing}}.

<a id="routing-choice-exercises"></a>
## Try it

1. Predict the training prior’s macro F1 with four equally common desks. Work out the F1 of the only desk it ever chooses, then check the table.
2. Suppose the minimum gain had been 0.04 from the start. Would the decision change? Check both gates. Explain why editing the threshold now would require new evidence.
3. You inspect two photographs of each weld. A weld passes only when both views pass. Predict how reporting accuracy by photograph could hide trouble. Design a split and a score for the inspection line.

<a id="routing-choice-checkpoint"></a>
## Checkpoint

You can name the model that earned a trial, the one you kept and the one you would try next. You can explain why all three answers can differ.
