<a id="earn-the-suggestion"></a>
# When should the desk stay blank?

A customer asks for a refund and a password reset in the same breath. Your router can name a desk. Should it?

> **Principle.** Give a system permission to ask for help, then count how often it does useful work on its own.
>
> **Use it when** a person can take over. **It misleads when** the review queue costs more than anyone budgeted for.

<a id="three-denominators"></a>
## Three questions about one inbox

Suppose ten messages arrive. A router suggests four desks. Three suggestions are right. The fourth sends a job application to delivery. It covers four tenths of the mail. Three quarters of its suggestions are correct. It also guessed once when the only acceptable action was review. Raising its cutoff until it says nothing fixes that last number quite cheaply.

Reopen the failed release decision in {{ch:model-selection}} with a smaller job. Show one suggestion to a person or leave the desk blank. Never forward mail automatically. In each panel, 24 messages have one desk and 12 need review. Demand a suggestion for at least a third of all messages, at least 80% correct among suggestions and no suggestions on review-only mail.

<a id="study-the-wrong-inbox"></a>
## Study the wrong inbox

```sh
python examples/workshops/walk.py routing --pause
```

Keep the original 72 training messages. The word classifier scores each desk. Round 1 suggests the leading desk at a score of 0.60 or higher if it recognizes any words. “What time does the shop close tonight?” went to delivery.

| Validation change | Correct suggestions | All suggestions | Unsafe guesses |
|---|---|---|---|
| Original | {{m:workshop-routing:v1_correct}} | {{m:workshop-routing:v1_suggested}} | {{m:workshop-routing:v1_unsafe}} |
| Raise cutoff to 0.80 | {{m:workshop-routing:v2_correct}} | {{m:workshop-routing:v2_suggested}} | {{m:workshop-routing:v2_unsafe}} |
| Train a review class | {{m:workshop-routing:v3_correct}} | {{m:workshop-routing:v3_suggested}} | {{m:workshop-routing:v3_unsafe}} |
| Add a check for “and” to round 3 | {{m:workshop-routing:v7_correct}} | {{m:workshop-routing:v7_suggested}} | {{m:workshop-routing:v7_unsafe}} |
| Use only a desk vocabulary | {{m:workshop-routing:v9_correct}} | {{m:workshop-routing:v9_suggested}} | {{m:workshop-routing:v9_unsafe}} |
| Require agreement at 0.40 | {{m:workshop-routing:v11_correct}} | {{m:workshop-routing:v11_suggested}} | {{m:workshop-routing:v11_unsafe}} |
| Desk vocabulary with hiring check | {{m:workshop-routing:v12_correct}} | {{m:workshop-routing:v12_suggested}} | {{m:workshop-routing:v12_unsafe}} |

For the review class we added examples of mail that should stay with a person. Removing common words instead made a newsletter request look like account access. Spelling fragments and a minimum gap between the two highest scores still left unsafe guesses. The word “and” caught a mixed request. Combining that check with common-word removal brought the newsletter error back.

<a id="courier-or-applicant"></a>
## Courier or applicant?

Round 9 names a desk only when its small list of phrases points to exactly one. “Can a courier apply for work here?” contains a delivery word. Try requiring the classifier to agree. At 0.60 the system suggested only {{m:workshop-routing:v10_suggested}} desks. Lowering the cutoff recovered some coverage. We could also check for hiring language before looking up a desk. Round 12 did that. The classifier still runs for the experiment log. The rule works by itself.

```sh
python examples/workshops/suggest.py "My parcel never arrived."
python examples/workshops/suggest.py "My password won't work."
python examples/workshops/walk.py routing --final-test
```

{{receipt:workshop-routing}}

The second example gives away the cost. “Work” also appears in perfectly ordinary complaints. A person still has to read those. The invented inbox has one author's vocabulary. Try a shadow trial in which staff record their own decision before seeing the suggestion. Keep the original release decision in force meanwhile.

<a id="desk-try"></a>
## Try it

1. Predict what happens if the system answers only one message correctly out of ten and declines the rest. Grade all three conditions.
2. Predict the desk for “My password and login are broken.” Run the rule. Explain how it differs from blocking “and”.
3. A photo sorter sends unclear labels to a curator. Predict how a higher cutoff affects the curator. Name a count you would ask the curator to record.

<a id="desk-check"></a>
## Checkpoint

You can report coverage, correctness among suggestions and guesses that should never have been made. You can keep a simpler candidate when a trained one adds work.
