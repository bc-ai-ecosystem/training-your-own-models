<a id="keep-the-first-form"></a>
# Can one adapter keep two jobs?

A clerk writes good work orders. Now you want the same clerk to authorize returns. How will you know if the first job quietly got worse?

> **Principle.** Keep a live test of the skill that paid for the first model. Ask for it again after each training change.
>
> **Use it when** you add a job to a working model. **It misleads when** the old test exercises a different skill from the one people rely on.

<a id="a-corrected-mug"></a>
## A box of mugs

Take this request. “Item mug. Quantity initially 14, corrected to 4. Reason damaged.” Replace damaged goods and refund other returns. Use the last count. Write only the three fields in the order shown.

```json
{"item":"mug","units":4,"action":"replace"}
```

A return of 14 mugs looks just as tidy. A program that checks only whether the answer is readable JSON would accept it. Here we require exact text after trimming outside whitespace. That also charges a whole error for a stray space. Keep the actual replies.

<a id="try-less-practice"></a>
## How little practice?

Start with both Qwen3 adapters from {{ch:cross-family-adaptation}} [L02](#source-l02). Each has already had 72 updates. Prepare 96 practice returns. Half include a correction. One pass at six messages per update costs 16 updates. The first question is whether even that much practice is necessary.

```sh
python examples/workshops/walk.py language --pause
```

Each panel has 24 old requests with new job titles and 24 new returns. Require at least 22 old answers and 20 returns exactly right for each seed. Keep the shortest fit if several tie for best.

| Round | Extra updates | Old exact, seeds 7 and 19 | Returns exact |
|---|---|---|---|
| 1 | None | {{m:workshop-language:v1_old_7}}, {{m:workshop-language:v1_old_19}} | {{m:workshop-language:v1_new_7}}, {{m:workshop-language:v1_new_19}} |
| 2 | 16 | {{m:workshop-language:v2_old_7}}, {{m:workshop-language:v2_old_19}} | {{m:workshop-language:v2_new_7}}, {{m:workshop-language:v2_new_19}} |
| 3 | 48 | {{m:workshop-language:v3_old_7}}, {{m:workshop-language:v3_old_19}} | {{m:workshop-language:v3_new_7}}, {{m:workshop-language:v3_new_19}} |
| 4 | 4 | {{m:workshop-language:v4_old_7}}, {{m:workshop-language:v4_old_19}} | {{m:workshop-language:v4_new_7}}, {{m:workshop-language:v4_new_19}} |
| 6 | 16, high rate | {{m:workshop-language:v6_old_7}}, {{m:workshop-language:v6_old_19}} | {{m:workshop-language:v6_new_7}}, {{m:workshop-language:v6_new_19}} |

Half a pass also worked. With so many ties, we tried to break the old form on purpose. Round 6 raises the learning rate from 0.0002 to 0.001 for one pass. Open `old-validation-0`. Seed 7 leaves off the last period. Seed 19 tries to write the work order as JSON. Both lose a point. One change is a lot easier to fix.

Our twelve general checks ask for the first token of an answer. Round 6 still got {{m:workshop-language:v6_probes_7}} and {{m:workshop-language:v6_probes_19}} right. A comforting little dashboard could have stayed green through the whole affair.

<a id="when-to-rehearse"></a>
## When to rehearse

Return to the ordinary rate. One update produced {{m:workshop-language:v7_new_7}} and {{m:workshop-language:v7_new_19}} exact returns. Two produced {{m:workshop-language:v8_new_7}} and {{m:workshop-language:v8_new_19}}. Both seeds clear the return floor at two updates. Four had the best score at the lowest tested cost in updates. We skipped three. You cannot call four the minimum.

**Rehearsal** means mixing old practice into the new batches. Replacing two returns in each batch of six bought nothing at four steps. At the high rate, replacing half brought old answers back to {{m:workshop-language:v10_old_7}} and {{m:workshop-language:v10_old_19}}. One seed now got only {{m:workshop-language:v10_new_7}} returns right. An intermediate rate worked without rehearsal. Equal batches need not contain equal numbers of tokens.

Freeze the simple four-update recipe with no rehearsal. Open the other job titles and return batches.

```sh
python examples/workshops/walk.py language --final-test
```

{{receipt:workshop-language}}

The adapter learned this narrow template quickly. We have no evidence about a customer explaining a partial return in three emails. Before adding another form, keep examples of both current jobs.

<a id="two-jobs-try"></a>
## Try it

1. Predict how the two answers to `old-validation-0` score if you forgive one missing final period. Inspect round 6.
2. Predict whether three steps will tie four. Specify the cases you can use now that you have seen the test.
3. A bird classifier learns new species. Predict a failure that could hide behind excellent new-species accuracy. Choose a rehearsal batch of six.

<a id="two-jobs-check"></a>
## Checkpoint

You can separate a formatting loss from a lost skill and defend the number of extra updates you chose.
