<a id="design-your-first-independent-model"></a>
# Design your first independent model

A print shop would like to tell people how long to wait. You can beat the estimate on the sign. Can you take the sign down?

> **Principle.** Decide in advance what would make you keep the old method.
>
> **Use it when** you can compare two ways of doing the same job. **It misleads when** you set the limits after you see who wins.

<a id="choose-a-job-small-enough-to-verify"></a>
<a id="write-the-prediction-contract"></a>
## Write the order slip

Use the [four gates](#four-gates) from {{ch:task-design}}. Here is my whole prediction contract.

| Question | Print shop |
|---|---|
| When? | Just before an idle printer starts a single order |
| What do I know? | An integer page count from 1 through 20 |
| What do I owe? | Estimated minutes to completion, before rounding |
| Which answer teaches me? | Elapsed minutes from start to finish |
| Who uses it? | The clerk gives an estimate. Missing counts, queues and larger jobs go back to the clerk. |

<a id="build-a-baseline-and-a-small-evaluation-set"></a>
## Set the price of a mistake

The sign says two minutes plus one per page. A three-page job takes six minutes. The sign said five, so charge it one minute of absolute error. An estimate of seven would cost the same.

Average those charges. To replace the sign I want at least 0.2 minute less error per job. People with at most five pages often wait at the counter. Their average error may rise by at most a quarter minute. Write both limits down before running anything.

<a id="select-the-smallest-useful-intervention"></a>
<a id="use-four-gates"></a>
## Walk one order through the gates

```bash
cd examples/independent-project
python queue_time.py --out jobs
```

**Data.** The script makes 200 training orders and 200 validation orders with separate random streams. The shop follows the sign with a random minute either way or no change. Above 15 pages somebody has to fetch another tray. That adds ten minutes. Check a 16-page slip by hand. It should take 27, 28 or 29 minutes. Page counts may repeat because each order gets a fresh draw. If you had several scans of one slip, keep them together.

**Correctness.** Fit one straight line by least squares. This chooses a starting time and a time per page to minimize the sum of squared errors. The script first checks that one page in three minutes and two in four recover the sign exactly. It then fits the orders, writes the two numbers to `line.json`, reloads them and compares every validation prediction. There is no optimizer to resume. You can refit from the seed.

**Feasibility.** My toy budget is one second to fit on CPU, one megabyte of traced Python allocations and a kilobyte for the two numbers. Compare those limits with the receipt. Tracing begins after imports. This would be a poor way to size the whole process for a small device.

**Quality.** Use the reloaded line. Score both methods on the very same slips.

{{receipt:print-times}}

The overall saving clears the first limit. For short orders the allowed error was {{m:print-times:ruleshort}} plus a quarter minute. The line costs {{m:print-times:lineshort}}. Leave the sign up. We stopped on validation, so there is no final test score.

<a id="plan-the-next-experiment-from-errors"></a>
## Find the next experiment

Draw the sign on graph paper. Just after page 15 the actual times jump up ten squares. A straight line can tilt to meet those late orders only by moving its estimates elsewhere. Try adding the tray charge to the sign. In this shop you can read the generator. In yours, ask the clerk what happens on page 16.

<a id="a-final-handoff-to-yourself"></a>
## Leave yourself a decision

Keep the order policy, generator seeds, saved line and receipt together. Label the line “rejected for short orders, simulated idle printer only.” If a revised rule passes validation, freeze it and collect fresh orders for one final comparison before changing the sign.

For your project, replace each cell of the order slip, name the group least able to afford a mistake and write down what you will keep if the model loses. A blank cell is a good place to spend tomorrow morning.

<a id="independent-try"></a>
## Try it

1. Predict the decision if you remove only the short-order limit. Check the subtraction.
2. A photo sorter saves a minute per album on average and doubles missed portraits. Predict what adding a limit of no extra missed portraits does.

<a id="independent-checkpoint"></a>
## Checkpoint

You can hand somebody the old method, the candidate and a rule that lets them reach the same decision without you in the room.
