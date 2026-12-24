### Control what a sequence model learns from

**1. Three microbatches.** Average of the means: (4 + 4 + 1) / 3 = 3.0. Average over tokens: (40 + 40 + 980) / 1,000 = 1.06. The first looks alarming because two tiny batches make up two thirds of it. The second describes the thousand tokens you trained on. If those 20 tokens are the ones you care about, give them more weight on purpose and say so.

**2. The document in front.** All three numbers are zero, or rounding error. With a causal mask, nothing that comes later can change earlier scores, and the first document's positions start at 0 anyway. Packing harms only the documents that have something in front of them, which is why a test on the first one proves nothing.

**3. Machines.** One machine's continuous record is a document; never let the window run from one machine into the next. The graded target is "failure in the next hour" at each minute where that hour is known, so the last hour of every record is not graded. The repair mark leaks if it is entered with the time of the fault but typed in later. So does any average or smoothing that uses minutes after the present one.

**4. Dividing by positions.** For one update, every gradient is scaled by the same factor, graded / positions. But the factor changes from update to update with the amount of padding and prompt, so the size of your updates now depends on something unrelated to learning. AdamW hides part of this, because it rescales gradients, but its running averages still mix updates of different sizes, and gradient clipping acts at a fixed size. Your logged loss also becomes too low, by a different amount each time.
