### How a sequence model becomes a prediction machine

**1. A query of zeros.** Every dot product is 0, so all three weights are 1/3 and the output is the plain average of the values: [2.667, 3.333]. A zero query has no preference. Attention then does nothing more than average what it can see.

**2. Five tokens.** There are five predictions: `the` → `red`; `the red` → `lamp`; `the red lamp` → `is`; `the red lamp is` → `on`; and all five → the full stop. If position 2 could read position 3, it would see `lamp` and only need to copy it. The training loss would fall. During generation `lamp` does not exist yet, so the skill the model learned is useless.

**3. Two tables.** 256 × 128 = 32,768 and 50,000 × 128 = 6,400,000. A hundred pages is a few hundred thousand characters. Most of the 50,000 rows would be fetched rarely or never, so they have few direct input examples. In our tied table, even a never-fetched row gets gradients through competition at the full softmax output. [U09](#source-u09) Bytes, or a small vocabulary built from your own text, suit so little data better.

**4. Temperatures.** A small linear layer turns each reading (or several channels at that hour) into a vector of width D. The head turns the last vector into one number, and the loss is squared or absolute error; or it predicts a range, if you need to know how sure it is. Positions, attention, the causal mask, blocks and residual connections stay. To fill a gap in an old recording, the later readings exist and are useful, so drop the causal mask. Hide the gap itself: the model must not read the values it has to fill in.
