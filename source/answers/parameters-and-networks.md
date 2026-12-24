### Parameters, tensors, networks and learning

**A negative input.** With `x = -2`, `a = -1`, so `h = 0` and `y = 0`. The loss is 1 and its slope for `y` is -2. But `w2` gets -2 × `h` = 0, and `w1` gets nothing because the slope through ReLU is 0. This example cannot teach the network anything. Other examples in the batch with a positive `x` still can, since `a` would be positive for them. That is the difference between a unit that is off for one example and a dead one, which is off for all of them.

**A bias.** The slope for `b1` is 12. The table's running product at `a` is 12, and `a` moves by exactly 1 for each unit of `b1`. A bias always receives the slope at the place where it is added.

**Shapes.** `[16, 128]`, then `[16, 128, 64]`. The IDs are integers, because they are row numbers in a table and there is no row 12.5. The vectors are floating-point parameters, so training can move them by small amounts.

**Falls.** The change in height over the last half second, or the largest drop within a second, makes a fall stand out with one threshold. A network that sees one height at a time could never learn it: 1.2 metres may be a phone in a pocket or a phone on its way to the floor. The information is in the order of the readings, so the input must contain several of them.
