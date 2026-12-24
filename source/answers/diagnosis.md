### Find the first wrong boundary

**A different optimizer.** The score recovers, almost to the healthy level. AdamW divides each step by the recent size of the gradient, so a gradient that is 64 times too large makes nearly the same step. The test still rings, because it looks at the loss and not at the result. The fault has not gone. It is hidden, and it will come back when you clip gradients at a fixed size, change the batch size, or compare your loss with somebody else's.

**Two faults.** The leaked column enters when the file is read, the missing scaling when the model is used, so the chain finds the column first. If you repair only that, the reported score drops from perfect to believable, and the score in use stays poor. That looks like a step backwards. It is progress, because the reported score is now true.

**The X-rays.** The input: a hospital's own markings or scanner type may give the answer away, so cover the corners of the picture or predict the hospital from it and see whether that works. The labels: hospitals may define the illness differently, so have one doctor label a sample from both. The preparation: another scanner may store brightness differently, so compare the numbers that reach the model. The split belongs on the list too, if patients rather than hospitals were held out.

**Your own model.** The two predictions should match within rounding. If nothing warned you after you changed a setting, store the preparation settings beside the weights and have the loading code compare them.
