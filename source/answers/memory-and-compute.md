### The real memory and compute budget

**1. Two batches.** The state is 250 million × 16 bytes = 4 GB. At the start of the backward pass there are 3 GB of weights and Adam state plus the activations. With 0.5 GB of activations that is 3.5 GB, less than the 4 GB at the optimizer step, so the step is the peak. With 6 GB it is 9 GB, and the start of the backward pass is the peak.

**2. Batch 2, context 512.** That is 1,024 positions, the same as batch 1 with context 1,024, so expect the same numbers as that row of the receipt. Checkpointing is hardly worth it here: the activations are smaller than the stored state, and the state does not shrink. You pay for an extra forward pass and get back little. At batch 16 with context 1,024 the same switch removes almost three quarters of the peak.

**3. Larger images.** 224 / 16 = 14, so 196 positions; 448 / 16 = 28, so 784. The state does not change (apart from a position table, if the model has one). Activations grow 4 times. Attention scores, if they are stored, grow 16 times.

**4. Compiling.** Break-even is 90 / 0.015 = 6,000 updates. For 2,000 updates you lose a minute: 30 seconds saved for 90 spent. With five restarts you pay up to five times. Debug without it, then switch it on for the long run, if the long run is long enough.
