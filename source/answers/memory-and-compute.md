### The real memory and compute budget

**1. Two batches.** The state is 250 million × 16 bytes = 4 GB. At the start of the backward pass there are 3 GB of weights and Adam state plus the activations. With 0.5 GB of activations that is 3.5 GB, less than the 4 GB at the optimizer step, so the step is the peak. With 6 GB it is 9 GB, and the start of the backward pass is the peak.

**2. Batch 2, context 512.** Compare saved activations with the gradients that replace them. The worksheet predicts 0.545 GiB or 0.385 GiB with recomputation. The measured proxy has the same number of positions but shape 1 × 1,024. Memory fell from {{m:memory-prediction:b1_t1024}} to {{m:memory-prediction:b1_t1024_recompute}} while time rose from {{m:memory-prediction:b1_t1024_ms}} to {{m:memory-prediction:b1_t1024_recompute_ms}}. That trade can be worthwhile if memory limits the batch. Measure 2 × 512 before assuming the same saving.

**3. Larger images.** 224 / 16 = 14, so 196 positions; 448 / 16 = 28, so 784. The state does not change (apart from a position table, if the model has one). Activations grow 4 times. Attention scores, if they are stored, grow 16 times.

**4. Compiling.** Break-even is 90 / 0.015 = 6,000 updates. For 2,000 updates you lose a minute: 30 seconds saved for 90 spent. With five restarts you pay up to five times. Debug without it, then switch it on for the long run, if the long run is long enough.
