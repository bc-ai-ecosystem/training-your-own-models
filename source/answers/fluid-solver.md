### Project: train a 3D fluid pressure solver

**Too few examples.** One is enough. A single random source contains all 4,095 patterns, and one solved box gives 4,095 pairs of source and pressure amounts, one pair for each gain. With clean labels one pair fixes a slope. The gains come out slightly less exact, off by up to 3 parts in a billion where 24 examples give half a part. The labels here are exact to about ten digits. With noisy labels the faintest patterns would suffer first, and more examples would earn their keep.

**A deeper network.** No. Eight layers see eight cells in each direction, and the far corner is thirteen away from the nearest pushed cell, so it would take thirteen layers. In our run the training loss fell from about 0.23 to 0.03, which looks like a triumph. The error on smooth sources stayed at 0.60. The bigger network had mostly fitted its 24 training examples. It also still invented a pressure when nothing was pushed.

**A ceiling.** 1 / (1 − 0.828) is about {{m:october-fluid-solver:ceiling_sgs8}}. The measured {{m:october-fluid-solver:speedup_parallel_sgs}} is close to it, so a better pressure model could have added almost nothing. The remaining time is in moving the speeds and the dye.

**Not a fluid.** An amount due is defined by a rule: net amount, minus discount, plus tax, rounded in a prescribed way. Compare the network with that rule, case by case. If they agree, the network has learned the rule, and the rule is what you should run: it is exact, it can be explained to a customer, and it does not drift when the tax rate changes to a value the network never saw. Look closely at the cases where they disagree. Those may be special agreements or mistakes, and they are the only part worth learning from.
