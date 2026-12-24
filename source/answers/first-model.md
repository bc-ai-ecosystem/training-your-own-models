### Train your first model before learning the whole field

**Fifty steps or a small rate.** The 50-step run is slightly ahead, at {{m:first-model:val_loss_50}} against {{m:first-model:val_loss_slow}}. A small step for a long time and a large step for a short time cover similar ground: 50 × 0.5 is 25, and 400 × 0.05 is 20. For a loss shaped like a single bowl, that product is a fair guide to how far a run has got.

**Swapped inputs.** The numbers arrive in the wrong slots, so each is multiplied by the other's weight and the answer flips to class 0. Nothing complains. The `features` list in `model.json` records the order the model was trained with. It is documentation here; in {{ch:sensor-project}} a saved pipeline carries it.

**Noisy training labels.** The training loss rises most, because the flipped labels cannot be fitted by a line and each one is charged for. Validation loss also rises: the model learns to be less sure, since being sure was punished. Validation accuracy moves least, because random flips on both sides cancel and leave the line in roughly the same place. If your flips are not random, for example if only class 1 labels are damaged, the line moves too.

**Urgent messages.** "More exclamation marks and fewer words means more urgent" is a weighted sum, so this model can learn it. "Urgent when the message is very short or very long, but not in between" is not: a weight on word count can only push one way. Adding a third input, the distance from a typical length, would make the second rule easy. That is the idea {{ch:parameters-and-networks}} starts from.
