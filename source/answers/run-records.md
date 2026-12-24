### Leave evidence you can check later

**One character.** The hash changes completely when a character changes, and not at all when the file is renamed. That is the right way round. The content decides what a model learns, and the name is only what somebody typed.

**Saving the step.** The run now stops at 400 updates like the others, so its advantage disappears, and its loss lands near theirs. It still ends with different weights, because the optimizer started without its memory and the examples came in another order.

**Your published result.** The missing file is nearly always the predictions, one row per case. They are small. Save them every time.

**The downloaded script.** Look for `push_to_hub`, `report_to`, `trust_remote_code`, `wandb`, `git clone`, `pip install`, `exist_ok=True` and paths outside the output folder. Finding one is not proof of bad intent. It is something to decide about before running instead of discovering afterwards.
