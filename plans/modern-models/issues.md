# Open decisions for the comparison projects

| Decision | When to resolve | Evidence needed |
|---|---|---|
| M1 dataset resolved | Synthetic teaching comparison only | 64 invented customers, two messages each. Grouped split, provenance and class counts in the companion at `b444bff`. A real deployment still needs new data. |
| Second generator resolved | Study at `dd75ead` | Pinned SD-Turbo with TAESD and Z-Image-Turbo with component offload. Compare native sampling only. |
| Optional tools resolved for narrow paths | Tuldok `c0a1245`, Pumas `1a9055d` in the companion | Managed CPU rebuild and dependency invalidation, plus direct versus private embedding endpoint. Other projects have definition checks only. |
| Publishing still pending | Separate authorization | Make the companion commit available before publishing references to it. Neither expansion branch is approved for merge. |

Return to the [expansion plan](plan.md).
