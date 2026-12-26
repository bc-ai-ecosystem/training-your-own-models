# Width at fixed exposure

Keep tiny-transformer and shared beside this folder. Run `python widths.py --out widths`. Inspect widths/curve.json and widths/receipt.json. Expect wider models to fit the repeated training strings better while losing ground on fresh strings. Each printed row gives training loss, validation loss, target bytes per second and parameter count per seed.
