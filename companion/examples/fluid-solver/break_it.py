"""Put things in the box until one gain per pattern is no longer enough, then make use of the wreck.

    python examples/fluid-solver/break_it.py --output runs/break
"""
import argparse

import torch

import box
from modal_pressure import fit_gains, predict
from receipt import Run, metric


def scenes(n):
    """Weight per cell: 1 is ordinary fluid, 0 is solid, 0.01 is a fluid 100 times as dense."""
    empty = torch.ones(n, n, n)
    block = empty.clone()
    a, b = n // 4, n // 2
    block[a:b, a:b, a:b + n // 4] = 0
    layer = empty.clone()
    layer[: n // 2] = 0.01
    return {"empty": ("Empty box", empty), "block": ("Solid block inside", block), "layer": ("Lower half 100 times denser", layer)}


def share(x):
    return f"{100 * x:.1f}%" if x > 1e-4 else f"{x:.0e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--examples", type=int, default=24)
    parser.add_argument("--more", type=int, default=96, help="examples in the second fit: would more data help?")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    folder = box.new_folder(args.output)
    torch.set_num_threads(args.threads)
    run, n, basis, metrics = Run([args.seed]), args.cells, box.cosines(args.cells), []

    for key, (label, weight) in scenes(n).items():
        rng = torch.Generator().manual_seed(args.seed)
        faces, fluid = box.faces_from_fluid(weight), (weight > 0).double()
        train_b = box.noise_sources(args.more, n, rng, fluid)
        train_p = box.level(box.conjugate_gradients(train_b, faces)[0], fluid)
        test_b = box.noise_sources(8, n, torch.Generator().manual_seed(args.seed + 1000), fluid)
        truth = box.level(box.conjugate_gradients(test_b, faces, 1e-12)[0], fluid)
        print(f"\n{label}")
        row = {}
        for name, gains in (("formula for an empty box", box.formula(n)),
                            (f"gains fitted on {args.examples} examples of this scene", fit_gains(train_b[:args.examples], train_p[:args.examples], basis)),
                            (f"gains fitted on {args.more} examples of this scene", fit_gains(train_b, train_p, basis))):
            p = box.level(predict(test_b, gains, basis), fluid)
            row[name] = (box.relative(p, truth), box.leftover(p, test_b, faces))
            print(f"  {name:45} pressure error {row[name][0]:.1e}   leftover source {row[name][1]:.1e}")
        (_, first, second) = row.values()

        def help_with(gains):
            return lambda r: box.level(predict(r, gains, basis), fluid)

        plain = box.conjugate_gradients(test_b, faces, 1e-6)[1]
        helped, steps = box.conjugate_gradients(test_b, faces, 1e-6, help_with(box.formula(n)))
        checked = box.relative(box.level(helped, fluid), truth)
        print(f"  conjugate gradients to 1e-6: {plain} rounds alone, {steps} with the empty-box formula helping"
              f" (error {checked:.1e})")
        metrics += [metric(f"{key}_fit", f"{label}: pressure error, gains fitted to this scene", share(first[0]), "new noise"),
                    metric(f"{key}_left", f"{label}: leftover source, 1 is all of it", f"{first[1]:.2g}", "new noise"),
                    metric(f"{key}_more", f"{label}: pressure error with four times the data" if args.more == 4 * args.examples else f"{label}: pressure error, {args.more} examples",
                           share(second[0]), "new noise", detail=key == "empty"),
                    metric(f"{key}_cg", f"{label}: conjugate gradient rounds", plain, "new noise"),
                    metric(f"{key}_cg_helped", f"{label}: rounds with the empty-box formula helping", steps, "new noise")]
    print("\nWrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
