"""Keeping the total is not keeping the shape: dye on a ring, moved by averaging and by networks.

    python examples/dynamics/conserve.py --output runs/conserve
"""
import argparse
import statistics

import torch

import waves as w
from receipt import Run, metric

SPEED, LEVEL, RIPPLE = 0.25, 1.0, 0.3  # dye = LEVEL + RIPPLE * wave


def carry(dye, cells):
    """Move dye right by `cells` (0 to 1) the usual way: a weighted average of the two nearest cells."""
    return (1 - cells) * dye + cells * dye.roll(1, -1)


class DyeNet(w.Net):
    """keep="flux": the network only decides how much crosses each cell border. What leaves one
    cell enters the next, so the total cannot change, whatever the network says."""

    def __init__(self, keep, **options):
        super().__init__("change", **options)
        self.keep = keep

    def forward(self, wave, speed=None):
        out = self.scale * self.body(wave[:, None])[:, 0]
        return wave + (out.roll(1, -1) - out if self.keep == "flux" else out)


def train(model, updates, rng, penalty):
    optimizer = torch.optim.Adam(model.parameters(), 0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, 0.0001)
    for _ in range(updates):
        truth = w.waves(64, 1, SPEED, rng)
        guess = model(truth[:, 0])
        loss = (guess - truth[:, 1]).square().mean() / model.scale**2
        loss = loss + penalty * (guess - truth[:, 0]).mean(1).square().mean() / model.scale**2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    folder = w.new_folder(args.output)
    torch.set_num_threads(args.threads)
    run, metrics = Run(args.seeds), []

    pulse = torch.zeros(5, dtype=torch.float64)
    pulse[1] = 1
    print("One full cell, moved right by half a cell in total:")
    print("  two moves of a quarter:", carry(carry(pulse, 0.25), 0.25).tolist())
    print("  one move of a half:    ", carry(pulse, 0.5).tolist())

    print("\nThree full cells carried once round the ring of 32, back to where they started:")
    start = torch.zeros(w.CELLS, dtype=torch.float64)
    start[8:11] = 1
    for key, cells in (("quarter", 0.25), ("half", 0.5), ("whole", 1.0)):
        dye = start.clone()
        for _ in range(round(w.CELLS / cells)):
            dye = carry(dye, cells)
        print(f"  {round(w.CELLS / cells):3} moves of {cells:<4} cell: total {dye.sum():.12f}   highest cell {dye.max():.3f}")
        metrics += [metric(f"{key}_total", f"{round(w.CELLS / cells)} moves of {cells} cell: total dye, started at 3", dye.sum().item(), "exact arithmetic", digits=6),
                    metric(f"{key}_peak", f"{round(w.CELLS / cells)} moves of {cells} cell: highest cell, started at 1", dye.max().item(), "exact arithmetic", digits=2)]

    split, seed = ("test", 2000) if args.final_test else ("validation", 1000)
    truth = w.waves(200, args.steps, SPEED, torch.Generator().manual_seed(seed))
    print(f"\nNetworks on their own output ({split} waves), averaged over {len(args.seeds)} seeds:")
    print(f"{'':36}total off after 1 step, after {args.steps}     ripple error after {args.steps // 4}, after {args.steps}")
    for key, name, keep, penalty in (("plain", "No rule about the total", "none", 0.0), ("soft", "Penalty for changing the total", "none", 100.0),
                                     ("hard", "Moves dye between neighbours only", "flux", 0.0)):
        rows = []
        for s in args.seeds:
            torch.manual_seed(s)
            model = DyeNet(keep, scale=0.07)
            train(model, args.updates, torch.Generator().manual_seed(s), penalty)
            with torch.no_grad():
                free = w.roll(model, truth[:, 0], args.steps)
            drift = 100 * (RIPPLE * free.mean(2)).abs().mean(0) / LEVEL  # the true ripples always sum to zero
            score = w.scores(free, truth[:, 1:])
            rows.append([drift[0].item(), drift[-1].item(), score["error"][args.steps // 4 - 1].item(), score["error"][-1].item(), score["energy"][-1].item()])
        first, last, early, late, energy = [statistics.mean(column) for column in zip(*rows)]
        ends = ", ".join(f"{r[3]:.1f}" for r in rows)
        print(f"  {name:36}{first:.5f}%   {last:.5f}%          {early:.2f}   {late:.2f}   (seeds {ends})")
        metrics += [metric(f"{key}_first", f"{name}: total off after 1 step", first, split, "%", 3),
                    metric(f"{key}_last", f"{name}: total off after {args.steps} steps", last, split, "%", 3),
                    metric(f"{key}_early", f"{name}: ripple error after {args.steps // 4} steps", early, split, digits=2),
                    metric(f"{key}_late", f"{name}: ripple error after {args.steps} steps", late, split, digits=1),
                    metric(f"{key}_ends", f"{name}: ripple error after {args.steps} steps, each seed", ends, split, detail=True),
                    metric(f"{key}_energy", f"{name}: ripple energy after {args.steps} steps, share of the truth", energy, split, digits=1, detail=True)]
    print("\nWrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
