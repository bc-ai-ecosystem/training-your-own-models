"""The attempt that failed: a small convolutional network that only sees nearby cells.

    python examples/fluid-solver/local_network.py --output runs/local
"""
import argparse
import json
import time

import torch
from torch import nn

import box
from receipt import Run, metric


def make_network(layers, width=16):
    """`layers` convolutions of 3x3x3 cells. One output cell can see `layers` cells away, no further."""
    parts, inside = [], 1
    for _ in range(layers - 1):
        parts += [nn.Conv3d(inside, width, 3, padding=1), nn.Tanh()]
        inside = width
    return nn.Sequential(*parts, nn.Conv3d(inside, 1, 3, padding=1)).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--examples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    folder = box.new_folder(args.output)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    run, n, faces = Run([args.seed]), args.cells, box.open_faces(args.cells)
    rng = torch.Generator().manual_seed(args.seed)
    b = box.noise_sources(args.examples, n, rng)
    p = box.level(box.conjugate_gradients(b, faces)[0])
    scale = p.square().mean().sqrt()
    x, y = b.float()[:, None], (p / scale).float()[:, None]

    def predict(source):
        with torch.no_grad():
            return network(source.float()[:, None])[:, 0].double() * scale

    network = make_network(args.layers)
    count = sum(q.numel() for q in network.parameters())
    optimizer = torch.optim.Adam(network.parameters(), 0.003)
    print(f"{count:,} parameters; each output cell sees {args.layers} cells in every direction, in a box {n} wide")
    curve, start = [], time.perf_counter()
    for update in range(1, args.updates + 1):
        pick = torch.randint(args.examples, (4,), generator=rng)
        loss = (network(x[pick]) - y[pick]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update == 1 or update % (args.updates // 20) == 0:
            curve.append([update, loss.item()])
            print(f"  update {update:4}  training loss {loss.item():.4f}  {time.perf_counter() - start:.0f} s")

    metrics = [metric("parameters", "Trained parameters", count), metric("loss_first", "Training loss, first update", curve[0][1], "train", digits=3),
               metric("loss_last", "Training loss, last update", curve[-1][1], "train", digits=3)]
    for name, label, make in (("noise", "new noise", box.noise_sources), ("blobs", "smooth blobs", box.blob_sources)):
        test = make(8, n, torch.Generator().manual_seed(args.seed + 1000))
        truth = box.level(box.conjugate_gradients(test, faces, 1e-12)[0])
        guess = box.level(predict(test))
        error, left = box.relative(guess, truth), box.leftover(guess, test, faces)
        print(f"  {label:13} pressure error {error:.2f}   leftover source {left:.2f}   (predicting nothing scores 1 and 1)")
        metrics += [metric(f"error_{name}", "Pressure error", error, label, digits=2), metric(f"left_{name}", "Leftover source", left, label, digits=2)]

    # A question with a known answer: push at one end of the box, and look at the other end.
    push = torch.zeros(1, n, n, n)
    push[0, 1, 1, 1], push[0, 2, 1, 1] = 1, -1
    far = (0, n - 1, n - 1, n - 1)
    true_far = box.conjugate_gradients(push, faces, 1e-12)[0]
    true_change = (true_far[far] - true_far[0, n - 1, 0, n - 1]).item()
    silence = predict(torch.zeros(1, n, n, n))
    seen = (predict(push) - silence)[far].item()
    print(f"  push at one end: the far corner's prediction changes by {seen} (the true pressure there changes, by {true_change:.1e} relative to its neighbour corner)")
    print(f"  no push at all: the network still predicts pressure of size {box.level(silence).square().mean().sqrt() / scale:.3f} of a normal field")
    metrics += [metric("far", "Change predicted at the far corner after a push at the near one", seen, digits=1),
                metric("far_true", "True change there, against another far corner", f"{true_change:.1e}", detail=True),
                metric("silence", "Pressure invented when nothing is pushed, share of a normal field", (box.level(silence).square().mean().sqrt() / scale).item(), digits=3)]
    (folder / "curve.json").write_text(json.dumps(curve))
    print("Wrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
