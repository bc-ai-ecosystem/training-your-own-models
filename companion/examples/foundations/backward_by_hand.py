"""One forward pass, one backward pass and one update, small enough to check with a pencil.

    python examples/foundations/backward_by_hand.py
    python examples/foundations/backward_by_hand.py --x -2

The network is x -> a = w1*x -> h = relu(a) -> y = w2*h, and the loss is (y - target)^2.
Standard library only. If PyTorch is installed, its answer is printed beside ours.
"""
import argparse


def forward(w1, w2, x, target):
    a = w1 * x
    h = max(a, 0.0)
    y = w2 * h
    return a, h, y, (y - target) ** 2


def backward(w1, w2, x, target):
    """Walk back from the loss. Each line multiplies the slope so far by one local slope."""
    a, h, y, _ = forward(w1, w2, x, target)
    d_y = 2 * (y - target)            # how the loss moves with y
    d_w2 = d_y * h                    # y = w2*h, so y moves by h per unit of w2
    d_h = d_y * w2                    # and by w2 per unit of h
    d_a = d_h * (1.0 if a > 0 else 0.0)  # relu passes the slope on, or stops it
    d_w1 = d_a * x                    # a = w1*x
    return {"y": d_y, "w2": d_w2, "h": d_h, "a": d_a, "w1": d_w1}


def finite_difference(w1, w2, x, target, nudge=0.001):
    """Measure the slopes without any calculus: move one weight each way and look."""
    loss = lambda p, q: forward(p, q, x, target)[3]
    return {"w1": (loss(w1 + nudge, w2) - loss(w1 - nudge, w2)) / (2 * nudge),
            "w2": (loss(w1, w2 + nudge) - loss(w1, w2 - nudge)) / (2 * nudge)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--w1", type=float, default=0.5)
    p.add_argument("--w2", type=float, default=3.0)
    p.add_argument("--x", type=float, default=2.0)
    p.add_argument("--target", type=float, default=1.0)
    p.add_argument("--learning-rate", type=float, default=0.01)
    args = p.parse_args()
    w1, w2, x, target = args.w1, args.w2, args.x, args.target

    a, h, y, loss = forward(w1, w2, x, target)
    print(f"forward   a = {a:g}   h = {h:g}   y = {y:g}   loss = {loss:g}")
    slopes = backward(w1, w2, x, target)
    print("backward  " + "   ".join(f"dloss/d{name} = {value + 0.0:g}" for name, value in slopes.items()))
    measured = finite_difference(w1, w2, x, target)
    print(f"measured  dloss/dw1 = {measured['w1']:.6g}   dloss/dw2 = {measured['w2']:.6g}   (nudging each weight by 0.001)")

    try:
        import torch
    except ImportError:
        print("autograd  (install PyTorch to compare)")
    else:
        t1, t2 = (torch.tensor(v, requires_grad=True) for v in (w1, w2))
        ((t2 * torch.relu(t1 * x) - target) ** 2).backward()
        print(f"autograd  dloss/dw1 = {t1.grad:g}   dloss/dw2 = {t2.grad:g}")

    w1, w2 = w1 - args.learning_rate * slopes["w1"], w2 - args.learning_rate * slopes["w2"]
    _, _, y, new_loss = forward(w1, w2, x, target)
    print(f"update    w1 = {w1:g}   w2 = {w2:g}   y = {y:g}   loss = {new_loss:g}  (was {loss:g})")


if __name__ == "__main__":
    main()
