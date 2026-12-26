"""Estimate training memory by counting numbers. A worksheet: it does not promise a fit.

    python examples/shared/memory_budget.py --parameters 1000000000
    python examples/shared/memory_budget.py --parameters 25859072 --batch 8 --context 1024 --width 512 --layers 8 --vocab 256

The first form counts what is stored for every parameter. The second adds the activations
of a plain transformer like examples/tiny-transformer. Standard library only.
"""
import argparse

GB, GIB = 1e9, 2**30
SAVED_PER_BLOCK = 16   # numbers kept for backward, per position, per unit of width, per block


def state_bytes(parameters, weight=4, gradient=4, optimizer=8, master=0):
    """Everything stored once per parameter. AdamW keeps two numbers, so optimizer = 2 x 4 bytes."""
    return {"weights": parameters * weight, "gradients": parameters * gradient,
            "optimizer": parameters * optimizer, "master copy": parameters * master}


def activation_bytes(batch, context, width, layers, vocab, value_bytes=4, recompute=False):
    """What one forward pass keeps for backward.

    Per block, in units of batch x context x width: the inputs of two normalizations (2) and of
    the layers after them (2), queries, keys and values (3), attention output (1), and the
    feed-forward network's two inner activations, each four times wider (8). Total 16.
    With recompute, only each block's input is kept, plus one full block while it is redone.
    """
    kept_blocks = layers + SAVED_PER_BLOCK if recompute else layers * SAVED_PER_BLOCK
    positions = batch * context
    return value_bytes * positions * (width * (kept_blocks + 2) + 2 * vocab)


def peak_bytes(state, activations):
    """Planning estimate only. Live gradients and saved tensors can overlap between endpoints.

    Start of backward: activations are at their largest and gradients do not exist yet (they were
    set to None). Optimizer step: gradients are complete and the activations are gone.
    """
    total = sum(state.values())
    return max(total - state["gradients"] + activations, total)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parameters", type=int, required=True, help="trainable parameters")
    p.add_argument("--frozen", type=int, default=0, help="parameters that are stored but not trained")
    p.add_argument("--weight-bytes", type=float, default=4)
    p.add_argument("--gradient-bytes", type=float, default=4)
    p.add_argument("--optimizer-bytes", type=float, default=8)
    p.add_argument("--master-bytes", type=float, default=0)
    for name in ["batch", "context", "width", "layers", "vocab"]:
        p.add_argument(f"--{name}", type=int, default=0)
    p.add_argument("--recompute", action="store_true", help="activation checkpointing on every block")
    a = p.parse_args()
    if min(v for v in vars(a).values() if not isinstance(v, bool)) < 0:
        p.error("values must not be negative")
    state = state_bytes(a.parameters, a.weight_bytes, a.gradient_bytes, a.optimizer_bytes, a.master_bytes)
    state["frozen weights"] = a.frozen * a.weight_bytes
    for name, size in state.items():
        print(f"{name:<28}{size / GB:9.3f} GB  {size / GIB:9.3f} GiB")
    print(f"{'stored for the whole run':<28}{sum(state.values()) / GB:9.3f} GB  {sum(state.values()) / GIB:9.3f} GiB")
    if a.batch:
        kept = activation_bytes(a.batch, a.context, a.width, a.layers, a.vocab, recompute=a.recompute)
        peak = peak_bytes(state, kept)
        print(f"{'activations, FP32':<28}{kept / GB:9.3f} GB  {kept / GIB:9.3f} GiB")
        print(f"{'peak during one update':<28}{peak / GB:9.3f} GB  {peak / GIB:9.3f} GiB")
    print("Not counted: temporary buffers, the allocator's reserve, the CUDA context, other programs.")


if __name__ == "__main__":
    main()
