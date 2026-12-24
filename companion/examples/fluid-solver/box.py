"""Pressure in a sealed box of cells: the equation, a classical solver, and the cosine patterns.

Fluid piles up in some cells (positive source) and runs short in others (negative source).
Pressure p must push it back: for every cell, the flow out through its faces equals its source.
    K p = b,  where (K p)[cell] = sum over neighbours of face * (p[cell] - p[neighbour])
`faces` holds one number per face between two cells: 1 for open fluid, 0 for a solid wall,
less than 1 for a heavy fluid that is hard to push. The outer walls have no faces at all.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
torch.set_default_dtype(torch.float64)  # pressure is checked to many digits


def open_faces(n):
    """A box of n x n x n cells full of one fluid: every inner face is 1."""
    return [torch.ones([n - 1 if a == axis else n for a in range(3)]) for axis in range(3)]


def faces_from_fluid(weight):
    """Faces from a per-cell weight: 1 fluid, 0 solid, between for heavy fluid (harmonic mean)."""
    faces = []
    for axis in range(3):
        n = weight.shape[axis]
        a, b = weight.narrow(axis, 0, n - 1), weight.narrow(axis, 1, n - 1)
        faces.append(2 * a * b / (a + b).clamp_min(1e-30))
    return faces


def apply_k(pressure, faces):
    """K p for a batch [count, n, n, n]."""
    out = torch.zeros_like(pressure)
    for axis, face in enumerate(faces, start=1):
        n = pressure.shape[axis]
        flow = face * (pressure.narrow(axis, 0, n - 1) - pressure.narrow(axis, 1, n - 1))
        out.narrow(axis, 0, n - 1).add_(flow)
        out.narrow(axis, 1, n - 1).sub_(flow)
    return out


def level(field, fluid=None):
    """Remove the average over the fluid. Adding a constant to a pressure pushes nothing."""
    if fluid is None:
        return field - field.mean((1, 2, 3), keepdim=True)
    mean = (field * fluid).sum((1, 2, 3), keepdim=True) / fluid.sum()
    return (field - mean) * fluid


def dot(a, b):
    return (a * b).sum((1, 2, 3), keepdim=True)


def conjugate_gradients(source, faces, tolerance=1e-10, precondition=None, limit=5000):
    """The classical iterative solver. Returns the pressure and the number of iterations.

    Stops when the leftover source ||b - K p|| is below tolerance * ||b|| for every example.
    """
    precondition = precondition or (lambda r: r)
    p, r = torch.zeros_like(source), source.clone()
    goal = tolerance * dot(source, source).sqrt()
    z = precondition(r)
    d, rz = z.clone(), dot(r, z)
    for iteration in range(1, limit + 1):
        kd = apply_k(d, faces)
        step = rz / dot(d, kd).clamp_min(1e-300)
        p, r = p + step * d, r - step * kd
        if bool((dot(r, r).sqrt() <= goal).all()):
            return p, iteration
        z = precondition(r)
        new = dot(r, z)
        d, rz = z + new / rz.clamp_min(1e-300) * d, new
    raise RuntimeError(f"no convergence in {limit} iterations")


def noise_sources(count, n, rng, fluid=None):
    """Random sources that sum to zero: a sealed box cannot gain fluid."""
    return level(torch.randn(count, n, n, n, generator=rng), fluid)


def blob_sources(count, n, rng):
    """Smooth sources, unlike the noise: fluid is squeezed in at one place and drawn out at another."""
    x = torch.arange(n) + 0.5
    grid = torch.stack(torch.meshgrid(x, x, x, indexing="ij"))
    centre = n * torch.rand(count, 2, 3, 1, 1, 1, generator=rng)
    blob = torch.exp(-((grid - centre).square().sum(2)) / (2 * (n / 8) ** 2))
    return level(blob[:, 0] - blob[:, 1])


def cosines(n):
    """n waves that fit the box, one per row, each of length 1. Row 0 is flat."""
    k, x = torch.arange(n)[:, None], torch.arange(n) + 0.5
    basis = torch.cos(torch.pi * k * x / n) * (2 / n) ** 0.5
    basis[0] /= 2**0.5
    return basis


def to_patterns(field, basis):
    """How much of each 3D pattern (a wave in x times one in y times one in z) a field contains."""
    return torch.einsum("bxyz,ix,jy,kz->bijk", field, basis, basis, basis)


def from_patterns(amounts, basis):
    return torch.einsum("bijk,ix,jy,kz->bxyz", amounts, basis, basis, basis)


def formula(n):
    """The exact answer for an open box: how strongly each pattern responds. Pattern 0 has no pressure."""
    bend = 2 - 2 * torch.cos(torch.pi * torch.arange(n) / n)
    total = bend[:, None, None] + bend[None, :, None] + bend[None, None, :]
    gains = torch.zeros(n, n, n)
    gains.view(-1)[1:] = 1 / total.view(-1)[1:]
    return gains


def relative(guess, truth):
    """Average relative error over a batch; 1 is the score of predicting nothing."""
    return ((guess - truth).square().sum((1, 2, 3)).sqrt() / truth.square().sum((1, 2, 3)).sqrt()).mean().item()


def leftover(pressure, source, faces):
    """Share of the source that the pressure failed to push away. This is what the simulator feels."""
    return relative(apply_k(pressure, faces), source)


def new_folder(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} already exists. Choose a new output folder.")
    path.mkdir(parents=True)
    return path
