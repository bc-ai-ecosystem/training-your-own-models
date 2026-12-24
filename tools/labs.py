"""The browser labs: metadata used across the site, and the labs page itself."""
from __future__ import annotations

LABS = [
    {"id": "gradient", "chapter": "parameters-and-networks", "title": "Watch a parameter learn", "featured": True,
     "summary": "Take gradient steps. Change the learning rate. See the loss respond."},
    {"id": "attention", "chapter": "sequence-models", "title": "Inspect a causal attention mask",
     "summary": "Choose a position and see what it is allowed to look at."},
    {"id": "memory", "chapter": "memory-and-compute", "title": "Make the memory visible",
     "summary": "Separate weights, gradients and optimizer state before planning a run."},
]


def labs_page(pages) -> str:
    return '<main class="narrow section" id="main"><h1>Browser labs</h1></main>'
