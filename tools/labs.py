"""The browser labs: where each belongs in the book, and the page that collects them.

The interface is docs/assets/labs.js and the calculations are docs/assets/lab-math.js.
"""
from __future__ import annotations

import html

LABS = [
    {"id": "gradient", "chapter": "parameters-and-networks", "title": "Watch a parameter learn",
     "summary": "One number, one loss. Take gradient steps and see a good, a bouncing and a diverging learning rate."},
    {"id": "xor", "chapter": "parameters-and-networks", "title": "Bend the line",
     "summary": "Train a straight line and a small network on the same four quarters. One of them cannot do it."},
    {"id": "missing-input", "chapter": "task-design", "title": "The answer is not in the input", "featured": True,
     "summary": "Two flows start the same and end differently. See the best any model can do until it is told why."},
    {"id": "split", "chapter": "data", "title": "A leak that looks like skill",
     "summary": "The labels are coin flips. Watch a random split report high accuracy anyway."},
    {"id": "bootstrap", "chapter": "evaluation", "title": "Is the improvement real?",
     "summary": "Change the number of test cases and see when a small gain can be told from luck."},
    {"id": "outline", "chapter": "spatial-outputs", "title": "Good overlap, wrong edge",
     "summary": "Shift a mask by one pixel. Area overlap stays near perfect while the outline score halves."},
    {"id": "attention", "chapter": "sequence-models", "title": "What a position may see",
     "summary": "Pick a position in a sentence and see which others the causal mask allows."},
    {"id": "context", "chapter": "mini-language-model", "title": "Is the evidence in the window?", "featured": True,
     "summary": "Slide the context length and find the point where a question becomes answerable."},
    {"id": "memory", "chapter": "memory-and-compute", "title": "Where the memory goes",
     "summary": "Weights, gradients and optimizer states for a model of your size, against a 24 GB card."},
    {"id": "speedup", "chapter": "memory-and-compute", "title": "Twenty times faster, four times faster",
     "summary": "Speed up one part of a system. See the ceiling set by the rest, and when set-up pays for itself."},
    {"id": "noise", "chapter": "diffusion-principles", "title": "From noise to data, one guess at a time",
     "summary": "Compare the best single guess with many small steps on a pattern you can see."},
    {"id": "rollout", "chapter": "dynamics-and-rollouts", "title": "One good step is not a good simulation", "featured": True,
     "summary": "Give a model a tiny error, let it run on its own output, and try to hide the damage by fading out."},
    {"id": "carry", "chapter": "dynamics-and-rollouts", "title": "Conserved and still wrong",
     "summary": "Carry dye across a grid in many small moves. The total stays exact while the shape dissolves."},
]


def mount(lab: dict) -> str:
    return (f'<div class="lab-mount" data-lab="{lab["id"]}"><noscript>This lab needs JavaScript. '
            "The chapter explains the same idea in text.</noscript></div>")


def labs_page(pages) -> str:
    by_slug = {page.slug: page for page in pages}
    links = "".join(f'<a href="#{lab["id"]}">{html.escape(lab["title"])}</a>' for lab in LABS)
    sections = "".join(
        f'<section class="lab" id="{lab["id"]}"><p class="eyebrow">{html.escape(by_slug[lab["chapter"]].name.capitalize())}</p>'
        f'<h2>{html.escape(lab["title"])}</h2><p>{html.escape(lab["summary"])} <a href="chapters/{lab["chapter"]}.html">Read the chapter</a></p>'
        f"{mount(lab)}</section>" for lab in LABS)
    return (f'<main class="narrow section" id="main"><p class="eyebrow">Predict, then change one thing</p><h1>Browser labs</h1>'
            f'<p class="lede">{len(LABS)} small instruments, one idea each. They calculate in your browser; they are not GPU runs. Nothing is uploaded.</p>'
            f'<nav class="lab-nav" aria-label="Labs">{links}</nav>{sections}</main>')
