#!/usr/bin/env python3
"""A small diffusion model of half-second sounds, trained from random weights.

    python tiny_audio_ddpm.py train    --data data/tiny_sfx --out runs/audio
    python tiny_audio_ddpm.py sample   --checkpoint runs/audio/step-6000.pt --out samples/audio
    python tiny_audio_ddpm.py evaluate --checkpoint runs/audio/step-6000.pt --data data/tiny_sfx

The contract: DATA are waveforms times a fixed gain, TARGET is velocity (or noise), LOSS is mean
squared error, SCHEDULE is cosine with 256 levels, SAMPLER is the DDPM step that reads that target.
The checkpoint stores all of it, so sampling cannot silently disagree with training.
"""
import argparse
import copy
import io
import json
import math
from pathlib import Path
import sys
import wave
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from audio_run_integrity import (SCHEDULE, check_output_directory, create_run_metadata,
    record_invocation, sha256_file, validate_resume, verified_audio_bytes, verified_manifest)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric

SR, LENGTH = 16000, 8192
CLASSES = ("thump", "ping", "hiss")
NULL_LABEL = len(CLASSES)

def read_dataset(root, split, all_rows=None):
    root = Path(root)
    if all_rows is None:
        all_rows, _ = verified_manifest(root)
    rows = [r for r in all_rows if r["split"] == split]
    if not rows:
        raise ValueError(f"Empty {split} split")
    xs, ys = [], []
    for row in rows:
        path = root / row["path"]
        # Read exactly the bytes whose hash is verified, avoiding a separate file reopen.
        with wave.open(io.BytesIO(verified_audio_bytes(root, row)), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()) != (1, 2, SR, LENGTH):
                raise ValueError(f"{path}: requires mono PCM16, {SR} Hz, {LENGTH} samples")
            x = np.frombuffer(f.readframes(LENGTH), dtype="<i2").astype(np.float32)/32768
        if np.max(np.abs(x)) >= .999:
            raise ValueError(f"{path}: clipped or near-full-scale audio")
        xs.append(torch.from_numpy(x).unsqueeze(0))
        ys.append(CLASSES.index(row["label"]))
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)

class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb=128, dilation=1):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv1d(cin, cout, 3, padding=dilation, dilation=dilation)
        self.emb = nn.Linear(emb, 2*cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.emb(F.silu(e)).unsqueeze(-1).chunk(2, dim=1)
        h = self.n2(h)*(1+scale)+shift
        return (self.skip(x)+self.c2(F.silu(h)))/math.sqrt(2)

class TinyUNet(nn.Module):
    """dilations: gaps in the middle convolutions. More and wider ones let each output see more of the clip."""
    def __init__(self, dilations):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(128,128), nn.SiLU(), nn.Linear(128,128))
        self.label = nn.Embedding(len(CLASSES)+1,128)
        self.input = nn.Conv1d(1,32,3,padding=1)
        self.r0, self.r1, self.r2 = ResBlock(32,32), ResBlock(64,64), ResBlock(128,128)
        self.d1 = nn.Conv1d(32,64,8,stride=4,padding=2)
        self.d2 = nn.Conv1d(64,128,8,stride=4,padding=2)
        self.d3 = nn.Conv1d(128,128,8,stride=4,padding=2)
        self.mid = nn.ModuleList([ResBlock(128,128,dilation=d) for d in dilations])
        self.u2, self.u1, self.u0 = ResBlock(256,128), ResBlock(192,64), ResBlock(96,32)
        self.outnorm, self.output = nn.GroupNorm(8,32), nn.Conv1d(32,1,3,padding=1)
    def forward(self, x, t, label):
        f = torch.exp(-math.log(10000)*torch.arange(64, device=x.device)/63)
        angles = t.float()[:,None]*f[None,:]
        e = self.temb(torch.cat((angles.sin(),angles.cos()),dim=1))+self.label(label)
        s0 = self.r0(self.input(x),e)
        s1 = self.r1(self.d1(s0),e)
        s2 = self.r2(self.d2(s1),e)
        h = self.d3(s2)
        for block in self.mid:
            h = block(h,e)
        h = self.u2(torch.cat((F.interpolate(h,size=s2.shape[-1],mode="nearest"),s2),dim=1),e)
        h = self.u1(torch.cat((F.interpolate(h,size=s1.shape[-1],mode="nearest"),s1),dim=1),e)
        h = self.u0(torch.cat((F.interpolate(h,size=s0.shape[-1],mode="nearest"),s0),dim=1),e)
        return self.output(F.silu(self.outnorm(h)))

def reach(model):
    """How many input samples can change one output sample, measured with a gradient."""
    model = copy.deepcopy(model).cpu()
    for m in model.modules():
        if isinstance(m, nn.GroupNorm): m.forward = lambda h: h  # it averages over the clip, but carries no detail
    x = torch.randn(1, 1, 3*LENGTH, requires_grad=True)
    model(x, torch.tensor([9]), torch.tensor([0]))[0,0,3*LENGTH//2].backward()
    hit = x.grad[0,0].nonzero()
    return int(hit.max()-hit.min())+1

class Diffusion:
    """The schedule, and the one place that knows how to mix data with noise and undo it."""
    def __init__(self, steps, device):
        # Cosine cumulative signal power, then per-step beta. Compute in float64.
        grid = torch.linspace(0, steps, steps+1, dtype=torch.float64)
        abar = torch.cos(((grid/steps+.008)/1.008)*math.pi/2).square()
        abar = abar/abar[0]
        self.beta = (1-abar[1:]/abar[:-1]).clamp(max=.999).float().to(device)
        self.alpha = 1-self.beta
        self.abar = torch.cumprod(self.alpha, dim=0)
        self.prev = F.pad(self.abar[:-1], (1,0), value=1)
        self.steps = steps
    def mix(self, x, t, noise):
        a = self.abar[t,None,None]
        return a.sqrt()*x+(1-a).sqrt()*noise
    def make_target(self, name, x, t, noise):
        a = self.abar[t,None,None]
        return noise if name == "noise" else a.sqrt()*noise-(1-a).sqrt()*x
    def step_back(self, name, x, i, prediction, limit, noise):
        """Read the prediction as a guess at the clean sound, then go to the next lower noise level."""
        a, prev, b = self.abar[i], self.prev[i], self.beta[i]
        if name == "noise":
            clean = (x-(1-a).sqrt()*prediction)/a.sqrt()
        else:
            clean = a.sqrt()*x-(1-a).sqrt()*prediction
        clean = clean.clamp(-limit, limit)  # a file cannot hold anything louder
        mean = b*prev.sqrt()/(1-a)*clean+(1-prev)*self.alpha[i].sqrt()/(1-a)*x
        return mean+(b*(1-prev)/(1-a)).sqrt()*noise if i else mean

@torch.no_grad()
def validate(model, diff, xs, ys, target, gain, batch=64):
    """Error in the training target, with the same noise and levels every time: overall and per class."""
    gen = torch.Generator(device=xs.device).manual_seed(9876)
    errors = []
    for start in range(0, len(xs), batch):
        x, y = xs[start:start+batch]*gain, ys[start:start+batch]
        t = torch.randint(diff.steps, (len(x),), generator=gen, device=x.device)
        noise = torch.randn(x.shape, generator=gen, device=x.device)
        errors.append((model(diff.mix(x,t,noise),t,y)-diff.make_target(target,x,t,noise)).square().mean((1,2)))
    errors = torch.cat(errors)
    return {"all": errors.mean().item(), **{name: errors[ys==k].mean().item() for k, name in enumerate(CLASSES) if (ys==k).any()}}

@torch.no_grad()
def sample(model, diff, label, n, device, seed, guidance, target, gain):
    gen = torch.Generator(device=device).manual_seed(seed)
    draw = lambda: torch.randn((n,1,LENGTH), generator=gen, device=device)
    x = draw()
    y = torch.full((n,), label, device=device, dtype=torch.long)
    null = torch.full_like(y, NULL_LABEL)
    for i in reversed(range(diff.steps)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        prediction = model(x,t,y)
        if guidance != 1:
            plain = model(x,t,null)
            prediction = plain+guidance*(prediction-plain)
        x = diff.step_back(target, x, i, prediction, gain, draw())
    return (x/gain).cpu().numpy()[:,0,:]

def save_wav(path, x):
    with wave.open(str(path),"wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR)
        # No per-sample loudness normalization: preserve amplitude for evaluation.
        f.writeframes(np.round(np.clip(x,-1,1)*32767).astype("<i2").tobytes())

def load(path, device):
    # weights_only=True: a checkpoint can hold tensors and plain values, never code.
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["sample_rate"],ck["length"],tuple(ck["classes"]),ck["schedule"]) != (SR,LENGTH,CLASSES,SCHEDULE):
        raise ValueError("Checkpoint data representation/classes/schedule differ from this implementation")
    model = TinyUNet(ck["dilations"]).to(device).eval()
    model.load_state_dict(ck["ema"])
    return model, Diffusion(ck["diffusion_steps"], device), ck

def train(a, device):
    check_output_directory(a.out, a.resume)
    rows, manifest_sha = verified_manifest(a.data)
    # Everything here changes what is learned, so a resumed run must match it exactly.
    material = {"batch":a.batch,"learning_rate":a.lr,"seed":a.seed,"target":a.target,"gain":a.gain,"dilations":a.dilations,"device":device.type,
                "diffusion_steps":a.diffusion_steps,"schedule":SCHEDULE,"sample_rate":SR,"length":LENGTH,
                "classes":list(CLASSES),"precision":"float32","optimizer":"AdamW","weight_decay":1e-4,
                "ema_decay":.999,"condition_dropout":.1,"gradient_clip":1.,"source_sha256":sha256_file(__file__),
                "data_manifest_sha256":manifest_sha,"torch_version":str(torch.__version__)}
    checkpoint = None
    if a.resume:
        metadata = json.loads((a.out/"run.json").read_text())
        checkpoint = torch.load(a.resume, map_location="cpu", weights_only=True)
        validate_resume(checkpoint, metadata, material, a.steps)
        if checkpoint["step"] != max(int(p.stem.split("-")[1]) for p in a.out.glob("step-*.pt")):
            raise ValueError("Resume the latest saved checkpoint; earlier checkpoints are for evaluation")
    torch.manual_seed(a.seed)
    run = Run(seeds=[a.seed])
    # The whole training set is 60 MB as float32, so it can live on the GPU.
    xs, ys = (v.to(device) for v in read_dataset(a.data, "train", rows))
    vx, vy = (v.to(device) for v in read_dataset(a.data, "val", rows))
    model = TinyUNet(a.dilations).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    diff = Diffusion(a.diffusion_steps, device)
    start = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"]); ema.load_state_dict(checkpoint["ema"])
        opt.load_state_dict(checkpoint["optimizer"]); start = checkpoint["step"]
        torch.set_rng_state(checkpoint["cpu_rng"])
        if device.type == "cuda": torch.cuda.set_rng_state(checkpoint["cuda_rng"])
    else:
        metadata = create_run_metadata(a.out, a, material)
    invocation = record_invocation(a.out, a, metadata["run_id"], start, [a.lr])
    size = sum(p.numel() for p in model.parameters())
    print(f"{size:,} parameters; one output sees {reach(model)/SR*1000:.0f} ms of a {LENGTH/SR*1000:.0f} ms clip")
    print(f"{len(xs)} training clips, {len(vx)} validation clips; "
          f"clip values after gain {a.gain:g} have standard deviation {(xs*a.gain).std().item():.2f}")
    running = []
    for step in range(start+1, a.steps+1):
        idx = torch.randint(len(xs), (a.batch,), device=device)
        x, y = xs[idx]*a.gain, ys[idx]
        t = torch.randint(diff.steps, (a.batch,), device=device)
        noise = torch.randn_like(x)
        y = torch.where(torch.rand(a.batch, device=device) < .1, NULL_LABEL, y)
        loss = F.mse_loss(model(diff.mix(x,t,noise),t,y), diff.make_target(a.target,x,t,noise))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .001)
        running.append(loss.detach())
        if step % a.log_every == 0 or step == a.steps:
            val = validate(ema, diff, vx, vy, a.target, a.gain)
            record = {"invocation_id":invocation,"step":step,"train_mse":torch.stack(running).mean().item(),"val_mse":val}
            running = []
            with (a.out/"metrics.jsonl").open("a") as f: f.write(json.dumps(record)+"\n")
            print(f"step {step:6d}  train {record['train_mse']:.4f}  validation " +
                  "  ".join(f"{k} {v:.4f}" for k, v in val.items()), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            ck = {"model":model.state_dict(),"ema":ema.state_dict(),"optimizer":opt.state_dict(),"step":step,
                  "target":a.target,"gain":a.gain,"dilations":a.dilations,"diffusion_steps":a.diffusion_steps,"sample_rate":SR,"length":LENGTH,
                  "classes":CLASSES,"schedule":SCHEDULE,"run_id":metadata["run_id"],"material_config":material,
                  "cpu_rng":torch.get_rng_state(),
                  "cuda_rng":torch.cuda.get_rng_state() if device.type == "cuda" else None}
            temporary = a.out/f"step-{step}.tmp"
            torch.save(ck, temporary)
            temporary.replace(a.out/f"step-{step}.pt")
    run.save(a.out/"receipt.json", [metric("parameters","Parameters",size),
             metric("train_mse",f"Error in the {a.target} target",record["train_mse"],"train",digits=4)] +
             [metric(f"val_mse_{k}",f"Error in the {a.target} target, {k}",v,"validation",digits=4) for k, v in val.items()],
             settings={k:v for k, v in material.items() if k != "source_sha256"} | {"steps":a.steps, "resumed_from":start})

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data",type=Path,required=True); t.add_argument("--out",type=Path,default=Path("runs/audio"))
    t.add_argument("--steps",type=int,default=6000); t.add_argument("--batch",type=int,default=32)
    t.add_argument("--lr",type=float,default=2e-4); t.add_argument("--seed",type=int,default=123)
    t.add_argument("--target",choices=("velocity","noise"),default="velocity",help="what the network predicts")
    t.add_argument("--gain",type=float,default=8.0,help="multiply waveforms by this before adding noise; divided out again after sampling")
    t.add_argument("--dilations",type=int,nargs="+",default=[1,2,4,8,16,32],help="how far apart the middle layers look")
    t.add_argument("--diffusion-steps",type=int,default=256); t.add_argument("--resume",type=Path)
    t.add_argument("--log-every",type=int,default=500); t.add_argument("--save-every",type=int,default=2000)
    s = sub.add_parser("sample")
    s.add_argument("--checkpoint",type=Path,required=True); s.add_argument("--out",type=Path,default=Path("samples/audio"))
    s.add_argument("--class-name",choices=CLASSES,nargs="+",default=CLASSES); s.add_argument("--n",type=int,default=16,help="clips per class")
    s.add_argument("--guidance",type=float,default=1.0); s.add_argument("--seed",type=int,default=17)
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoint",type=Path,required=True); e.add_argument("--data",type=Path,required=True)
    e.add_argument("--split",choices=("val","test"),default="val")
    for q in (t, s, e): q.add_argument("--device",choices=("cuda","cpu"),default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    torch.set_num_threads(4)
    if a.command == "train":
        if min(a.steps,a.batch,a.diffusion_steps,a.log_every,a.save_every,a.lr,a.gain) <= 0: p.error("Settings must be positive")
        train(a, device); return
    model, diff, ck = load(a.checkpoint, device)
    if a.command == "evaluate":
        xs, ys = (v.to(device) for v in read_dataset(a.data, a.split))
        print(json.dumps({"split":a.split,"step":ck["step"],"n":len(xs),"target":ck["target"],"target_error":validate(model,diff,xs,ys,ck["target"],ck["gain"])}))
        return
    if a.out.exists(): p.error(f"{a.out} exists; choose a new folder")
    a.out.mkdir(parents=True)
    for name in a.class_name:
        for i, x in enumerate(sample(model,diff,CLASSES.index(name),a.n,device,a.seed,a.guidance,ck["target"],ck["gain"])):
            save_wav(a.out/f"{name}-seed{a.seed}-{i:03d}.wav", x)
    (a.out/"request.json").write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2)+"\n")
    print(f"Saved {a.n} clips of each of {', '.join(a.class_name)} in {a.out}; listen at low volume first")

if __name__ == "__main__": main()
