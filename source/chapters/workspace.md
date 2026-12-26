<a id="your-computer-and-the-training-workspace"></a>
# Set up a workspace you can trust

{{Ch:first-model}} needs nothing but Python, so you can go there now and come back. Everything after it needs one environment, one folder layout, and a GPU that you have checked rather than assumed.

<a id="what-the-parts-of-the-computer-do"></a>
## GPU memory is not system memory

The GPU does the arithmetic, and it can only work on numbers that are in its own memory, called **VRAM**. A computer with 64 GB of RAM and a 24 GB card does not have 88 GB for a model. A library can move data back and forth between the two, which is called **offloading**, but the connection is slow and the run slows with it.

You will not get all 24 GB either. The screen, the browser and the driver take a share. Plan for the peak of a run, not the average, and leave a margin. {{Ch:memory-and-compute}} does the sums.

Disk fills faster than people expect. One project can hold a downloaded model, a processed copy of the data, several checkpoints and an exported file at once. Check your free space before a long run, because a full disk can ruin the checkpoint it was meant to hold.

<a id="a-terminal-is-a-way-to-give-explicit-instructions"></a>
## Run commands from the companion folder

Download the companion from this book's site, unpack it, and open a terminal in its top folder. Commands in the book are written to run from there. Where a chapter works inside one project folder instead, its first command is a `cd`, and the commands after it stay in that folder:

```bash
python3 examples/first-model/train.py --help
```

A path such as `runs/first` is relative to the folder you are in. If a script cannot find a file, that is the first thing to check: `pwd` prints where you are, `ls` what is there. Put quotes round a path that contains spaces.

The commands were tested in Bash on Linux. On Windows, WSL2 can run them. For CUDA you also need a supported GPU and a compatible Windows driver. [U01](#source-u01)

Ctrl+C asks a running script to stop. What it leaves behind depends on the script, so try stopping a short run before you trust a long one.

<a id="python-files-and-environments"></a>
## One environment for the whole book

A **virtual environment** gives this project its own packages. The first lesson alone works on older Python versions. For the full set of pins, NumPy, SciPy and scikit-learn require at least Python 3.12. Use the tested Python 3.14 interpreter here.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The install is several gigabytes, mostly PyTorch and NVIDIA's libraries. `requirements.txt` lists the exact versions used for the runs in this book. If your driver or system needs a different build of PyTorch, get the install command from the PyTorch site first and then install the rest. [F15](#source-f15)

Run `source .venv/bin/activate` again in every new terminal. When a script says a module is missing though you know you installed it, you are almost always running a different Python from the one you installed into:

```bash
python -c "import sys; print(sys.executable)"
```

The path it prints should be inside `.venv`.

<a id="check-the-environment-before-the-model"></a>
## Check the GPU before the model

`nvidia-smi` shows the card, its driver, its memory, and which programs are using it. That tells you the card exists. It does not tell you that Python can reach it. Ask PyTorch, in the environment that will do the training:

```python
import torch

print("PyTorch", torch.__version__)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    card = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(card.name)
    print(f"{free / 2**30:.1f} GiB free of {total / 2**30:.1f}")
    print("BF16 in hardware:", torch.cuda.is_bf16_supported(including_emulation=False))
```

**BF16** is a 16-bit number format that most of the GPU projects use ({{title:training-loop}} explains it). The argument in the last line matters. Called without it, `is_bf16_supported()` also says yes for older cards that can only imitate BF16, which works and is slow. NVIDIA cards from the RTX 30 series on have it in hardware.

On the laptop used for this book, a card sold as 24 GB reports 23.4 GiB, with 20.8 GiB free before any training began. Other programs had the rest.

If `GPU available` is `False`, you probably have the CPU-only build of PyTorch, or an NVIDIA driver older than the build expects. Fix it now. A script that quietly falls back to the CPU looks as if it works and takes many times as long. The scripts in this book print the device they use.

<a id="a-workspace-that-you-can-reason-about"></a>
## Keep raw data apart from everything made from it

For your own projects, use a layout in which anything can be deleted and rebuilt except the first folder:

```text
my-project/
  data/raw/         what you collected; never edited by hand or by a script
  data/processed/   cleaned, resized or tokenized copies; rebuilt from raw
  data/splits/      which examples are for training, validation and test
  src/              the scripts
  runs/             one new folder per run: settings, log, results, checkpoint
```

Two habits make this work. A script that changes data reads from one folder and writes to another. And every run gets a new output folder. The companion scripts refuse to write into an old one, because the alternative is a folder holding half of Tuesday's run and half of Wednesday's.

Keep the code, the settings and the split lists in version control. Keep datasets, model files, passwords and access tokens out of it. {{Ch:run-records}} covers what else a run should leave behind.

<a id="exercises"></a>
## Checkpoint

Before {{ch:image-classifier}}, the first that wants a GPU, write down your card, its free memory, your driver version, your Python and PyTorch versions, and your free disk space. If one is a guess, you are not ready yet.
