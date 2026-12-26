<a id="project-train-a-3d-fluid-pressure-solver"></a>
# Project: train a 3D fluid pressure solver

A fluid simulator spends most of its time on one calculation: finding the pressure. You would like a model to do it faster. In October 2026 this book trained one, and the simulation ran four times faster with no error anyone could see. Then somebody asked what the 32,767 trained numbers actually were.

> **Principle.** Before you celebrate a model that works, find out what it learned. If it has rediscovered a formula, use the formula. Learning earns its place where the formula stops.
>
> **Use it when** a model replaces a calculation whose structure people have studied. **It misleads when** you read "a formula exists" as "the work was wasted". Knowing exactly where a formula fails tells you what to train next.

You can do the whole project on a CPU in a few minutes. It needs no simulator and no knowledge of fluids beyond this page. The large experiment it comes from is told at the end, as a case from October.

<a id="physics-start-with-the-job"></a>
## The job: push the fluid back

Water does not squeeze. If a simulator moves the water in a sealed box for a moment and is not careful, some cells end up with too much and their neighbors with too little. Pressure is what corrects this. It pushes fluid out of the crowded cells and into the empty ones until every cell is exactly full. The step is called the **projection**. The simulator repeats it in every frame.

So the job has a clear input and output. In: for each cell, how much too much fluid flows in, the **source**. Out: for each cell, a pressure. The rule that ties them together is local. Fluid is pushed through each face from the higher pressure to the lower, and for every cell, what the pressure pushes out must equal its source.

Try it with three cells in a row and sealed ends. The first cell has one unit too much, the last one unit too little:

```text
source      1     0    -1
pressure    1     0    -1      one unit is pushed across each face
```

Check it. Across the first face the pressure drops by 1, so one unit leaves the first cell. Across the second face it drops by 1 again, so one unit passes through the middle and arrives in the last cell. Every cell is right.

Now add 5 to all three pressures. The drops do not change, so nothing about the flow does. A constant pushes nothing. This is the **nullspace** of the problem: the part of the answer that has no effect. Compare two pressures only after removing their averages, or you will count a harmless constant as an error. In a sealed domain, check that sources sum to zero in each connected component. Fix a pressure offset separately in each one.

In a big box the difficulty shows. The rule is local, and its answer is not. A push at one end is felt at the other, because each cell passes it on.

<a id="how-the-classical-solver-works"></a>
### How it is done without learning

**Conjugate gradients** works on the symmetric positive-definite problem left after removing the constant modes. The residual measures mismatch in the equation. Pressure error also depends on how the system amplifies that mismatch. Each matrix application uses neighbors, while the inner products combine information across the box. [Q19](#source-q19) [U27](#source-u27)

A rough, cheap answer can point each round in a better direction. Such a helper is a **preconditioner**, and the method is then written **PCG**. Two common helpers are **Jacobi**, which divides each cell by its own number, and symmetric Gauss-Seidel, **SGS**, which sweeps through the cells in order and back.

<a id="a-network-that-cannot-see-far-enough"></a>
## First attempt: a network that cannot see far enough

The natural idea is a small convolutional network. The source goes in as a 3D picture, the pressure comes out as another. The lab began there, and so do we.

```bash
python examples/fluid-solver/local_network.py --output runs/local
```

{{receipt:pressure-local-network}}

The training loss falls, and the pressure is useless. The run contains two tests that explain why, and neither needs a test set.

**Push at one end and look at the other.** The true pressure in the far corner changes. The network's prediction there changes by {{m:pressure-local-network:far}}. Not nearly zero: zero. Three layers of 3×3×3 convolutions see three cells in each direction, and the box is 16 wide. The answer is outside the picture. Training longer cannot help, and neither can more data.

**Push nowhere.** With no source, the pressure must be flat. The network invents one, at {{m:pressure-local-network:silence}} of the size of a normal field. It has not learned that nothing comes from nothing.

Look also at the last pair of numbers, for smooth sources. The pressure error is {{m:pressure-local-network:error_blobs}}, better than the 1 of predicting nothing. The leftover source is {{m:pressure-local-network:left_blobs}}, *worse* than predicting nothing. The simulator never looks at the pressure itself. It feels the differences between neighbors, and small bumps in the pressure make large differences. Score what the rest of the program will use.

The lab's own first network failed the same way, on 11 October 2026. On the one example it was fitted to, the training loss had fallen by a factor of about 10,000. The pressure error was 3.3%, which sounds nearly done. Yet the flow it produced broke the simulator's limit on created and destroyed fluid by a factor of 52,108. Trained on eight examples and tried on four new ones, a second network had an error of 4.4, where predicting no pressure at all scores 1. With no source it invented a pressure. At a distance it saw exactly nothing. [Q14](#source-q14)

You *can* give a network a view of the whole box, with more layers, with coarser copies of the picture, or with global patterns. People have done all three. [Q16](#source-q16) [Q17](#source-q17) We take the last, because this box makes it easy.

<a id="physics-learn-global-pressure"></a>
## Second attempt: patterns that fill the box

Any field in the box can be written as a sum of patterns: waves with one bend across the box, two bends, three. For three cells in a row there are three patterns.

```text
flat          1     1     1
one bend      1     0    -1
two bends     1    -2     1
```

You have met the second. As a source it needed a pressure of exactly the same shape, times 1. Try the third: the source (1, −2, 1) is balanced by the pressure (1, −2, 1) times one third. Do check it. Each pattern goes in and comes out as itself, only stretched. The stretching factor is its **gain**. The flat pattern has none. It is the constant that pushes nothing.

In a cube, a pattern is a wave in one direction times a wave in the second times a wave in the third. A cube of 16 cells a side has 4,096 of them, and all but the flat one need a gain. That is the model: take the source apart into patterns, multiply each by its gain, put it together again. It sees the whole box by construction, and with no source it answers with no pressure.

<a id="physics-generate-real-trajectories"></a>
### Learn the gains from examples

We need examples with answers. Make random sources, and let conjugate gradients find each pressure. That solver is the teacher. For each pattern, the training data say how much source went in and how much pressure came out, once per example. The best gain for a pattern is a [least-squares](#some-models-can-be-solved-instead-of-trained) slope:

```text
gain = sum over examples (source amount × pressure amount) / sum over examples (source amount²)
```

There is no optimizer and no learning rate. It is still training: the numbers come from examples, and without examples there are none. If a pattern never appears in the training sources, the denominator is zero and its gain is unknown. The program refuses to go on.

<a id="physics-run-through-pumas"></a>
### Run it

```bash
python examples/fluid-solver/modal_pressure.py --output runs/modal
```

Use the companion Python environment from {{ch:workspace}}. If you reuse a managed interpreter, check installed packages first. The historical Pumas launcher below has its own requirements.

{{receipt:modal-pressure}}

The model trained on noise alone and never saw a smooth source. It gets smooth sources right to {{m:modal-pressure:learned_blobs}}. (The part after the *e* counts the zeros: 1e-3 is a thousandth, 1e-6 a millionth.) One solve takes {{m:modal-pressure:ms_learned}} where conjugate gradients, stopped at a far looser accuracy, take {{m:modal-pressure:ms_cg}}. These are the best of 60 CPU trials against unpreconditioned conjugate gradients. Compare with a preconditioned solver before generalizing the speed difference.

<a id="what-the-model-learned"></a>
## Read what it learned

Most trained models cannot be read. This one can: every number has a meaning. Print the first few gains, and they look tidy. Here are the patterns with one, two, three and four bends along one side of the box:

> {{m:modal-pressure:first_learned}}

Go back to the three cells. One bend had gain 1, two bends had one third. Is there a rule? For a row of *n* cells, a wave with *k* bends has

```text
gain = 1 / (2 − 2 cos(π k / n))
```

With n = 3 and k = 1: cos(60°) is one half, so the gain is 1 / (2 − 1) = 1. With k = 2: cos(120°) is minus one half, and the gain is 1/3. In a cube, add up the three terms for the three directions before dividing. With n = 16 and k = 1, 2, 3, 4 along one side, the formula gives

> {{m:modal-pressure:first_formula}}

The largest gap between any of the {{m:modal-pressure:gains}} learned gains and the formula is {{m:modal-pressure:apart_max}}, relative. That is as exact as the teacher's own answers were.

The model did not *approximate* the solution. It found the known one. Mathematicians have used these patterns, under the name of the discrete cosine transform, for exactly this kind of problem for decades. [Q18](#source-q18) Now look at the table again. The formula and the learned model take the same time, because they are the same calculation. The formula needed no examples and no teacher, works for a box of any size, and is slightly more accurate.

So **if your box is empty and sealed, use the formula.** Do not train this model for work.

<a id="the-october-gains"></a>
### The October model, read the same way

The large model of October 2026 had 32,767 gains, for a cube of 32 cells a side, fitted to labels from a real fluid simulator. This book's first edition said that a formula "is available for this particular box" and moved on. It did not compare.

The weights are in the archive, so we can.

```bash
python examples/fluid-solver/read_october.py rheon-physics-companion.zip --output runs/october
```

{{receipt:october-fluid-solver}}

![The 32,767 gains saved in October 2026, drawn against how strongly each pattern bends. On logarithmic scales every dot lies on the straight line of the formula.](assets/figures/october-gains.svg)

*Every dot is a trained number (overlapping dots are left out). The line is the formula.*

After one common factor, the largest gap is {{m:october-fluid-solver:apart_max}}. Even the factor is no mystery. It is {{m:october-fluid-solver:factor}}, and the experiment had a density of 1.25 with 32 cells to the meter: 1.25 × 32 = 40. It only converts the units.

The comparison takes four lines of code. Make it a habit. When a small model works suspiciously well, plot what it learned against what you already know.

<a id="where-the-formula-stops"></a>
## Now break it

The patterns work because every cell of the box is like every other. Put a solid block inside, or fill the lower half with something 100 times denser, and a pattern that goes in no longer comes out as itself. It comes out as a mixture. One gain per pattern cannot say that, however good the gains are.

```bash
python examples/fluid-solver/break_it.py --output runs/break
```

{{receipt:pressure-broken-box}}

The gains were fitted afresh for each scene, on examples of that scene. In the empty box they are perfect. With the block, the error is {{m:pressure-broken-box:block_fit}}. Four times as many examples leave it at {{m:pressure-broken-box:block_more}}. That is how you recognize a model of the wrong shape: more data does not move the error. In the layered box the pressure looks poor, and what the simulator feels is much worse: the leftover source is {{m:pressure-broken-box:layer_left}} times the source it was meant to remove.

Conjugate gradients solve all three scenes. They need {{m:pressure-broken-box:layer_cg}} rounds for the layered one, but they get there, and they know when they have arrived.

<a id="guess-with-one-method-check-with-the-other"></a>
### Let one method guess and the other check

The run tried one more thing. The formula for the *empty* box is wrong for the other two. Used as the helper inside conjugate gradients, it cuts the rounds from {{m:pressure-broken-box:block_cg}} to {{m:pressure-broken-box:block_cg_helped}} with the block, and from {{m:pressure-broken-box:layer_cg}} to {{m:pressure-broken-box:layer_cg_helped}} with the layers. The final answer is as accurate as ever, because the solver still checks the leftover and does not stop until it is small.

That is a pattern worth stealing. A fast method that is roughly right proposes. A slow method that knows the rule corrects. A poor proposal costs time, and it cannot cost accuracy. (A helped round takes longer than a plain one, so time the whole solve before you decide.)

It is also a natural place for learning: train the proposer. It must then beat proposers that nobody trained. The lab tried a small network inside such a solver. Over 7,200 steps it took 100,596 rounds, and the untrained version took 100,814. [Q10](#source-q10)

So what would learning still be for? For boxes with obstacles that move, fluids that mix, surfaces that splash: places where nobody has a formula and the classical rounds are expensive. Every one of those needs new inputs, new examples and a model that can mix patterns. The formula has told you exactly where to begin.

<a id="the-october-case"></a>
## The October case: a whole simulation

This part is a report. The numbers come from the receipts of the first edition's experiment, made on 12 October 2026, and were read from the archive for this edition. [Q13](#source-q13)

<a id="physics-understand-the-fields"></a>
**The scene.** A sealed cube, one meter wide, 32 cells a side, steps of 1/60 second. A prescribed force stirs the fluid, and a dye shows where it goes. Dye and pressure live in the middle of each cell. Speeds live on the faces between cells, one direction per face, because flow through a face is what fills or empties a cell. There were no obstacles, no viscosity and no surface. Rheon, a fluid simulator written in Rust, did everything except the pressure. The dye was moved by the **semi-Lagrangian** method: look upstream from each cell, and copy what was there. Flow never crossed more than one cell in a step. That ratio is the **Courant number**, and here it had to stay below 1.

**The data.** 96 frames from 12 simulated runs, with the random stirring reaching even the finest patterns. Whole runs were kept together, so no test frame had a neighbor in training: other runs for validation, four more for the test.

<a id="physics-check-accuracy-over-time"></a>
**The accuracy.** The model solved the pressure inside the simulation for 120 frames, with [every frame built on the last](#one-good-step-is-not-a-good-simulation). The speeds never differed from those of the classical run by more than {{m:october-fluid-solver:velocity}}, relative. The simulator checked every frame for created or destroyed fluid, and would have stopped at a bad one. It never had to. You now know why.

<a id="physics-benchmark-the-whole-simulation"></a>
### Why four times faster, and not seventy

In the pressure step alone, the model brought {{m:october-fluid-solver:frame_pressure}} down to 2 ms, about seventy times faster. The whole simulation became {{m:october-fluid-solver:speedup}} faster.

[Amdahl's law](#speed-up-the-whole-not-the-part) explains it, and it could have been worked out before any training. Pressure took {{m:october-fluid-solver:share}} of a classical frame. The other 22.6% was moving speeds and dye, and the model does not touch it. With free pressure the best possible gain is 1 / 0.226, or {{m:october-fluid-solver:ceiling}}. The run got {{m:october-fluid-solver:speedup}}. There was nothing left to win from the pressure.

That also settles whether the GPU mattered. In a later comparison the model ran once on the GPU and once on the CPU. It took {{m:october-fluid-solver:call_parallel}} per frame on one and {{m:october-fluid-solver:call_cpu}} on the other, copying included, in a frame of about 15 ms. A GPU makes the calculation fast. When the calculation is this small, nobody notices.

The later comparison reports larger speedups, and they deserve a careful reader. With several CPU threads the learned version was {{m:october-fluid-solver:speedup_parallel}} faster than the Jacobi solver and {{m:october-fluid-solver:speedup_parallel_sgs}} faster than SGS. How can that beat a ceiling of {{m:october-fluid-solver:ceiling}}? The ceiling was for one thread. With eight, the rest of the frame shrank and pressure became a larger share. Always ask which version a speedup is measured against. The weaker rival gives the prettier number, and the strongest rival, the formula, was not in the race at all.

A rival of that kind, exact and untrained, did race later. The lab went on to train 35 models that predict the complete next state of the fluid. [A fixed GPU version of the simulator's own arithmetic beat all 35](#beat-the-best-simple-method), in accuracy and in time, with a median time 7.6 to 31 times lower. The test used 64 cases from small boxes the models had already seen, one short prediction at a time. [Q15](#source-q15) On boxes where nothing is in the way, there was nothing for learning to add.

<a id="physics-memory-and-quantization"></a>
### Precision and memory

This model keeps its numbers in 64 bits, because the simulator checks them to many digits. It is small enough that nobody cares: the file is 272 KB, and the fit used about 250 MB of GPU memory. Making the weights smaller, as one does with [language models](#export-quantize-and-verify-instead-of-assuming), would gain nothing and cost the digits. Ask what limits you before you compress.

<a id="physics-reproduction-acceptance"></a>
### If you want to repeat October

The first edition's [physics companion](../downloads/rheon-physics-companion.zip) is kept as an archive. It needs Rust 1.92 and a copy of Rheon beside it. Its own launcher accepts exactly one version of PyTorch, 2.14.0 as installed by Pumas Library, and refuses all others. You do not need the launcher. Any Python with PyTorch and NumPy can run the script behind it:

```sh
unzip rheon-physics-companion.zip
git clone https://github.com/MrScripty/Rheon.git Rheon
git -C Rheon checkout 2209012bc5f902693d0f695ec1c2d854126af317
cd rheon-surrogate-lab
CARGO_TARGET_DIR="$PWD/target" cargo build --release --locked --manifest-path probes/trajectory/Cargo.toml
python scripts/trajectory_experiment.py train runs/my-fluid --device cpu
python scripts/trajectory_experiment.py evaluate runs/my-fluid
```

For this edition the build and the training step were repeated this way, on a CPU, and gave the same gains. The evaluation, which runs sixty simulations of 120 frames to compare times, was not repeated.

You have succeeded when every frame passes the simulator's own check, when the test runs never entered the fit, and when the speedup is computed from complete frames. A fast model that fails the check has failed. So has an accurate one that is slower.

<a id="try-it-fluid-solver"></a>
## Try it

> **Try it.** Predict first, then run.
>
> 1. **Too few examples.** The model fits {{m:modal-pressure:gains}} gains. How many solved examples does it need? Try `--examples 1`. Why does it still work, when 1 is so much smaller than 4,095?
> 2. **A deeper network.** Give `local_network.py` eight layers with `--layers 8`. The box is 16 cells wide. Does the push at the near end now reach the far corner? What would you need?
> 3. **A ceiling.** With eight threads, pressure took {{m:october-fluid-solver:share_sgs8}} of a frame of the SGS version. What is the largest possible speedup? Compare it with the {{m:october-fluid-solver:speedup_parallel_sgs}} that was measured.
> 4. **Not a fluid.** Somebody trains a network on two years of invoices to predict the amount due from the net amount, the tax rate and the discount. It is accurate to a tenth of a cent. What would you check before putting it into use, and what would you put into use?

<a id="checkpoint-fluid-solver"></a>
## Checkpoint

> **Checkpoint.** You can name two tests that need no test set and expose a model of the wrong shape. You can compute the largest possible speedup before you train. And when a model works, you ask what it learned.
