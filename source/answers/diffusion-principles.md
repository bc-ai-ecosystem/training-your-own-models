### Learn to turn noise into data

**1. By hand.** The mix is -0.4. Its distance is 0.9 from the mean for +1 (0.5) and 0.1 from the mean for -1 (-0.5). The likelihoods are 0.198 and 0.980, so the shares are 17% and 83%. The best guess is `0.17 - 0.83`, about -0.66. The noise that goes with it is `(-0.4 + 0.5 * 0.66) / 0.5 = -0.14`, and the velocity is `noise - original = 0.53`.

**2. Another target.** The difference is largest at very few steps. The first step starts almost at pure noise, where the original is 2% of the mix. To get the original from predicted noise you divide by that 0.02, so a small error becomes fifty times larger. With one step the distance to real points was {{m:diffusion-2d-noise:distance_1}}, against {{m:diffusion-2d:distance_1}} for velocity. With many steps each error can be corrected by the next guess, and at 64 steps the two were equally good: {{m:diffusion-2d-noise:distance_64}} and {{m:diffusion-2d:distance_64}}. These are single runs.

**3. Another schedule.** The mixtures in training changed, so did the velocity target, which depends on how fast the mix changes, and so did the sampler. The data and the form of the loss stayed the same. It works because both sides changed together: the distance at 64 steps was {{m:diffusion-2d-cosine:distance_64}}. In the `contract` run only the sampler changed.

**4. Other data.** The stock team needs the generative model, because it needs plausible days. The reporting team needs one number, and an ordinary regression gives it. Trained with squared error, the network answers with the average: about 110 items if buses come on half the days. That is a fair number for a yearly total and a bad description of any single day. For the stock rule it is useless, since the shelf must survive the days with 200.
