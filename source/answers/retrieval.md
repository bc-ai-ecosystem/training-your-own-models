### Project: make related text easy to retrieve

**By hand.** Up. The row becomes 0.60, 0.00, 1.00, 0.90. At scale 5 the exponentials are 20.09, 1, 148.41 and 90.02, so the right document gets 148.41 / 259.52 = 0.572 and the loss rises from 0.133 to 0.559. The vectors have not changed. The exam got harder.

**Same pairs, tiny batches.** Nearly, and not quite: our three seeds averaged {{m:tiny-encoder-batch-4:val}} on validation, against {{m:tiny-encoder:val}}. Sixteen times as many updates make up for most of the missing negatives on this easy task. Three negatives per question will rarely include the one document that is really confusing, so the last mistakes take longest to show up in the loss.

**The songs.** Clips from two versions of one song, a remix or a live recording, are false negatives if they count as different songs. So are two songs built on the same sample, if you would call those related. The vectors learn to ignore whatever changes within a song: which part of it is playing, whether anyone is singing at that moment. They may well keep the band's sound and the recording quality, since these help to tell songs apart. If you wanted "same mood", you have trained something else.

**One answer.** MiniLM puts {{m:help-search:mini_plain_first}} of 24 first. It needs at least 22. Add Biscuit to the list of nicknames and swap it for the real name before searching, or add the word to the text of its articles and rebuild those vectors. Both work at once and both can be undone. Retrain later when people also describe the machine's problems in words that neither the list nor the articles contain. That takes real questions, and on Monday you have none.
