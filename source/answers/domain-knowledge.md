### Teach domain conventions without turning weights into a database

**Old record, two records.** The old record agrees with the strong model's memory, so the answer comes out right for the wrong reason: {{m:facts-in-weights:strong_record_before}} in our run. That is why a test in which prompt and memory agree tells you nothing about which one was used. Two dated records are harder. We have not run it, but a model that already ignores one plain record has little reason to respect a date. If your assistant needs dates, choose the current record in your program and show the model only that one. It is a one-line query, and it does not guess.

**Train the new warehouse too.** Expect the new bins to win where the old ones used to, some old ones to come back under unusual wordings, and the loss on ordinary sentences to rise again, because you have just trained longer on nothing but warehouse pages. This is a prediction, not a result from our runs. Now suppose it works perfectly. You have repaired today's stock list with a training run, and the next part moves this afternoon.

**Ten facts.** There is no key for this one. A useful check: for each fact marked "may change", find who changes it and where they write it down. That place is what the assistant should read. If no such place exists, a model will not fix it.

**The bridge.** How distance, road type and time of day relate to delivery time is the convention. The closed bridge is a fact, and the model has quietly folded it into its idea of those addresses. Feed it in as an input, for example a route length computed on today's map, and train on periods with and without the closure so that the input has something to explain.
