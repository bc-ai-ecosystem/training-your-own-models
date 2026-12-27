<a id="read-the-ticket"></a>
# What did the missing dash cost?

The manual prints P-170. A customer types P170. Should you teach the search model more about printers, or teach the program how the catalog numbers work?

> **Principle.** Separate an exact identifier from a description. Test the route for each and the case where you cannot tell.
>
> **Use it when** a catalog has unique keys with known spellings. **It misleads when** the number names a family, or a customer quotes the wrong number.

<a id="what-do-you-know-already"></a>
## What do you already know?

“A pale line runs top to bottom through my copies.” You need to find a matching description. “Which instructions cover P170?” gives you a different piece of evidence. If the catalog accepts either spelling, insert the dash after the letter and look for P-170. Article A01 is the only entry with that code. Its symptom mentions a faint vertical band.

Now try “P170 or P171?” Sorting two articles by similarity cannot tell you which machine is on the bench. Ask.

<a id="three-ticket-types"></a>
## Three tickets for each article

Keep the 24 articles from {{ch:retrieval}}. For each, write a new description in everyday words, a ticket with its code and a short message with the dash removed. The two code templates add the same surrounding words across articles. Change those words again for the test. Search the article text only.

Count **firsts** when the intended article comes first. A **shortlist hit** means it appears anywhere in the first three. Require at least 20 shortlist hits of each kind, no drop in plain firsts and at least three more firsts overall than MiniLM [U37](#source-u37).

```sh
python examples/workshops/walk.py search --pause
```

| Validation round | Plain firsts | Dashed firsts | Compact firsts |
|---|---|---|---|
| 1. MiniLM | {{m:workshop-search:v1_plain1}} | {{m:workshop-search:v1_ticket1}} | {{m:workshop-search:v1_compact1}} |
| 2. Word overlap | {{m:workshop-search:v2_plain1}} | {{m:workshop-search:v2_ticket1}} | {{m:workshop-search:v2_compact1}} |
| 3. Vote by rank | {{m:workshop-search:v3_plain1}} | {{m:workshop-search:v3_ticket1}} | {{m:workshop-search:v3_compact1}} |
| 4. Add a quarter of the word score | {{m:workshop-search:v4_plain1}} | {{m:workshop-search:v4_ticket1}} | {{m:workshop-search:v4_compact1}} |
| 7. Look up dashed keys | {{m:workshop-search:v7_plain1}} | {{m:workshop-search:v7_ticket1}} | {{m:workshop-search:v7_compact1}} |
| 8. Accept either spelling | {{m:workshop-search:v8_plain1}} | {{m:workshop-search:v8_ticket1}} | {{m:workshop-search:v8_compact1}} |
| 9. Restore the quarter vote on plain text | {{m:workshop-search:v9_plain1}} | {{m:workshop-search:v9_ticket1}} | {{m:workshop-search:v9_compact1}} |

Word overlap put {{m:workshop-search:v2_ticket3}} dashed answers on the shortlist. It rarely put the right one first. Equal votes by rank hurt ordinary questions. A small word vote helped some firsts. Giving the word score full weight or switching at a minimum score of 0.30 still left compact tickets behind.

<a id="promote-a-catalog-hit"></a>
## Promote a catalog hit

In `lookup.py`, accept a single letter followed by an optional dash and three digits. Ignore case. Promote one known code above the ranked results. An unknown code or two different codes calls for clarification. With no recognized pattern, continue to search. Try the guard tests separately. The scored tickets all have valid keys.

```sh
python -m unittest discover -s examples/workshops
python examples/workshops/walk.py search --final-test
```

Round 9 added a plain first on validation but took plain shortlist hits from {{m:workshop-search:v8_plain3}} to {{m:workshop-search:v9_plain3}}. We chose firsts once the shortlist floor was met. Keep round 8 as a control. Does that extra vote pay for itself on new wording?

{{receipt:workshop-search}}

The extra first vanished. Use the simpler lookup with MiniLM for ordinary text if choosing between these two on this evidence. Both returned {{m:workshop-search:t9_plain3}} plain answers in the first three. Neither can tell whether the person copied the number correctly. This tests ranking. Both indexes were built even for the controls, so the timings cannot tell you how much work a lookup would save.

<a id="dash-try"></a>
## Try it

1. Predict how the guard handles “P170 and P-170”. Compare it with “P170 and P171”.
2. Predict which lookup variant you would pick if the only goal after clearing the floors were plain shortlist hits. Use validation.
3. A bird recording has a band number in its file name. Predict what goes wrong if the recorder picked up two birds. Propose a guard.

<a id="dash-check"></a>
## Checkpoint

You can decide when to use a key, when to search descriptions and when to ask which item the person meant.
