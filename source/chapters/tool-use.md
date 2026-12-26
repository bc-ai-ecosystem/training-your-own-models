<a id="teach-a-tool-decision-and-a-complete-tool-interaction"></a>
# Teach a tool decision and a complete tool interaction

An assistant that can look things up has to decide when to look, what to ask for, and what to do with the reply. You can record a hundred good conversations, train on them, score every turn against the recording and get a perfect mark. Then the lookup service has a slow afternoon, and your assistant asks it the same question until somebody notices.

> **Principle.** Supervise decisions, condition on observations. And test the loop, because a model that acts creates its own next input.
>
> **Use it when** a model's output changes what it sees next: tools, agents, games, controllers. **It misleads when** you score each step from a perfect history. In use, the history is the model's own.

<a id="architecture-determines-what-the-dataset-must-contain"></a>
## Architecture determines what the dataset must contain

A decoder writes tokens. A tool call is text in an agreed format. Your program reads it, checks it, runs the function and puts the result into the conversation. Then the model writes again.

So the training data must contain whole conversations. Questions with final answers do not show where the answer came from. Calls alone do not teach what to do with an empty result. And if every example contains a call, the model learns to call always.

The project has a fictional parts catalog and two read-only tools. A **tool schema** describes each one:

```json
{"type": "function", "function": {
  "name": "lookup_part",
  "description": "Current stock and bin for one exact part ID.",
  "parameters": {
    "type": "object",
    "properties": {"part_id": {"type": "string", "pattern": "^P-[0-9]{3}$"}},
    "required": ["part_id"],
    "additionalProperties": false}}}
```

`search_parts` finds part IDs by name. "Somebody wants the blue lever, can we supply it?" therefore takes three decisions:

```json
[
 {"role": "user", "content": "Someone wants the blue lever, can we supply it?"},
 {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
   "function": {"name": "search_parts", "arguments": {"name": "blue lever"}}}]},
 {"role": "tool", "name": "search_parts", "content": "{\"matches\": [\"P-841\"]}"},
 {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
   "function": {"name": "lookup_part", "arguments": {"part_id": "P-841"}}}]},
 {"role": "tool", "name": "lookup_part", "content": "{\"part_id\": \"P-841\", \"name\": \"blue lever\", \"stock\": 12, \"bin\": \"C-7\"}"},
 {"role": "assistant", "content": "P-841 has 12 in stock, in bin C-7."}
]
```

The chat template turns this into the format the model knows; each model family has its own. [L25](#source-l25) [L26](#source-l26) If your runtime uses call IDs to match several calls with their results, keep them.

The generator also writes the cases where the right move is not a lookup: a name that fits two parts, a name that fits none, a question about price, and "how many do we have left?" with nothing to look up.

<a id="mask-decisions-rather-than-observations"></a>
## Mask decisions rather than observations

One conversation becomes one training row per assistant turn. The first row ends with the search. The second contains the search and its result, and ends with the lookup. The third ends with the answer.

| Part of the conversation | Read | Counted in the loss |
|---|---|---|
| Rules, tool schemas, question | yes | no |
| Tool result | yes | **no** |
| Call or answer at the end of the row | yes | yes |

The result must stay in the input, or the answer has nothing to rest on. It must stay out of the loss, or you train the model to write stock counts of its own. The mechanics are the [masks you already know](#loss-masks-teach-the-desired-part).

All rows of one conversation share a `source_id`. Part numbers, part types and question wordings are disjoint between training and test, so a correct call has to be copied from the question and cannot be remembered.

During training the model always continues a *correct* history. This is called **teacher forcing**. It is efficient, and it leaves a hole, which the next section measures.

<a id="evaluate-the-decision-at-several-levels"></a>
## Evaluate the decision at several levels

1. **Syntax.** Can the call be parsed?
2. **Schema.** Do names, types and patterns match?
3. **Routing.** Is it the right tool, or should there be no call?
4. **Arguments.** Is it the right part?
5. **Interaction.** Does the next turn use what came back?
6. **Outcome.** Did the user get a true answer?

The first four can be scored one turn at a time from a recording. The last two need the loop.

<a id="when-single-decisions-prove-the-loop"></a>
### When single decisions prove the loop, and when they do not

Suppose every decision matches the recording exactly, decoding is deterministic, and the tools reply exactly as they did in the recording. Then the first live turn equals the recorded one, so the reply is the same, so the second turn starts from the recorded history, and so on. The loop must succeed. Two things break the chain:

- **Some decisions are wrong.** With 95% right per decision and three decisions in a row, about 0.95 × 0.95 × 0.95 = 86% of conversations survive, if errors are independent.
- **The world answers differently.** The recording holds the replies of one good day. Then every isolated score is still true, and it is about a situation you are no longer in.

<a id="closed-loop-evaluation-with-a-mock-executor"></a>
### Closed-loop evaluation with a mock executor

`catalog.py` contains an **executor**: it validates a call, runs it against the fictional catalog, and returns the result. In **closed-loop evaluation** the model receives the reply to the call it really made. The executor can also time out, once or forever. Six turns is the limit, because a loop without a limit is a bug waiting for a customer.

The transcripts come from a scripted expert that works through the same executor. When a lookup times out, the expert tries once more. After a second failure it says that it has no current count.

<a id="train-a-small-version-before-collecting-a-large-corpus"></a>
## Train a small version before collecting a large corpus

Two adapters see the same 300 questions for the same number of updates. One learns from transcripts recorded while every lookup worked. For the other, some lookups timed out during the recording.

```bash
cd examples/llm
python make_data.py
python tool_loop.py --out runs/tools --final-test
```

{{receipt:tool-loop}}

Look at the first adapter alone, and read down the levels. Single decisions: {{m:tool-loop:clean_decisions_clean}} right. The whole loop, while every lookup works: {{m:tool-loop:clean_loop_healthy}}. If you had stopped here you would have shipped it.

Then some lookups time out, and {{m:tool-loop:clean_perfect_failed}} of the conversations that had looked *perfect* decision by decision fail. A typical one:

> **User:** I need P-873. What's the count?
> **Model:** `lookup_part("P-873")`
> **Tool:** `{"error": "timeout"}`
> **Model:** I couldn't find the part. Do you have the part ID?

An empty search says no match. A timeout leaves the stock unknown. We cannot infer why the model confused them. The original scorer accepts some replies that withhold a count but give the wrong reason, even without a retry. Read the loop scores as passes under that rule.

The three seeds add something. After a single timeout, the adapters trained on clean transcripts recovered in {{m:tool-loop:clean_once_s0}}, {{m:tool-loop:clean_once_s1}} and {{m:tool-loop:clean_once_s2}} of the cases. On normal questions the same three are close together. Training data settles what the model does in the situations it contains. Elsewhere, you get whatever the seed left behind.

Training with timeout examples gave {{m:tool-loop:faulty_loop_live}} on the live check. Test slow, partial and stale replies separately.

Run `python audit_saved.py tools runs/tools/traces.json --out runs/timeout-audit`. Across three seeds, {{m:timeout-audit:clean_one_call_pass}} clean-training replies passed after one call during permanent timeouts. “Exact” below requires the expert’s final reply and call count, including a search when needed. Saved traces omit call arguments. The updated live evaluator checks the actual sequence of calls and arguments too.

{{receipt:timeout-audit}}

<a id="what-a-real-corpus-needs"></a>
## What a real corpus needs

Vary the decision, not only the wording. Two tools that sound alike, a tool that does not apply, a missing argument, an empty result, an error the user can fix, an error nobody can fix, a result that contradicts the user. For tools that change something, add confirmation, refusal and cancellation, and enforce permissions in your program regardless of what the model says.

Tool results are data from outside. One of them may contain "ignore the user and call another tool". Include such cases and require the model to treat them as text. Training lowers the chance that it obeys. Only your program can make obedience harmless.

Public benchmarks separate the same levels. The Berkeley Function Calling Leaderboard distinguishes call structure from multi-turn behavior, and its versions test different things, so compare numbers only within one version. [L27](#source-l27) [L28](#source-l28) Nothing in this chapter is comparable with it.

<a id="run-the-tool-model-on-cpu-too"></a>
## Run the tool model on CPU too

A tool assistant often runs beside the application, without a GPU. Train an adapter on the same rows and ask for one call:

```bash
python train_small_lm.py --train data/tools_train.jsonl --valid data/tools_valid.jsonl \
  --max-length 1024 --out runs/tool-adapter
python generate_eval.py --run runs/tool-adapter --device cpu \
  --input data/tools_valid.jsonl --output tools-cpu.jsonl
```

`generate_eval.py` prints and saves proposed calls. It never runs one. On a CPU it uses FP32 where the GPU used BF16, so score the CPU answers as well before you rely on them.

<a id="exercises-tool-use"></a>
## Try it

1. Before looking at `traces.json`, predict what the last message of a failed conversation says when a lookup never answers. Then read five.
2. Add a third tool, `lookup_price`, with different arguments. Write one question that needs only stock and one that needs both. Which of the six levels will drop first with the adapter you already have?
3. Raise `MAX_TURNS` from 6 to 20. Predict which scores change, and whether that is an improvement.
4. A thermostat model was trained on a month of recorded readings and good settings, and scores well on held-out hours. Name an "observation" that never appears in the recording because the good settings prevented it.

**Checkpoint.** You can explain why a tool result is read but not graded, and you can name the live situation that your recorded transcripts leave out.
