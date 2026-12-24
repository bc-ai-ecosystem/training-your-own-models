### Teach a tool decision and a complete tool interaction

**The last message.** Most readers expect an invented stock count. In our runs that happened, but the usual failure was milder and harder to notice: "I couldn't find the part. Do you have the part ID?", said to someone who had just typed it, or an apology without a second try. The reply is polite and blames the wrong thing. Now look at how the program scored such a reply when the lookup *never* works. It passes, because no count was stated. A rule that also asks for the true reason would be stricter, and you could write it.

**A third tool.** Schema validation comes first in the program: the executor and `parse_call` must know the new tool, or a perfect call is rejected as unknown. In the model, routing and the number of calls are at risk. It has only ever seen price questions refused, so expect a polite refusal although the tool now exists. The behavior you taught is out of date, not broken.

**Twenty turns.** Only conversations that hit the limit can change. If a service never answers, more turns mean more identical calls and the same missing answer. If it recovers late, some will now succeed. A higher limit hides a missing decision ("give up and say so") behind a larger bill.

**The thermostat.** For example, a room that has cooled to 12 °C, or a heater that is switched on and does not warm the room. The recorded controller never let the first happen, and the second was a fault. The model has no reason to do anything sensible in either, and held-out hours from the same good month cannot show it. Test it on a simulated house that reacts to its own settings.
