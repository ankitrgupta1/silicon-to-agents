"""Context engineering: what the model sees on each call, and what it costs.

Two halves:

- **Messages.** The chat-completions message list an app sends when the
  model calls a tool: build it, append to it, stub out old tool results,
  and measure how much of the front matches the previous request (that is
  what a prefix cache can reuse).
- **Simulation.** A token-count model of a long agent run. Each lap the
  model makes one tool call and gets one result back; the whole list is
  re-sent. Compare strategies for keeping the list small (none, clearing
  old tool results in batches or every turn, summarising) and see the
  effect on context size, cache hits and cost.

The message shapes follow the OpenAI / Azure OpenAI chat-completions format:
an assistant message carries ``tool_calls`` (each with an ``id``), and each
result goes back as a ``{"role": "tool", "tool_call_id": ..., "content": ...}``
message. Other APIs use different field names for the same idea.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

# --- messages ---------------------------------------------------------------


def tool_schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """A tool definition as the model is shown it: name, purpose, inputs. No code."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def assistant_tool_call(call_id: str, name: str, arguments: dict) -> dict:
    """The assistant message a model returns when it wants a tool (no text, just the call)."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }


def tool_result(call_id: str, result) -> dict:
    """The message an app sends back with a tool's output. Three fields."""
    content = result if isinstance(result, str) else json.dumps(result)
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def wants_tool(message: dict) -> bool:
    """True if a model's reply asks for a tool (finish_reason would be 'tool_calls')."""
    return bool(message.get("tool_calls"))


def validate_history(messages: list[dict]) -> list[str]:
    """Check the rule APIs enforce: every tool call is answered by a tool message with its id,
    straight after the assistant message that asked for it. Returns a list of problems."""
    problems, i = [], 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "tool":
            problems.append(f"message {i}: tool result {m.get('tool_call_id')!r} has no matching call before it")
            i += 1
            continue
        if wants_tool(m):
            ids = [c["id"] for c in m["tool_calls"]]
            j, seen = i + 1, []
            while j < len(messages) and messages[j].get("role") == "tool":
                seen.append(messages[j].get("tool_call_id"))
                j += 1
            for cid in ids:
                if cid not in seen:
                    problems.append(f"message {i}: tool call {cid!r} has no result")
            for cid in seen:
                if cid not in ids:
                    problems.append(f"message {i}: unexpected tool result {cid!r}")
            i = j
            continue
        i += 1
    return problems


def shared_prefix(previous: list[dict], current: list[dict]) -> int:
    """How many leading messages are identical. A prefix cache can reuse only these."""
    n = 0
    for a, b in zip(previous, current):
        if a != b:
            break
        n += 1
    return n


def stub_tool_results(messages: list[dict], keep: int = 3, note: str = "[cleared: {summary}]",
                      summaries: dict[str, str] | None = None) -> list[dict]:
    """Return a copy with all but the last ``keep`` tool results replaced by a short stub.

    The message and its ``tool_call_id`` stay, so the history is still valid;
    only the content shrinks. ``summaries`` can give a pointer per call id
    (a file path, a URL, "notes for patient 42") so the data can be fetched again.
    """
    out = copy.deepcopy(messages)
    idx = [i for i, m in enumerate(out) if m.get("role") == "tool"]
    for i in idx[: max(0, len(idx) - keep)]:
        cid = out[i]["tool_call_id"]
        summary = (summaries or {}).get(cid, "earlier tool result, call again if needed")
        out[i]["content"] = note.format(summary=summary)
    return out


def walkthrough() -> list[list[dict]]:
    """The example from the page: the request a clinical app sends on each call.

    Returns three message lists: call 1, call 2 (after running the tool) and
    call 3 (after the doctor's follow-up). Each is the previous one with new
    messages appended at the bottom.
    """
    system = {"role": "system", "content": "You are a clinical assistant. Be concise and cite the visit date."}
    user = {"role": "user", "content": "Summarise patient 42's last visit."}
    call = assistant_tool_call("call_1", "get_patient_notes", {"patient_id": 42})
    result = tool_result("call_1", {"patient_id": 42, "visit": "2026-12-10",
                                    "complaint": "chest pain on exertion",
                                    "plan": "ECG normal; stress test booked; follow up in 2 weeks"})
    answer = {"role": "assistant", "content": "Visit on 10 Dec 2026: chest pain on exertion. ECG normal; "
                                              "stress test booked, follow-up in two weeks."}
    follow_up = {"role": "user", "content": "Has a stress test been done before?"}
    call1 = [system, user]
    call2 = call1 + [call, result]
    call3 = call2 + [answer, follow_up]
    return [call1, call2, call3]


WALKTHROUGH_TOOLS = [tool_schema(
    "get_patient_notes", "Fetch the notes from a patient's most recent visit.",
    {"patient_id": {"type": "integer", "description": "The patient's ID"}}, ["patient_id"])]


# --- simulation -------------------------------------------------------------

STRATEGIES = ("none", "clear", "clear_every_turn", "compact")


@dataclass
class Step:
    context: int      # input tokens sent on this call
    cached: int       # tokens that matched the previous request's prefix
    fresh: int        # tokens that had to be processed (prefill) this call
    event: str = ""   # "cleared", "compacted" or ""


@dataclass
class Run:
    steps: list[Step] = field(default_factory=list)

    @property
    def total_input(self) -> int:
        return sum(s.context for s in self.steps)

    @property
    def total_fresh(self) -> int:
        return sum(s.fresh for s in self.steps)

    @property
    def total_cached(self) -> int:
        return sum(s.cached for s in self.steps)

    @property
    def peak_context(self) -> int:
        return max((s.context for s in self.steps), default=0)

    @property
    def hit_rate(self) -> float:
        return self.total_cached / self.total_input if self.total_input else 0.0

    def cost(self, price_input: float, price_cached: float) -> float:
        """Input cost in dollars, with prices per million tokens."""
        return (self.total_fresh * price_input + self.total_cached * price_cached) / 1e6


def simulate_agent(steps: int = 40, prefix: int = 6000, question: int = 200, call: int = 60,
                   result: int = 3000, strategy: str = "none", trigger: int = 50_000, keep: int = 3,
                   stub: int = 30, summary: int = 2000, volatile_top: bool = False) -> Run:
    """Token-count model of an agent run.

    The context is a list of blocks: a stable prefix (system prompt and tool
    definitions), the user's question, then for each lap an assistant tool
    call (``call`` tokens) and a tool result (``result`` tokens). Every call
    re-sends the whole list. A call's cached tokens are the leading blocks
    that are identical to the previous request; the rest is fresh prefill.

    Strategies, applied before a call when the context exceeds ``trigger``:

    - ``none``: let it grow.
    - ``clear``: replace every tool result except the last ``keep`` with a
      ``stub``-token placeholder, all in one batch. Breaks the cache once,
      from the first edited block.
    - ``clear_every_turn``: the same, but whenever any old result is still
      full size (ignores ``trigger``). Edits the middle every lap, so the
      cache breaks every lap.
    - ``compact``: replace everything after the question, except the last
      ``keep`` laps, with a ``summary``-token note. (The summarising call
      itself is not counted.)

    ``volatile_top`` puts something that changes every call (a timestamp) at
    the very start, so nothing is ever cached.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if steps < 1 or keep < 0:
        raise ValueError("need steps >= 1 and keep >= 0")

    # A block is (key, tokens). Identical key and tokens means an identical block.
    blocks: list[tuple[str, int]] = [("prefix", prefix), ("question", question)]
    previous: list[tuple[str, int]] = []
    run = Run()
    for i in range(steps):
        event = ""
        size = sum(t for _, t in blocks)
        result_idx = [j for j, (k, t) in enumerate(blocks) if k.startswith("result") and t > stub]
        if strategy == "clear" and size > trigger and len(result_idx) > keep:
            for j in result_idx[: len(result_idx) - keep]:
                blocks[j] = (blocks[j][0] + ":stub", stub)
            event = "cleared"
        elif strategy == "clear_every_turn" and len(result_idx) > keep:
            for j in result_idx[: len(result_idx) - keep]:
                blocks[j] = (blocks[j][0] + ":stub", stub)
            event = "cleared"
        elif strategy == "compact" and size > trigger:
            laps = [j for j, (k, _) in enumerate(blocks) if k.startswith("call")]
            if len(laps) > keep:
                cut = laps[-keep] if keep else len(blocks)
                blocks = blocks[:2] + [(f"summary{i}", summary)] + blocks[cut:]
                event = "compacted"

        sent = list(blocks)
        if volatile_top:
            sent = [(f"time{i}", 20)] + sent
        context = sum(t for _, t in sent)
        cached = 0
        for a, b in zip(previous, sent):
            if a != b:
                break
            cached += b[1]
        run.steps.append(Step(context, cached, context - cached, event))
        previous = sent
        blocks += [(f"call{i}", call), (f"result{i}", result)]
    return run


def compare_strategies(**kwargs) -> dict[str, Run]:
    """Run every strategy with the same settings."""
    return {s: simulate_agent(strategy=s, **kwargs) for s in STRATEGIES}
