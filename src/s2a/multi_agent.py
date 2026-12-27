"""Multi-agent systems and A2A, as small runnable models.

Four ideas, each a function you can poke at:

1. **Which shape?** One step is a tool. Many independent reading steps go to helper
   agents under a lead. Fixed stages with different skills make a pipeline. A
   conversation that changes owner is a handoff. Work done by someone else's agent
   goes over A2A. :func:`choose_shape`.
2. **Why helpers?** Each helper reads in its own context and hands back a short
   finding, so the lead's context stays small and the reading runs in parallel.
   :func:`run_single` vs :func:`run_lead`.
3. **Why only one writer?** Writers working in parallel make small hidden choices
   that clash. :func:`parallel_write`.
4. **A2A in miniature** (spec v1.0): fetch the other agent's Agent Card, send a
   message, follow the task through its states (including a pause for input), and
   collect the result as an artifact. :class:`InsurerAgent`, :func:`a2a_walkthrough`.

The numbers are a toy (one tool call per source, fixed seconds per model call) so
the shapes are easy to see. They are not measurements.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------- 1. shapes

SHAPES = {
    "tool": "One step with a clear input and output: give the agent a tool, not another agent.",
    "single_agent": "Steps depend on each other or write to one shared thing: keep one agent with one context.",
    "lead_helpers": "Many independent steps with lots of reading: a lead hands each to a helper with its own "
                    "context; helpers return short findings; the lead alone writes.",
    "pipeline": "Fixed stages in a fixed order, each needing different instructions or tools: "
                "pass the work along, usually in plain code.",
    "handoff": "The conversation itself moves to a specialist, who now owns it: hand off with the history.",
    "a2a": "The work is done by another organisation's agent, behind its own walls: send it the task over A2A.",
}


@dataclass(frozen=True)
class Task:
    """What you know about a job before choosing a shape."""

    name: str
    steps: int = 1                  # roughly how many tool calls or sub-jobs
    reads_a_lot: bool = False       # each step reads big documents or many results
    independent: bool = False       # steps don't need each other's results
    writes_shared: bool = False     # the steps would edit one shared thing (a note, a codebase)
    fixed_stages: bool = False      # stages always run in the same order
    owner_changes: bool = False     # the user should now talk to a different specialist
    other_org: bool = False         # another organisation's agent does the work


def choose_shape(task: Task) -> tuple[str, str]:
    """Return ``(shape, reason)`` using the rules of thumb from the page.

    Order matters: whose system it is decides first, then size, then how the steps relate.
    """
    if task.other_org:
        return "a2a", SHAPES["a2a"]
    if task.steps <= 1:
        return "tool", SHAPES["tool"]
    if task.owner_changes:
        return "handoff", SHAPES["handoff"]
    if task.fixed_stages and not task.independent:
        return "pipeline", SHAPES["pipeline"]
    if task.independent and task.reads_a_lot:
        return "lead_helpers", SHAPES["lead_helpers"]
    return "single_agent", SHAPES["single_agent"]


EXAMPLE_TASKS = [
    (Task("Look up today's dose of a drug", steps=1), "tool"),
    (Task("Gather meds, labs, imaging and ward notes for a discharge pack", steps=6, reads_a_lot=True,
          independent=True), "lead_helpers"),
    (Task("Write the discharge letter from the findings", steps=4, writes_shared=True), "single_agent"),
    (Task("Transcribe, then draft the note, then check it", steps=3, fixed_stages=True), "pipeline"),
    (Task("Patient asks about a bill halfway through a clinical chat", steps=3, owner_changes=True), "handoff"),
    (Task("Get prior authorisation from the insurer", steps=5, other_org=True), "a2a"),
    (Task("Fix a bug across three files", steps=8, reads_a_lot=True, writes_shared=True), "single_agent"),
]

# ----------------------------------------------------------------------------- 2. helpers vs one agent

LEAD_SYSTEM = 1800      # lead's system prompt + tool definitions, tokens
TASK_TOKENS = 120       # the request itself
HELPER_SYSTEM = 700     # a helper's own system prompt + its tools
BRIEF = 400             # objective, output format, tools and sources, boundaries
PLAN = 300              # the lead's written plan
FINDING = 250           # what a helper hands back per source it read
LETTER = 900            # the final written output
SECONDS_PER_CALL = 5    # one model call (toy)

# The discharge-pack example: (key, what it is, tokens if read in full)
SOURCES = [
    ("pharmacy", "Medication history", 5200),
    ("labs", "Lab results, last 3 days", 7400),
    ("imaging", "Chest X-ray and CT reports", 3900),
    ("notes", "Ward nursing notes", 9800),
    ("consult", "Cardiology consult", 4300),
    ("vitals", "Vitals chart", 6100),
]


@dataclass
class Call:
    """One model call: who made it, when, and how big its context was."""

    agent: str
    start: int
    end: int
    context: int
    label: str


@dataclass
class Run:
    shape: str
    calls: list[Call] = field(default_factory=list)

    @property
    def seconds(self) -> int:
        return max(c.end for c in self.calls)

    @property
    def model_calls(self) -> int:
        return len(self.calls)

    def peak_context(self, agent: str | None = None) -> int:
        return max(c.context for c in self.calls if agent is None or c.agent == agent)

    @property
    def tokens_processed(self) -> int:
        """Input tokens summed over every call (no prefix cache): each call re-reads its context."""
        return sum(c.context for c in self.calls)

    def summary(self) -> dict:
        return {"shape": self.shape, "seconds": self.seconds, "model_calls": self.model_calls,
                "peak_context": self.peak_context(), "lead_peak_context": self.peak_context("lead"),
                "tokens_processed": self.tokens_processed}


def run_single(sources=SOURCES) -> Run:
    """One agent reads every source into its own context, one call per source, then writes."""
    run, t, ctx = Run("single"), 0, LEAD_SYSTEM + TASK_TOKENS
    for key, _, size in sources:
        run.calls.append(Call("lead", t, t + SECONDS_PER_CALL, ctx, f"read {key}"))
        t, ctx = t + SECONDS_PER_CALL, ctx + size
    run.calls.append(Call("lead", t, t + SECONDS_PER_CALL, ctx, "write letter"))
    return run


def assign(sources, helpers: int) -> list[list]:
    """Round-robin the sources over the helpers (the lead's plan)."""
    if helpers < 1:
        raise ValueError("need at least one helper")
    groups = [[] for _ in range(min(helpers, len(sources)))]
    for i, s in enumerate(sources):
        groups[i % len(groups)].append(s)
    return groups


def run_lead(sources=SOURCES, helpers: int = 3) -> Run:
    """A lead plans, helpers read in parallel in their own contexts and return short findings,
    and the lead alone writes from the findings."""
    groups = assign(sources, helpers)
    run = Run(f"lead+{len(groups)}")
    lead_ctx = LEAD_SYSTEM + TASK_TOKENS
    run.calls.append(Call("lead", 0, SECONDS_PER_CALL, lead_ctx, "plan"))
    lead_ctx += PLAN
    start, finished, findings = SECONDS_PER_CALL, [], 0
    for h, group in enumerate(groups, 1):
        name, t, ctx = f"helper {h}", start, HELPER_SYSTEM + BRIEF
        for key, _, size in group:
            run.calls.append(Call(name, t, t + SECONDS_PER_CALL, ctx, f"read {key}"))
            t, ctx = t + SECONDS_PER_CALL, ctx + size
        run.calls.append(Call(name, t, t + SECONDS_PER_CALL, ctx, "report findings"))
        finished.append(t + SECONDS_PER_CALL)
        findings += FINDING * len(group)
    t = max(finished)
    run.calls.append(Call("lead", t, t + SECONDS_PER_CALL, lead_ctx + findings, "write letter"))
    return run


def compare(sources=SOURCES, helpers: int = 3) -> dict:
    """Side by side: one agent vs a lead with helpers."""
    return {"single": run_single(sources).summary(), "lead": run_lead(sources, helpers).summary()}

# ----------------------------------------------------------------------------- 3. one writer

# Small decisions every writer makes, and the options a writer might pick on its own.
DECISIONS = {
    "date format": ["2026-12-24", "24 Dec 2026", "12/24/2026"],
    "drug names": ["generic (amlodipine)", "brand (Norvasc)"],
    "units": ["mg", "milligrams"],
    "reading level": ["plain words for the patient", "clinical terms"],
    "headings": ["SOAP headings", "free paragraphs"],
}
LETTER_PARTS = ["medications", "test results", "follow-up plan", "warning signs"]


def _pick(writer: str, decision: str) -> str:
    """A writer's own default for one decision (stable, so tests and the widget agree)."""
    options = DECISIONS[decision]
    digest = hashlib.sha256(f"{writer}|{decision}".encode()).digest()
    return options[digest[0] % len(options)]


def parallel_write(parts=LETTER_PARTS, writers: int | None = None, shared_spec: dict | None = None) -> dict:
    """Split a letter's parts over ``writers`` agents working in parallel.

    Each writer makes every small decision itself unless ``shared_spec`` fixes it.
    Returns the choice per part and decision, and which decisions clash.
    One writer (``writers=1``) can't clash with itself.
    """
    shared_spec = shared_spec or {}
    writers = len(parts) if writers is None else writers
    owner = {p: f"writer {i % writers + 1}" for i, p in enumerate(parts)}
    choices = {p: {d: shared_spec.get(d, _pick(owner[p], d)) for d in DECISIONS} for p in parts}
    clashes = [d for d in DECISIONS if len({choices[p][d] for p in parts}) > 1]
    return {"owner": owner, "choices": choices, "clashes": clashes}

# ----------------------------------------------------------------------------- 4. A2A

A2A_VERSION = "1.0"
CARD_PATH = "/.well-known/agent-card.json"
TERMINAL = {"TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"}
INTERRUPTED = {"TASK_STATE_INPUT_REQUIRED", "TASK_STATE_AUTH_REQUIRED"}

INSURER_CARD = {
    "name": "Northwind Health prior-authorisation agent",
    "description": "Decides prior-authorisation requests for Northwind Health members.",
    "version": "2.3.0",
    "supportedInterfaces": [{"url": "https://agents.northwind.example/a2a", "protocolBinding": "JSONRPC",
                             "protocolVersion": A2A_VERSION}],
    "capabilities": {"streaming": True, "pushNotifications": True},
    "securitySchemes": {"oauth": {"oauth2SecurityScheme": {"flows": {"clientCredentials": {
        "tokenUrl": "https://auth.northwind.example/token", "scopes": {"prior-auth": "Submit requests"}}}}}},
    "securityRequirements": [{"schemes": {"oauth": {"list": ["prior-auth"]}}}],
    "defaultInputModes": ["text/plain", "application/json"],
    "defaultOutputModes": ["application/json"],
    "skills": [{
        "id": "prior-authorization",
        "name": "Prior authorisation",
        "description": "Checks a requested procedure against the member's plan and returns approved, "
                       "denied or more information needed.",
        "tags": ["insurance", "prior-auth"],
        "examples": ["Is a cardiac MRI for member 88231 covered?"],
    }],
}

REQUIRED_CARD_FIELDS = ["name", "description", "supportedInterfaces", "version", "capabilities",
                        "defaultInputModes", "defaultOutputModes", "skills"]


def validate_card(card: dict) -> list[str]:
    """Problems with an Agent Card (empty list = fine), for the fields v1.0 marks required."""
    problems = [f"missing {f}" for f in REQUIRED_CARD_FIELDS if f not in card]
    for i, iface in enumerate(card.get("supportedInterfaces", [])):
        for f in ("url", "protocolBinding", "protocolVersion"):
            if f not in iface:
                problems.append(f"supportedInterfaces[{i}] missing {f}")
    for i, skill in enumerate(card.get("skills", [])):
        for f in ("id", "name", "description", "tags"):
            if f not in skill:
                problems.append(f"skills[{i}] missing {f}")
    return problems


def _text(message: dict) -> str:
    return " ".join(p.get("text", "") for p in message.get("parts", []))


def _data(message: dict) -> dict:
    out: dict = {}
    for p in message.get("parts", []):
        out.update(p.get("data", {}))
    return out


class InsurerAgent:
    """Someone else's agent, seen only through A2A. Its rules and data stay private.

    Toy policy: a cardiac MRI needs a diagnosis code; with one, it's approved.
    """

    def __init__(self):
        self.tasks: dict[str, dict] = {}

    def get(self, path: str) -> dict:
        if path != CARD_PATH:
            raise KeyError(path)
        return INSURER_CARD

    def _status(self, task: dict, state: str, text: str | None = None) -> None:
        msg = None if text is None else {"messageId": f"m-{len(task['history']) + 1}", "role": "ROLE_AGENT",
                                         "parts": [{"text": text}], "taskId": task["id"]}
        task["status"] = {"state": state, **({"message": msg} if msg else {})}
        task["log"].append(state)
        if msg:
            task["history"].append(msg)

    def send_message(self, request: dict) -> dict:
        """JSON-RPC ``SendMessage``: start a task, or continue one that asked for input."""
        msg = request["params"]["message"]
        task_id = msg.get("taskId")
        if task_id is None:
            task_id = f"task-{len(self.tasks) + 1}"
            task = {"id": task_id, "contextId": msg.get("contextId", "ctx-1"), "history": [], "artifacts": [],
                    "log": []}
            self.tasks[task_id] = task
            self._status(task, "TASK_STATE_SUBMITTED")
        else:
            task = self.tasks[task_id]
            if task["status"]["state"] in TERMINAL:
                raise ValueError("task already finished")
        task["history"].append(msg)
        self._status(task, "TASK_STATE_WORKING")
        facts: dict = {}
        for m in task["history"]:
            if m["role"] == "ROLE_USER":
                facts.update(_data(m))
        if "mri" not in (" ".join(_text(m) for m in task["history"] if m["role"] == "ROLE_USER")).lower():
            self._status(task, "TASK_STATE_REJECTED", "This agent only handles cardiac MRI requests.")
        elif "diagnosisCode" not in facts:
            self._status(task, "TASK_STATE_INPUT_REQUIRED", "Which diagnosis code supports this request?")
        else:
            task["artifacts"].append({"artifactId": "decision-1", "name": "decision",
                                      "parts": [{"data": {"decision": "approved", "reference": "PA-55120",
                                                          "validDays": 30}}]})
            self._status(task, "TASK_STATE_COMPLETED", "Approved. Reference PA-55120, valid 30 days.")
        public = copy.deepcopy({k: v for k, v in task.items() if k != "log"})   # a snapshot, not a live view
        return {"jsonrpc": "2.0", "id": request["id"], "result": {"task": public}}


def a2a_walkthrough(include_code: bool = True) -> list[dict]:
    """The messages of one prior-authorisation request, in order.

    Each step: ``{"from", "to", "what", "body"}``. With ``include_code=False`` the clinic
    forgets the diagnosis code and the task stays paused in INPUT_REQUIRED.
    """
    insurer, steps = InsurerAgent(), []
    card = insurer.get(CARD_PATH)
    steps.append({"from": "clinic agent", "to": "insurer", "what": f"GET {CARD_PATH}", "body": None})
    steps.append({"from": "insurer", "to": "clinic agent", "what": "Agent Card",
                  "body": {k: card[k] for k in ("name", "supportedInterfaces", "skills")}})
    first = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {
        "messageId": "c-1", "role": "ROLE_USER", "contextId": "ctx-1",
        "parts": [{"text": "Prior authorisation for a cardiac MRI."},
                  {"data": {"memberId": "88231", "procedure": "cardiac MRI"}}]}}}
    steps.append({"from": "clinic agent", "to": "insurer", "what": "SendMessage", "body": first})
    reply = insurer.send_message(first)
    steps.append({"from": "insurer", "to": "clinic agent", "what": reply["result"]["task"]["status"]["state"],
                  "body": reply})
    task = reply["result"]["task"]
    if task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED" and include_code:
        second = {"jsonrpc": "2.0", "id": 2, "method": "SendMessage", "params": {"message": {
            "messageId": "c-2", "role": "ROLE_USER", "contextId": "ctx-1", "taskId": task["id"],
            "parts": [{"text": "Diagnosis code attached."}, {"data": {"diagnosisCode": "I50.9"}}]}}}
        steps.append({"from": "clinic agent", "to": "insurer", "what": "SendMessage (same task)", "body": second})
        reply = insurer.send_message(second)
        steps.append({"from": "insurer", "to": "clinic agent",
                      "what": reply["result"]["task"]["status"]["state"], "body": reply})
    return steps


def state_log(steps: list[dict]) -> list[str]:
    """The task states the clinic saw, in order."""
    return [s["what"] for s in steps if s["what"].startswith("TASK_STATE_")]


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(compare(), indent=2))
    for s in a2a_walkthrough():
        print(s["from"], "->", s["to"], ":", s["what"])
