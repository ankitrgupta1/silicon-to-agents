"""Evals and LLMOps: checking quality, catching problems live, and picking a model.

Four small pieces, matching the topic page:

- **Eval runs.** Compare two runs of the same eval set (before and after a
  prompt or model change) case by case, and spot cases that flip.
- **Judge agreement.** Before trusting an LLM judge, compare its pass/fail
  verdicts with a human's. Raw agreement can look great while the judge
  misses most failures, so also report Cohen's kappa and how many of the
  human's failures the judge caught.
- **Code checks and guardrails.** Cheap rule-based checks on a clinical note
  (required sections, a dose for every medication, medications that never
  appear in the transcript) and a screen for instruction-like text in input.
  Each finding maps to an action: block, retry or flag.
- **Routing.** Expected cost, wait and bad-note rate when requests go to a
  small model, a big model, by a rule, through a cascade (small first, check,
  escalate on failure), or a hybrid (rule for obvious hard cases, cascade for
  the rest). A toy model, not measurements: plug in numbers from your own evals.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# --- eval runs --------------------------------------------------------------


def pass_rate(results: dict[str, bool]) -> float:
    return sum(results.values()) / len(results) if results else 0.0


def compare_runs(before: dict[str, bool], after: dict[str, bool]) -> dict:
    """Case-by-case comparison of two eval runs over the same case ids."""
    if set(before) != set(after):
        raise ValueError("both runs must cover the same cases")
    broke = sorted(c for c in before if before[c] and not after[c])
    fixed = sorted(c for c in before if not before[c] and after[c])
    return {"before": pass_rate(before), "after": pass_rate(after), "broke": broke, "fixed": fixed}


def flaky(repeats: dict[str, list[bool]]) -> list[str]:
    """Cases that both passed and failed across repeated runs of the same version."""
    return sorted(c for c, r in repeats.items() if any(r) and not all(r))


# --- judge agreement --------------------------------------------------------


@dataclass
class Agreement:
    both_pass: int
    both_fail: int
    judge_missed: int      # human failed it, judge passed it
    judge_false_alarm: int  # human passed it, judge failed it

    @property
    def n(self) -> int:
        return self.both_pass + self.both_fail + self.judge_missed + self.judge_false_alarm

    @property
    def raw(self) -> float:
        """Share of cases where judge and human gave the same verdict."""
        return (self.both_pass + self.both_fail) / self.n if self.n else 0.0

    @property
    def caught(self) -> float:
        """Share of the human's failures the judge also failed (recall on failures)."""
        fails = self.both_fail + self.judge_missed
        return self.both_fail / fails if fails else 1.0

    @property
    def kappa(self) -> float:
        """Cohen's kappa: agreement beyond what two raters would reach by chance."""
        n = self.n
        if not n:
            return 0.0
        p_judge_fail = (self.both_fail + self.judge_false_alarm) / n
        p_human_fail = (self.both_fail + self.judge_missed) / n
        chance = p_judge_fail * p_human_fail + (1 - p_judge_fail) * (1 - p_human_fail)
        return 1.0 if chance == 1 else (self.raw - chance) / (1 - chance)


def judge_agreement(judge: list[bool], human: list[bool]) -> Agreement:
    """Compare pass (True) / fail (False) verdicts on the same notes."""
    if len(judge) != len(human):
        raise ValueError("need one judge verdict per human verdict")
    pairs = list(zip(judge, human))
    return Agreement(
        both_pass=sum(j and h for j, h in pairs),
        both_fail=sum((not j) and (not h) for j, h in pairs),
        judge_missed=sum(j and not h for j, h in pairs),
        judge_false_alarm=sum((not j) and h for j, h in pairs),
    )


def expected_agreement(n: int, fail_rate: float, catch: float, false_alarm: float) -> Agreement:
    """Expected counts for a judge that catches ``catch`` of real failures and wrongly
    fails ``false_alarm`` of good notes, on ``n`` notes of which ``fail_rate`` are bad."""
    bad, good = n * fail_rate, n * (1 - fail_rate)
    return Agreement(both_pass=good * (1 - false_alarm), both_fail=bad * catch,
                     judge_missed=bad * (1 - catch), judge_false_alarm=good * false_alarm)


JUDGE_PROMPT = """You are checking a clinical note written from a visit transcript.

<transcript>
{transcript}
</transcript>

<note>
{note}
</note>

Question: does the note state anything that is not supported by the transcript?
Think it through first, quoting any unsupported statement. Then on the last line
write exactly PASS (nothing unsupported) or FAIL (something unsupported)."""


def parse_verdict(reply: str) -> bool | None:
    """Read PASS/FAIL from the judge's last non-empty line; None if it didn't follow the format."""
    lines = [ln.strip().upper() for ln in reply.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    return {"PASS": True, "FAIL": False}.get(lines[-1].strip(".*` "))


# --- code checks and guardrails ---------------------------------------------

REQUIRED_SECTIONS = ("Subjective", "Objective", "Assessment", "Plan")
_DOSE = re.compile(r"\d+(\.\d+)?\s*(mg|mcg|g|ml|units?|iu)\b", re.I)
_INSTRUCTION = re.compile(
    r"ignore (?:(?:all|any|the|your|my|previous|prior|above|earlier)\s+){1,3}(?:instructions|rules|prompt)"
    r"|disregard (the |your )?(system|previous|above)|you are now\b|new instructions:", re.I)


@dataclass
class Finding:
    check: str
    detail: str
    action: str   # "block", "retry" or "flag"


def screen_input(text: str) -> list[Finding]:
    """Input guardrail: instruction-like text in something that should be data."""
    m = _INSTRUCTION.search(text)
    return [Finding("prompt_injection", f"instruction-like text: {m.group(0)!r}", "block")] if m else []


def check_note(note: str, transcript: str, medications: list[str]) -> list[Finding]:
    """Output guardrail / code eval for a clinical note.

    ``medications`` are the drug names the note lists (in practice parsed from
    structured output). A drug never mentioned in the transcript is flagged
    for the doctor rather than blocked, because they review every note anyway.
    """
    found = []
    for s in REQUIRED_SECTIONS:
        if not re.search(rf"^\s*{s}\s*:", note, re.I | re.M):
            found.append(Finding("sections", f"missing section {s}", "retry"))
    for med in medications:
        # a dose must follow the drug's name within the same clause
        if not re.search(rf"{re.escape(med)}[^;,.\n]{{0,25}}?{_DOSE.pattern}", note, re.I):
            found.append(Finding("dose", f"{med} has no dose", "retry"))
        if med.lower() not in transcript.lower():
            found.append(Finding("unsupported_med", f"{med} is not in the transcript", "flag"))
    return found


# --- routing ----------------------------------------------------------------


@dataclass
class Model:
    cost: float      # per request, any unit
    seconds: float   # time to answer


@dataclass
class Routing:
    cost: float           # expected cost per request
    seconds: float        # expected wait per request
    bad: float            # expected share of final notes that are wrong
    to_big: float         # share of requests that end up calling the big model
    hard_seconds: float   # expected wait for the hardest case


SMALL = Model(cost=1.0, seconds=2.0)
BIG = Model(cost=10.0, seconds=6.0)
CHECK = Model(cost=0.1, seconds=0.3)
# Share of visits by number of medications, 0..10 (a made-up but plausible mix).
MEDS_MIX = [0.12, 0.16, 0.16, 0.14, 0.11, 0.09, 0.07, 0.05, 0.04, 0.03, 0.03]
STRATEGIES = ("small", "big", "rule", "cascade", "hybrid")


def small_fail(meds: int, midpoint: float = 6.0, width: float = 1.0) -> float:
    """Toy failure rate for the small model: low on simple visits, rising past ``midpoint`` meds."""
    return 0.03 + 0.92 / (1 + math.exp(-(meds - midpoint) / width))


def big_fail(meds: int) -> float:
    return 0.01 + 0.002 * meds


def route_one(strategy: str, meds: int, threshold: int = 5, recall: float = 0.7,
              false_alarm: float = 0.05, small: Model = SMALL, big: Model = BIG,
              check: Model = CHECK, midpoint: float = 6.0) -> tuple[float, float, float, float, float]:
    """Expected (cost, seconds, bad, p_big, worst_seconds) for one request with ``meds`` medications.

    ``bad`` is the chance the final note is wrong. In a cascade, the check
    decides whether to escalate: a wrong small-model note gets through when
    the check misses it (``1 - recall``); escalated notes get the big model's
    error rate. ``false_alarm`` sends good small-model notes up anyway.
    ``worst_seconds`` is the wait when things go the slow way: for a cascade,
    a request that escalates pays for the small model, the check and the big model.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    ps, pb = small_fail(meds, midpoint), big_fail(meds)
    if strategy == "big" or (strategy in ("rule", "hybrid") and meds >= threshold):
        return big.cost, big.seconds, pb, 1.0, big.seconds
    if strategy in ("small", "rule"):
        return small.cost, small.seconds, ps, 0.0, small.seconds
    # cascade: small, then a check; escalate what the check fails
    esc = ps * recall + (1 - ps) * false_alarm
    cost = small.cost + check.cost + esc * big.cost
    secs = small.seconds + check.seconds + esc * big.seconds
    bad = ps * (1 - recall) + esc * pb
    return cost, secs, bad, esc, small.seconds + check.seconds + big.seconds


def route(strategy: str, mix: list[float] = MEDS_MIX, **kw) -> Routing:
    """Expected results over a mix of visits (``mix[m]`` = share with m medications)."""
    total = sum(mix)
    acc = [0.0, 0.0, 0.0, 0.0]
    for m, w in enumerate(mix):
        for i, v in enumerate(route_one(strategy, m, **kw)[:4]):
            acc[i] += w / total * v
    hard = route_one(strategy, len(mix) - 1, **kw)[4]
    return Routing(cost=acc[0], seconds=acc[1], bad=acc[2], to_big=acc[3], hard_seconds=hard)


def compare_routing(**kw) -> dict[str, Routing]:
    return {s: route(s, **kw) for s in STRATEGIES}


def failure_by_meds(n: int = 11, midpoint: float = 6.0) -> list[float]:
    """What a per-difficulty eval of the small model would show (the toy curve)."""
    return [small_fail(m, midpoint) for m in range(n)]


def suggest_threshold(fail_rates: list[float], max_fail: float = 0.2) -> int:
    """Lowest medication count at which the small model's measured failure rate passes ``max_fail``."""
    for m, f in enumerate(fail_rates):
        if f > max_fail:
            return m
    return len(fail_rates)
