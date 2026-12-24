"""Runs a plan: step by step, with a step budget, a time budget and a bounded repair loop.

Only errors that a better argument can fix (misspelt metric, unavailable dimension, invalid arguments)
are repaired. Access denials, policy violations and timeouts are final: asking again would not change
the answer and must never become a way to probe the policy."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .models import EVIDENCE_PREFIX, Observation, Plan, ToolCall
from .tools import TOOLS, Tool, ToolContext, run_tool


class Repairer(Protocol):
    def repair(self, call: ToolCall, error: dict[str, Any], ctx: ToolContext) -> ToolCall | None: ...


@dataclass
class ExecutionResult:
    observations: list[Observation] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    adjustments: list[str] = field(default_factory=list)   # plain-language description of each automatic fix
    truncated: bool = False                                # the plan had more steps than the budget allows
    stopped: str | None = None                             # why execution ended early, if it did
    elapsed_ms: float = 0.0


class Executor:
    def __init__(self, tools: dict[str, Tool] | None = None, *, max_steps: int = 8, max_repairs: int = 2,
                 max_seconds: float = 90.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.tools = tools if tools is not None else TOOLS
        self.max_steps, self.max_repairs, self.max_seconds, self.clock = max_steps, max_repairs, max_seconds, clock

    def run(self, ctx: ToolContext, plan: Plan, repairer: Repairer | None = None,
            on_step: Callable[[Observation], None] | None = None) -> ExecutionResult:
        t0 = self.clock()
        result = ExecutionResult(truncated=len(plan.steps) > self.max_steps)
        counters: dict[str, int] = {}

        for call in plan.steps[: self.max_steps]:
            if self.clock() - t0 > self.max_seconds:
                result.stopped = f"the time budget of {self.max_seconds:g}s ran out before step '{call.id}'"
                break
            original_purpose = call.purpose
            attempts = 0
            while True:
                obs = run_tool(ctx, call, self.tools)
                if obs.ok or not obs.recoverable or repairer is None or attempts >= self.max_repairs:
                    break
                fixed = repairer.repair(call, obs.error or {}, ctx)
                if fixed is None:
                    break
                result.repairs.append(f"{call.id}: {(obs.error or {}).get('message', '')[:140]} -> "
                                      f"{fixed.purpose or 'retried with changed arguments'}")
                if fixed.purpose:
                    result.adjustments.append(fixed.purpose)
                call = fixed
                attempts += 1
            prefix = EVIDENCE_PREFIX.get(obs.kind, "e")
            counters[prefix] = counters.get(prefix, 0) + 1
            obs.id = f"{prefix}{counters[prefix]}"
            obs.step = call.id
            obs.purpose = original_purpose
            result.observations.append(obs)
            if on_step is not None:
                on_step(obs)

        result.elapsed_ms = (self.clock() - t0) * 1000
        return result
