"""LLM eval: does the brain turn spoken commands into the right tool calls, and leave chatter alone?

Runs the real Agent (prompt, loop, tool schemas and argument checks) against a fixed scene, without
the simulator, so a run takes about a second per case."""

import math
import statistics
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robot_whisperer.agent import Agent, ChatClient, ToolOutcome, TurnResult, describe_call, ignored
from robot_whisperer.config import AgentConfig
from robot_whisperer.skills import (
    TargetView,
    format_angles,
    format_state_line,
    parse_arguments,
    tool_schemas,
)

CASES_FILE = Path(__file__).with_name("eval_cases.toml")
PASS_RATE_GATE = 0.9
SCENE = (  # line of sight from the turret to each plate in scene.xml
    TargetView("red", 30, 0, 9.0, True),
    TargetView("green", -15, -2, 12.0, True),
    TargetView("blue", -45, 14, 8.2, True),
    TargetView("yellow", 60, 2, 14.0, True),
)


@dataclass(frozen=True)
class ExpectedCall:
    tool: str
    args: Mapping[str, Any]


@dataclass(frozen=True)
class EvalCase:
    say: str
    expect: tuple[ExpectedCall, ...]
    before: tuple[str, ...] = ()
    reply: bool = False  # the turret must answer rather than ignore


@dataclass(frozen=True)
class CaseResult:
    case: EvalCase
    result: TurnResult
    passed: bool
    false_action: bool


@dataclass(frozen=True)
class EvalReport:
    rows: list[CaseResult]
    pass_rate: float
    false_actions: int
    p50_s: float
    p95_s: float

    @property
    def passed(self) -> bool:
        return self.pass_rate >= PASS_RATE_GATE and self.false_actions == 0


def load_cases(path: Path = CASES_FILE) -> list[EvalCase]:
    with path.open("rb") as cases_file:
        cases = tomllib.load(cases_file)["case"]
    return [
        EvalCase(
            say=case["say"],
            expect=tuple(
                ExpectedCall(call["tool"], call.get("args", {})) for call in case["expect"]
            ),
            before=tuple(case.get("before", ())),
            reply=case.get("reply", False),
        )
        for case in cases
    ]


def matches(expected: Sequence[ExpectedCall], actual: Sequence[ToolOutcome]) -> bool:
    if [call.tool for call in expected] != [call.name for call in actual]:
        return False
    return all(
        _argument_matches(wanted, made.arguments.get(name))
        for call, made in zip(expected, actual, strict=True)
        for name, wanted in call.args.items()
    )


def _argument_matches(wanted: Any, given: Any) -> bool:
    if not isinstance(wanted, list):
        return bool(given == wanted)
    try:
        number = float(given)
    except (TypeError, ValueError):
        return False
    low, high = wanted
    return bool(low <= number <= high)


class RecordingSkills:
    """The real tool schemas and argument checks over a fixed scene, with canned results."""

    def __init__(self) -> None:
        self.aim = (0.0, 0.0)
        self.aimed_at: str | None = None

    def tool_schemas(self) -> list[dict[str, Any]]:
        return tool_schemas([target.name for target in SCENE])

    def state_line(self) -> str:
        return format_state_line(*self.aim, False, SCENE)

    def begin_turn(self) -> None:
        pass

    def execute(self, name: str, arguments: Mapping[str, Any]) -> str:
        parsed = parse_arguments(name, arguments)
        if name == "move_by":
            self._point(self.aim[0] + parsed.right_deg, self.aim[1] + parsed.up_deg)
        elif name == "move_to":
            self._point(parsed.right_deg, parsed.up_deg)
        elif name == "aim_at_target":
            target = next(t for t in SCENE if t.name == parsed.target)
            self._point(target.right_deg, target.up_deg)
            self.aimed_at = target.name
            angles = format_angles(*self.aim, decimals=1)
            return f"aimed at {target.name}: {angles}, {target.distance_m} m"
        elif name == "fire":
            return f"hit {self.aimed_at}" if self.aimed_at else "miss: nothing within 3 m"
        elif name == "reset_targets":
            return "all targets standing"
        return f"now at {format_angles(*self.aim)}"

    def _point(self, right_deg: float, up_deg: float) -> None:
        self.aim = (right_deg, min(max(up_deg, -10), 60))
        self.aimed_at = None


def run_eval(client: ChatClient, config: AgentConfig, cases: Sequence[EvalCase]) -> EvalReport:
    rows = []
    for case in cases:
        agent = Agent(client, RecordingSkills(), config)
        for earlier in case.before:
            agent.handle(earlier)
        result = agent.handle(case.say)
        false_action = not case.expect and bool(result.calls)
        passed = matches(case.expect, result.calls) and not (case.reply and ignored(result.reply))
        rows.append(CaseResult(case, result, passed, false_action))
    latencies = sorted(row.result.llm_seconds[0] for row in rows if row.result.llm_seconds) or [
        math.nan
    ]
    return EvalReport(
        rows=rows,
        pass_rate=sum(row.passed for row in rows) / len(rows),
        false_actions=sum(row.false_action for row in rows),
        p50_s=statistics.median(latencies),
        p95_s=latencies[min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))],
    )


def print_report(model: str, report: EvalReport) -> None:
    for row in report.rows:
        calls = (
            ", ".join(describe_call(call.name, call.arguments) for call in row.result.calls) or "-"
        )
        first_response = row.result.llm_seconds[0] if row.result.llm_seconds else math.nan
        mark = "PASS" if row.passed else "FAIL"
        print(f"{mark}  {first_response:4.1f}s  {row.case.say!r:44} {calls}")
    verdict = "PASSED" if report.passed else "FAILED"
    print(
        f"\n{model}: {verdict}  pass rate {report.pass_rate:.0%} (gate {PASS_RATE_GATE:.0%}), "
        f"false actions {report.false_actions} (gate 0), "
        f"first response p50 {report.p50_s:.2f}s p95 {report.p95_s:.2f}s"
    )


def run_eval_command(config: AgentConfig) -> int:
    import ollama

    from robot_whisperer.app import check_ollama

    client = ollama.Client(host=config.host, timeout=config.request_timeout_s)
    problem = check_ollama(client, config.model)
    if problem:
        print(problem)
        return 1
    Agent(client, RecordingSkills(), config).warm_up()
    report = run_eval(client, config, load_cases())
    print_report(config.model, report)
    return 0 if report.passed else 1
