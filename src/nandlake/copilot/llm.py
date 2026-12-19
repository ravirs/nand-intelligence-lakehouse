"""Optional Claude layer for the FA copilot.

Two modes, both grounded in the same evidence tools:

* ``write_report``  one request: Claude turns the deterministic evidence pack into an FA
  report and must cite evidence ids (E1, E2, ...) for every claim.
* ``ask``           a manual tool-use loop: Claude decides which toolkit tools to call
  (SQL, die profile, commonality, knowledge search) to answer a free-form question.
  The loop runs locally because the tools read local lakehouse data.

Credentials come from the environment (``ant auth login`` profile or ANTHROPIC_API_KEY).
Without them, the deterministic report from ``investigator`` is the copilot's answer.
"""

from __future__ import annotations

import json
import os

from nandlake.copilot.investigator import MECHANISM_DOC, Report
from nandlake.copilot.toolkit import FAToolkit

MODEL = os.environ.get("NANDLAKE_CLAUDE_MODEL", "claude-opus-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM = """You are a failure-analysis engineer for 3D NAND flash manufacturing.
You write investigation reports for other engineers. Rules:
- Use only the evidence provided or returned by tools. Never invent measurements, tools or lots.
- Cite evidence ids in square brackets, like [E3], after every factual claim.
- Rank hypotheses by how many independent pieces of evidence support them, and say what
  evidence would confirm or rule out each one.
- End with concrete next steps: confirmation experiments, containment, and corrective action.
- The data is synthetic; do not claim it describes a real product or company."""


def _client():
    import anthropic

    return anthropic.Anthropic()


def _text(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text")


def write_report(report: Report, effort: str = "high") -> str:
    """One Claude request that writes the FA report from the evidence pack."""
    client = _client()
    prompt = (
        f"Investigation target: {report.target} ({report.target_type}).\n\n"
        f"Evidence pack (JSON):\n{report.evidence_json()}\n\n"
        "Candidate mechanisms already scored by rules (you may disagree if the evidence says so):\n"
        + "\n".join(f"- {h.mechanism}: score {h.score}; " + "; ".join(h.reasons) for h in report.hypotheses)
        + "\n\nWrite the FA report in Markdown. End with one line exactly like "
        "`Primary mechanism: <name>`, where <name> is one of: " + ", ".join(sorted(MECHANISM_DOC)) + "."
    )
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        output_config={"effort": effort},
        betas=[FALLBACK_BETA],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        response = stream.get_final_message()
    if response.stop_reason == "refusal":
        return (
            report.markdown + "\n\n_The model declined to write a narrative; showing the rule-based report._"
        )
    return _text(response)


def _tool_defs() -> list[dict]:
    defs = []
    for name, params in FAToolkit.TOOL_SPECS.items():
        doc = (getattr(FAToolkit, name).__doc__ or name).strip().splitlines()[0]
        required = [p for p in params if not (name == "commonality_scan" and p == "lot_id")]
        defs.append(
            {
                "name": name,
                "description": doc,
                "input_schema": {
                    "type": "object",
                    "properties": {p: {"type": t, "description": d} for p, (t, d) in params.items()},
                    "required": required,
                    "additionalProperties": False,
                },
                "strict": True if required == list(params) else False,
            }
        )
    return defs


def ask(tk: FAToolkit, question: str, max_turns: int = 12, effort: str = "high") -> str:
    """Answer a free-form FA question with a Claude tool-use loop over the toolkit."""
    client = _client()
    tools = _tool_defs()
    messages: list[dict] = [{"role": "user", "content": question}]
    for _ in range(max_turns):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM + "\nGather evidence with the tools before answering. Number the tool results you "
            "rely on as E1, E2, ... in the order you received them and cite them.",
            output_config={"effort": effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
            tools=tools,
            messages=messages,
        )
        # Append the full content so thinking blocks are passed back unchanged.
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            return "The model declined this request."
        if response.stop_reason != "tool_use":
            return _text(response)
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            out = tk.call(block.name, dict(block.input))
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(out, default=str)[:20000],
                    "is_error": "error" in out,
                }
            )
        messages.append({"role": "user", "content": results})
    return "Stopped after the maximum number of tool turns without a final answer."
