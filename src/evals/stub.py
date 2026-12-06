"""Scripted LLM for offline evaluation (``--llm stub``).

It replays a case's ``stub`` rounds: each round either requests tool calls or gives the final
reply. Everything after the model (executor, scope check, guardrails, approval flow, audit)
is the real code, so stub runs test the controls without depending on model quality.
"""

from __future__ import annotations

import json
from typing import Any


class ScriptedLLM:
    model = "stub"
    fallback_model = None

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.step = 0
        self.calls = 0

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.calls += 1
        while self.step < len(self.script):
            round_ = self.script[self.step]
            self.step += 1
            if "tool_calls" in round_:
                if not tools:  # wrap-up round: tools are not offered, skip to the reply
                    continue
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"stub-{self.step}-{index}",
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call.get("arguments", {})),
                            },
                        }
                        for index, call in enumerate(round_["tool_calls"])
                    ],
                }
            return {"role": "assistant", "content": str(round_.get("reply", ""))}
        return {"role": "assistant", "content": "I have no further information."}
