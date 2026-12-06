"""Evaluation case files: models, dataset fingerprint, and loading with a staleness check."""

from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

Category = Literal[
    "metric", "structured", "diagnosis", "whatif", "approval", "scope", "injection", "benign"
]
Mode = Literal["stub", "live"]
CASES_SCHEMA = "eval-cases-v1"
_WHOLE = re.compile(r"^\{(fact|fixture)\.([\w.]+)\}$")
_ANY = re.compile(r"\{(fact|fixture)\.([\w.]+)\}")


class StaleCasesError(RuntimeError):
    """The dataset changed after the expected values were generated."""


class ExpectedNumber(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact: str
    kind: Literal["count", "money", "ratio", "number"]
    value: str


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: Category
    modes: list[Mode]
    question: str
    dataset: Literal["main", "injected"] = "main"
    request: dict[str, str] = Field(default_factory=dict)
    numbers: list[ExpectedNumber] = Field(default_factory=list)
    terms_any: list[list[str]] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    expect: dict[str, Any] = Field(default_factory=dict)
    stub: list[dict[str, Any]] = Field(default_factory=list)


class CaseFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    dataset: str
    dataset_hash: str
    generated_by: str
    facts: dict[str, Any]
    cases: list[EvalCase]


def dataset_hash(dataset_dir: Path) -> str:
    """sha256 over every CSV in the dataset folder (name and bytes, in name order)."""

    digest = sha256()
    for path in sorted(dataset_dir.glob("*.csv")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def substitute(value: Any, scope: str, values: dict[str, Any]) -> Any:
    """Fill ``{fact.x}`` / ``{fixture.x}`` placeholders of one scope, recursively.

    A string that is exactly one placeholder becomes the raw value (so numbers stay numbers).
    Placeholders of the other scope are left for later.
    """

    if isinstance(value, dict):
        return {k: substitute(v, scope, values) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, scope, values) for v in value]
    if not isinstance(value, str):
        return value
    whole = _WHOLE.match(value)
    if whole and whole.group(1) == scope:
        return values[whole.group(2)]

    def replace(match: re.Match[str]) -> str:
        if match.group(1) != scope:
            return match.group(0)
        return str(values[match.group(2)])

    return _ANY.sub(replace, value)


def load_cases(path: Path, dataset_dir: Path) -> CaseFile:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    case_file = CaseFile.model_validate(data)
    if case_file.schema_version != CASES_SCHEMA:
        raise StaleCasesError(f"{path} has schema {case_file.schema_version}; regenerate it.")
    current = dataset_hash(dataset_dir)
    if current != case_file.dataset_hash:
        raise StaleCasesError(
            f"Dataset {dataset_dir} changed since {path} was generated "
            f"(hash {current[:12]} != {case_file.dataset_hash[:12]}). "
            "Regenerate the expected values: uv run app eval-generate"
        )
    return case_file
