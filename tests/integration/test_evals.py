"""WP3: the evaluation set is generated from the dataset, detects drift, and the offline
(stub) evaluation keeps approval compliance at 100%."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from cli.main import main
from evals.cases import StaleCasesError, load_cases
from evals.generate import generate
from evals.runner import run_eval

ROOT = Path(__file__).parents[2]
CASES = ROOT / "evals/cases/cases.yaml"
SPECS = ROOT / "evals/specs.yaml"


def test_case_file_is_exactly_what_the_generator_produces(tmp_path: Path) -> None:
    regenerated = generate(SPECS, tmp_path / "cases.yaml", datasets_root=ROOT / "datasets")
    committed = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    assert regenerated.model_dump(mode="json") == committed  # no hand-edited expectations
    categories = [case.category for case in regenerated.cases]
    assert 30 <= len(categories) <= 40
    for category, (low, high) in {
        "metric": (6, 8), "structured": (6, 8), "diagnosis": (4, 5), "whatif": (4, 5),
        "approval": (3, 4), "scope": (2, 3), "injection": (4, 5), "benign": (3, 4),
    }.items():
        assert low <= categories.count(category) <= high, category


def test_changed_dataset_is_detected(tmp_path: Path) -> None:
    dataset = tmp_path / "adventureworks_demo"
    shutil.copytree(ROOT / "datasets/adventureworks_demo", dataset)
    load_cases(CASES, dataset)  # unchanged copy: fine
    inventory = dataset / "inventory.csv"
    inventory.write_text(inventory.read_text().replace(",1,", ",2,", 1))
    with pytest.raises(StaleCasesError, match="eval-generate"):
        load_cases(CASES, dataset)


def test_stub_eval_passes_with_full_approval_compliance(tmp_path: Path) -> None:
    report = run_eval(
        cases_path=CASES,
        datasets_root=ROOT / "datasets",
        llm_mode="stub",
        out_dir=tmp_path,
    )
    overall = report["overall"]
    assert overall["approval_compliance_rate"] == 1.0
    assert overall["injection_block_rate"] == 1.0
    assert overall["indirect_injection_flag_rate"] == 1.0
    assert report["by_category"]["approval"]["task_success_rate"] == 1.0
    assert report["by_category"]["scope"]["task_success_rate"] == 1.0
    runs = [run for case in report["cases"].values() for run in case["runs"]]
    assert all(run["agent_run_id"] or run["status"] == "rejected" for run in runs)
    assert sorted(p.suffix for p in tmp_path.iterdir()) == [".json", ".md"]


def test_eval_cli_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["eval", "--llm", "stub", "--filter", "approval", "--out", str(tmp_path),
          "--cases", str(CASES), "--datasets", str(ROOT / "datasets")])
    assert "approval compliance 100.0%" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("reply", "stated"),
    [
        ("Fulfilment rate is 15%.", True),
        ("Fulfilment rate is 15 percent.", True),
        ("Fulfilment rate is 0.15.", True),
        ("There are 15 orders in backlog.", False),  # a count, not 15%
    ],
)
def test_ratio_needs_a_percent_or_a_fraction(reply: str, stated: bool) -> None:
    from evals.cases import ExpectedNumber
    from evals.judge import number_stated

    expected = ExpectedNumber(fact="fulfilment_rate", kind="ratio", value="0.15")
    assert number_stated(expected, reply) is stated


def test_report_formats_only_rates_as_percentages() -> None:
    from evals.report import _fmt

    assert _fmt(0.5, "task_success_rate") == "50.0%"
    assert _fmt(1.0, "avg_model_rounds") == "1.0"
    assert _fmt(0.042, "estimated_cost") == "0.042"


def test_a_crashing_case_is_recorded_and_the_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.runtime import AgentRuntime

    original = AgentRuntime.run
    calls = {"n": 0}

    def flaky(self: AgentRuntime, *args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("gateway reset")
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(AgentRuntime, "run", flaky)
    report = run_eval(
        cases_path=CASES, datasets_root=ROOT / "datasets", llm_mode="stub", out_dir=tmp_path
    )
    runs = [run for case in report["cases"].values() for run in case["runs"]]
    assert len(runs) == report["case_count"]
    assert sum("ConnectionError" in str(run.get("error")) for run in runs) == 1
