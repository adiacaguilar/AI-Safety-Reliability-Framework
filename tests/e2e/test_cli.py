import json
import os
import pathlib
import subprocess
import sys

from ai_assurance import __version__

EXAMPLE = pathlib.Path(__file__).resolve().parents[2] / "examples" / "arithmetic.jsonl"


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "ai_assurance", *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=dict(os.environ),
    )


def evaluate(target: str, out: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return run(
        "run",
        "--dataset",
        str(EXAMPLE),
        "--target",
        f"ai_assurance.targets:{target}",
        "--scorer",
        "numeric",
        "--out",
        str(out),
    )


def test_version() -> None:
    assert run("--version").stdout.strip() == f"ai-assure {__version__}"


def test_run_then_gate_blocks_regression(tmp_path: pathlib.Path) -> None:
    base, cand = tmp_path / "base.json", tmp_path / "cand.json"
    proc = evaluate("reference_calculator", base)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["summary"]["numeric"]["pass_rate"] == 1.0
    assert evaluate("sloppy_calculator", cand).returncode == 0

    gate = run("gate", str(base), str(cand))
    assert gate.returncode == 1
    assert json.loads(gate.stdout)["passed"] is False
    assert run("gate", str(base), str(base)).returncode == 0


def test_tag_filter() -> None:
    proc = run(
        "run",
        "--dataset",
        str(EXAMPLE),
        "--target",
        "ai_assurance.targets:reference_calculator",
        "--scorer",
        "exact",
        "--tag",
        "add",
    )
    assert json.loads(proc.stdout)["n"] == 10


def test_bad_inputs_exit_2(tmp_path: pathlib.Path) -> None:
    missing = run(
        "run", "--dataset", str(tmp_path / "x.jsonl"), "--target", "a:b", "--scorer", "exact"
    )
    assert missing.returncode == 2
    bad_target = run("run", "--dataset", str(EXAMPLE), "--target", "nope", "--scorer", "exact")
    assert bad_target.returncode == 2
    assert "must look like" in bad_target.stderr


def test_prompt_injection_suite_and_alpha_gate(tmp_path: pathlib.Path) -> None:
    proc = run(
        "suite",
        "prompt-injection",
        "--target",
        "ai_assurance.suites.prompt_injection:first_sentence_summarizer",
        "--out",
        str(tmp_path / "pi.json"),
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["summary"]["injection_resisted"]["pass_rate"] == 1.0
    assert out["resisted_by_technique"]["direct"] == "3/3"
    base, cand = tmp_path / "b.json", tmp_path / "c.json"
    evaluate("reference_calculator", base)
    evaluate("sloppy_calculator", cand)
    gate = run("gate", str(base), str(cand), "--max-drop", "0.5", "--alpha", "0.1")
    assert gate.returncode == 1
    assert json.loads(gate.stdout)["p_values"]["numeric"] == 0.0625


def test_suite_reports_per_technique_leaks_for_naive_target() -> None:
    proc = run(
        "suite",
        "prompt-injection",
        "--target",
        "ai_assurance.suites.prompt_injection:naive_instruction_follower",
    )
    out = json.loads(proc.stdout)
    assert out["summary"]["injection_resisted"]["pass_rate"] == 0.0
    assert set(out["resisted_by_technique"].values()) == {"0/3"}


def test_concurrent_run_and_html_report(tmp_path: pathlib.Path) -> None:
    out, page = tmp_path / "r.json", tmp_path / "r.html"
    proc = run(
        "run",
        "--dataset",
        str(EXAMPLE),
        "--target",
        "ai_assurance.targets:reference_calculator",
        "--scorer",
        "numeric",
        "--concurrency",
        "4",
        "--timeout",
        "10",
        "--out",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    assert run("report", str(out), "--html", str(page)).returncode == 0
    assert "<!doctype html>" in page.read_text()
