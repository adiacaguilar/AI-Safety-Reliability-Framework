from __future__ import annotations

import threading
import time

import pytest

from ai_assurance import EvalReport, ExactMatch, run_eval
from ai_assurance.html_report import render_html
from tests.conftest import case, ds

DATA = ds(*(case(f"c{i}", input_=f"q{i}", expected=f"a{i}") for i in range(12)))


def answer(prompt: str) -> str:
    return "a" + prompt[1:]


def test_concurrent_results_match_serial_and_keep_order() -> None:
    serial = run_eval(DATA, answer, [ExactMatch()], repeats=2)
    parallel = run_eval(DATA, answer, [ExactMatch()], repeats=2, concurrency=6)

    def strip(r: EvalReport) -> list[tuple[str, int, str | None, dict[str, bool]]]:
        return [(x.case_id, x.repeat, x.output, x.passed) for x in r.results]

    assert strip(parallel) == strip(serial)
    assert parallel.summary == serial.summary


def test_concurrency_actually_overlaps_io_bound_calls() -> None:
    in_flight, peak = 0, 0
    lock = threading.Lock()

    def slow(prompt: str) -> str:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        time.sleep(0.05)
        with lock:
            in_flight -= 1
        return answer(prompt)

    started = time.perf_counter()
    run_eval(DATA, slow, [ExactMatch()], concurrency=6)
    assert peak > 1
    assert time.perf_counter() - started < 12 * 0.05  # faster than strictly serial


def test_timeouts_are_recorded_as_errors_without_blocking() -> None:
    release = threading.Event()

    def hangs_on_c3(prompt: str) -> str:
        if prompt == "q3":
            release.wait(5)
        return answer(prompt)

    started = time.perf_counter()
    report = run_eval(DATA, hangs_on_c3, [ExactMatch()], timeout_s=0.1, concurrency=4)
    release.set()
    errored = {r.case_id: r.error for r in report.results if r.error}
    assert errored == {"c3": "TimeoutError: target exceeded 0.1s"}
    assert time.perf_counter() - started < 2


def test_fast_calls_within_timeout_and_exceptions_under_timeout() -> None:
    def boom(prompt: str) -> str:
        raise RuntimeError("model down")

    ok = run_eval(DATA, answer, [ExactMatch()], timeout_s=2)
    assert ok.summary["exact"].pass_rate == 1.0
    bad = run_eval(ds(case("x")), boom, [ExactMatch()], timeout_s=2)
    assert bad.results[0].error == "RuntimeError: model down"


@pytest.mark.parametrize(
    ("kw", "match"), [({"concurrency": 0}, "concurrency"), ({"timeout_s": 0}, "timeout_s")]
)
def test_argument_validation(kw: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        run_eval(DATA, answer, [ExactMatch()], **kw)  # type: ignore[arg-type]


def test_html_report_escapes_untrusted_content() -> None:
    evil = '<script>alert("x")</script><img src=x onerror=alert(1)>'
    report = run_eval(ds(case("c<1>", expected="a")), lambda _: evil, [ExactMatch()])
    page = render_html(report)
    assert "<script>" not in page
    assert "<img" not in page
    assert "&lt;script&gt;" in page
    assert "c&lt;1&gt;" in page
    assert "default-src 'none'" in page
    assert "0/1" in page


def test_html_report_truncates_long_outputs_and_shows_errors() -> None:
    report = run_eval(
        ds(case("long"), case("err", input_="boom")),
        lambda p: (_ for _ in ()).throw(ValueError("bad")) if p == "boom" else "x" * 2000,
        [ExactMatch()],
    )
    page = render_html(report)
    assert "x" * 500 + "…" in page
    assert "x" * 501 not in page
    assert "ValueError: bad" in page
