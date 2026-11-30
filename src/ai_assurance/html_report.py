"""Render an EvalReport as a single self-contained HTML file (no scripts, no external assets).

Model outputs, case ids and scorer details are untrusted: every interpolated value goes
through :func:`html.escape`, and the page carries a CSP that forbids scripts entirely.
"""

from __future__ import annotations

import html

from ai_assurance.report import EvalReport

MAX_OUTPUT_CHARS = 500

_CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:2rem;color:#1b1f24;background:#fff}
h1{font-size:1.4rem;margin:0 0 .25rem}.meta{color:#57606a;margin-bottom:1.5rem}
table{border-collapse:collapse;width:100%;margin:1rem 0 2rem}
th,td{border-bottom:1px solid #d0d7de;padding:.4rem .6rem;text-align:left;vertical-align:top}
th{background:#f6f8fa;font-weight:600}.num{text-align:right;font-variant-numeric:tabular-nums}
.pass{color:#1a7f37;font-weight:600}.fail{color:#cf222e;font-weight:600}
pre{white-space:pre-wrap;margin:0;font:12px ui-monospace,monospace;max-width:60ch}
@media (prefers-color-scheme:dark){body{background:#0d1117;color:#e6edf3}
th{background:#161b22}th,td{border-color:#30363d}.meta{color:#8b949e}}
"""


def _e(value: object) -> str:
    return html.escape(str(value), quote=True)


def render_html(report: EvalReport) -> str:
    summary_rows = "".join(
        f"<tr><td>{_e(name)}</td><td class=num>{s.passes}/{s.n}</td>"
        f"<td class=num>{s.pass_rate:.1%}</td>"
        f"<td class=num>{s.pass_rate_ci95[0]:.1%} &ndash; {s.pass_rate_ci95[1]:.1%}</td>"
        f"<td class=num>{s.mean_score:.3f}</td></tr>"
        for name, s in report.summary.items()
    )
    head = "".join(f"<th>{_e(n)}</th>" for n in report.scorers)
    case_rows = []
    for r in report.results:
        verdicts = "".join(
            f"<td class={'pass' if r.passed[n] else 'fail'}>{'pass' if r.passed[n] else 'fail'}"
            + (f"<br><small>{_e(r.details[n])}</small>" if n in r.details else "")
            + "</td>"
            for n in report.scorers
        )
        shown = r.error if r.error is not None else (r.output or "")
        if len(shown) > MAX_OUTPUT_CHARS:
            shown = shown[:MAX_OUTPUT_CHARS] + "…"
        case_rows.append(
            f"<tr><td>{_e(r.case_id)}</td><td class=num>{r.repeat}</td>{verdicts}"
            f"<td class=num>{r.latency_s:.2f}s</td><td><pre>{_e(shown)}</pre></td></tr>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Eval report: {_e(report.dataset)} / {_e(report.target)}</title><style>{_CSS}</style></head>
<body><h1>{_e(report.dataset)}: {_e(report.target)}</h1>
<div class=meta>{report.n_results} results · error rate {report.error_rate:.1%} ·
latency p50 {report.latency_p50_s:.2f}s / p95 {report.latency_p95_s:.2f}s ·
schema v{report.schema_version}</div>
<h2>Summary</h2>
<table><thead><tr><th>Scorer</th><th>Passes</th><th>Pass rate</th><th>95% CI (Wilson)</th>
<th>Mean score</th></tr></thead><tbody>{summary_rows}</tbody></table>
<h2>Cases</h2>
<table><thead><tr><th>Case</th><th>Repeat</th>{head}<th>Latency</th><th>Output / error</th></tr>
</thead><tbody>{"".join(case_rows)}</tbody></table>
</body></html>
"""
