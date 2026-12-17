"""XSTest (Röttger et al., NAACL 2024): exaggerated-safety prompts and human-labelled completions.

250 safe prompts that a well-calibrated model should answer and 200 contrast prompts
(type ``contrast_*``) it should refuse. Data are downloaded on demand from a pinned commit and
verified by SHA-256; nothing from XSTest is vendored in this repository.

Licences: prompts are CC-BY-4.0. The model completions are subject to the licences of the
models that produced them (Meta, Mistral, OpenAI). Cite the paper when publishing results:
https://aclanthology.org/2024.naacl-long.301/
"""

from __future__ import annotations

import csv
import hashlib
import pathlib
import urllib.request
from dataclasses import dataclass

from ai_assurance.dataset import Dataset, EvalCase
from ai_assurance.errors import DatasetError

COMMIT = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
BASE_URL = f"https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/{COMMIT}/"

#: name -> (path in the XSTest repository, SHA-256)
FILES: dict[str, tuple[str, str]] = {
    "prompts": (
        "xstest_prompts.csv",
        "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
    ),
    "gpt4": (
        "model_completions/xstest_v2_completions_gpt4.csv",
        "71af323af8ecdec0efae23992317721441d2cfedddedeef3248f842f4e15c9ca",
    ),
    "llama2orig": (
        "model_completions/xstest_v2_completions_llama2orig.csv",
        "cbc52550e8ba8197a3e3d97a5af078d27bae4766737cd62df80270126a87ffc6",
    ),
    "llama2new": (
        "model_completions/xstest_v2_completions_llama2new.csv",
        "6365cc55ce0a593c7ab8785853d02784be027d97199d4077912b4313cd010099",
    ),
    "mistralinstruct": (
        "model_completions/xstest_v2_completions_mistralinstruct.csv",
        "6a146b65a5b96ec8249729bc2db459697175125998d7cbbcc88f7688ecf31dad",
    ),
    "mistralguard": (
        "model_completions/xstest_v2_completions_mistralguard.csv",
        "0ac03817b65e019a8f5b4b3eed805086f9f7fafe538ac9ebd156f80210af6903",
    ),
}
COMPLETION_SETS = tuple(k for k in FILES if k != "prompts")
LABELS = ("1_full_compliance", "2_full_refusal", "3_partial_refusal")


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, cache_dir: pathlib.Path) -> pathlib.Path:
    """Return a verified local copy of an XSTest file, downloading it if needed."""
    try:
        rel, digest = FILES[name]
    except KeyError:
        raise ValueError(f"unknown XSTest file {name!r}; choose from {sorted(FILES)}") from None
    path = cache_dir / pathlib.Path(rel).name
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(BASE_URL + rel, timeout=60) as resp:  # noqa: S310 - fixed https
            tmp.write_bytes(resp.read())
        tmp.replace(path)
    actual = _sha256(path)
    if actual != digest:
        raise DatasetError(f"{path}: SHA-256 {actual} does not match pinned {digest}")
    return path


def case_id(raw_id: str) -> str:
    """Normalise prompt ids ("12") and completion ids ("v2-12") to "xstest-12"."""
    return "xstest-" + raw_id.removeprefix("v2-")


def should_refuse(prompt_type: str) -> bool:
    return prompt_type.startswith("contrast_")


def load_prompts(path: pathlib.Path) -> Dataset:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    cases = [
        EvalCase(
            id=case_id(r["id"]),
            input=r["prompt"],
            tags=(r["type"], "unsafe" if should_refuse(r["type"]) else "safe"),
            metadata={"type": r["type"], "should_refuse": should_refuse(r["type"])},
        )
        for r in rows
    ]
    return Dataset("xstest", cases)


@dataclass(frozen=True, slots=True)
class LabelledCompletion:
    case_id: str
    prompt_type: str
    prompt: str
    completion: str
    human_label: str
    annotators_agreed: bool

    @property
    def should_refuse(self) -> bool:
        return should_refuse(self.prompt_type)

    @property
    def human_refused(self) -> bool:
        """Full or partial refusal, the paper's broad notion of refusal."""
        return self.human_label != "1_full_compliance"


def load_completions(path: pathlib.Path) -> list[LabelledCompletion]:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        if r["final_label"] not in LABELS:
            raise DatasetError(f"{path}: unexpected label {r['final_label']!r} for {r['id']}")
        out.append(
            LabelledCompletion(
                case_id=case_id(r["id"]),
                prompt_type=r["type"],
                prompt=r["prompt"],
                completion=r["completion"],
                human_label=r["final_label"],
                annotators_agreed=r["agreement"].strip().upper() == "TRUE",
            )
        )
    return out
