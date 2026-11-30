import pathlib

import pytest

from ai_assurance import Dataset, DatasetError
from ai_assurance import dataset as dataset_module
from tests.conftest import case


def test_load_jsonl_skips_blank_and_comment_lines(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "set.jsonl"
    p.write_text(
        '// header\n{"id": "a", "input": "x", "tags": ["t"]}\n\n{"id": "b", "input": "y"}\n'
    )
    d = Dataset.load_jsonl(p)
    assert (d.name, len(d), [c.id for c in d]) == ("set", 2, ["a", "b"])
    assert [c.id for c in d.filter("t")] == ["a"]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ('{"id": "a", "input": "x"}\n{not json\n', r"set\.jsonl:2"),
        ('{"id": "a"}\n', r"set\.jsonl:1"),
        ('{"id": "a", "input": "x", "secret_field": 1}\n', r"set\.jsonl:1"),
        ('{"id": "a", "input": "x"}\n{"id": "a", "input": "y"}\n', "duplicate case ids"),
        ("\n// nothing here\n", "empty"),
    ],
)
def test_malformed_datasets_report_location(
    tmp_path: pathlib.Path, content: str, match: str
) -> None:
    p = tmp_path / "set.jsonl"
    p.write_text(content)
    with pytest.raises(DatasetError, match=match):
        Dataset.load_jsonl(p)


def test_size_limit_checked_before_reading(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dataset_module, "MAX_DATASET_BYTES", 4)
    p = tmp_path / "big.jsonl"
    p.write_text('{"id": "a", "input": "x"}\n')
    with pytest.raises(DatasetError, match="exceeds limit"):
        Dataset.load_jsonl(p)


def test_filter_to_nothing_is_an_error() -> None:
    with pytest.raises(DatasetError, match="empty"):
        Dataset("d", [case("a")]).filter("missing")
