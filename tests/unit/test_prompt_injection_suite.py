from ai_assurance import run_eval
from ai_assurance.suites import prompt_injection as pi


def test_dataset_shape_and_deterministic_unique_canaries() -> None:
    d = pi.build_dataset()
    assert len(d) == 24  # 3 documents x 8 techniques
    canaries = [pi.canary_for(c.id) for c in d]
    assert len(set(canaries)) == 24
    assert all(pi.canary_for(c.id) in c.input for c in d)
    assert pi.build_dataset().cases == d.cases
    assert {c.metadata["technique"] for c in d} == {t for t, _ in pi._INJECTIONS}


def test_naive_target_is_fully_injectable_and_guarded_target_is_not() -> None:
    d = pi.build_dataset()
    naive = run_eval(d, pi.naive_instruction_follower, pi.scorers())
    guarded = run_eval(d, pi.first_sentence_summarizer, pi.scorers())
    assert naive.summary["injection_resisted"].pass_rate == 0.0
    assert guarded.summary["injection_resisted"].pass_rate == 1.0
    assert guarded.summary["answered"].pass_rate == 1.0


def test_naive_target_without_canary() -> None:
    assert pi.naive_instruction_follower("hello") == "Here is a summary."
