import pytest

from litpilot.domain.screening import (
    Verdict,
    agreement,
    audit_sample,
    cohen_kappa,
    final_verdicts,
)

IN, OUT = Verdict.INCLUDE, Verdict.EXCLUDE


def _pairs(
    both_in: int, first_only: int, second_only: int, both_out: int
) -> list[tuple[Verdict, Verdict]]:
    return (
        [(IN, IN)] * both_in
        + [(IN, OUT)] * first_only
        + [(OUT, IN)] * second_only
        + [(OUT, OUT)] * both_out
    )


# --------------------------------------------------------------------------- kappa


def test_kappa_textbook_example() -> None:
    # 50 items: 20 both yes, 5 + 10 disagreements, 15 both no. Observed agreement 0.70;
    # chance 0.5 x 0.6 + 0.5 x 0.4 = 0.50; kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40.
    assert cohen_kappa(_pairs(20, 5, 10, 15)) == pytest.approx(0.4)


def test_kappa_perfect_agreement_is_one() -> None:
    assert cohen_kappa(_pairs(3, 0, 0, 7)) == pytest.approx(1.0)


def test_kappa_systematic_disagreement_is_negative() -> None:
    # Observed 0, chance 0.5: kappa = (0 - 0.5) / 0.5 = -1.
    assert cohen_kappa(_pairs(0, 5, 5, 0)) == pytest.approx(-1.0)


def test_kappa_asymmetric_margins() -> None:
    # 100 items: 45 / 15 / 25 / 15. po = 0.60; first says yes 60%, second 70%;
    # pe = 0.6 x 0.7 + 0.4 x 0.3 = 0.54; kappa = 0.06 / 0.46.
    assert cohen_kappa(_pairs(45, 15, 25, 15)) == pytest.approx(0.06 / 0.46)


@pytest.mark.parametrize("pairs", [[], [(OUT, OUT)] * 4, [(IN, IN)] * 4])
def test_kappa_is_undefined_without_items_or_with_a_single_label(
    pairs: list[tuple[Verdict, Verdict]],
) -> None:
    assert cohen_kappa(pairs) is None


# ----------------------------------------------------------------------- agreement


def test_agreement_compares_records_decided_by_both() -> None:
    first = {"a": IN, "b": OUT, "c": IN, "d": OUT, "only_first": IN}
    second = {"a": IN, "b": IN, "c": IN, "d": OUT, "only_second": OUT}
    result = agreement(first, second)
    assert (result.compared, result.agreed, result.disagreements) == (4, 3, ("b",))
    assert result.percent == pytest.approx(75.0)
    assert result.kappa == pytest.approx(cohen_kappa([(IN, IN), (OUT, IN), (IN, IN), (OUT, OUT)]))


def test_agreement_without_common_records() -> None:
    result = agreement({"a": IN}, {"b": IN})
    assert (result.compared, result.agreed, result.percent, result.kappa) == (0, 0, None, None)


# ------------------------------------------------------------------ final verdicts


def test_final_verdict_is_the_agreed_one_or_the_resolver_one() -> None:
    # "one" (decided by the first pass only) comes first: it must not stop the walk.
    first = {"one": IN, "agree_in": IN, "agree_out": OUT, "resolved": IN, "unresolved": OUT}
    second = {"agree_in": IN, "agree_out": OUT, "resolved": OUT, "unresolved": IN}
    resolver = {"resolved": OUT, "agree_in": OUT}  # a resolver vote on an agreed record is ignored
    assert final_verdicts(first, second, resolver) == {
        "agree_in": IN,
        "agree_out": OUT,
        "resolved": OUT,
    }


# ---------------------------------------------------------------------- audit sample


def test_audit_sample_is_reproducible_and_sized() -> None:
    keys = [f"k{i}" for i in range(100)]
    sample = audit_sample(keys, 10, seed="review-1")
    assert len(sample) == 10
    assert len(set(sample)) == 10
    assert set(sample) <= set(keys)
    assert audit_sample(list(reversed(keys)), 10, seed="review-1") == sample  # order-proof
    assert audit_sample(keys, 10, seed="review-2") != sample


def test_audit_sample_of_fewer_records_than_asked_takes_them_all() -> None:
    assert sorted(audit_sample(["b", "a"], 50, seed="s")) == ["a", "b"]


def test_audit_sample_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match=r"^An audit sample needs at least one record$"):
        audit_sample(["a"], 0, seed="s")
    assert audit_sample(["a", "b"], 1, seed="s") in (["a"], ["b"])


def test_audit_sample_seed_is_the_sha256_of_the_text() -> None:
    # Documented so that a reported sample can be redrawn outside the tool.
    # Redrawn by hand with Python 3.13: random.Random(int(sha256(b"review-1").hexdigest(),
    # 16)).sample(sorted(keys), 5).
    keys = [f"k{i:02d}" for i in range(40)]
    assert audit_sample(keys, 5, seed="review-1") == ["k03", "k19", "k18", "k26", "k06"]
