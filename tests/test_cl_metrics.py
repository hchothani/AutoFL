"""Step 6: accuracy matrix (ACC, BWT, forgetting), context quality, strict routing hit, threshold."""

import pytest

from utils.cl_metrics import AccuracyMatrix, context_quality, dominant_context
from utils.config import ConfigError, load_config
from utils.run_log import cl_rows


def test_accuracy_matrix_standard_definitions():
    m = AccuracyMatrix(3)
    assert m.record(0, [0.9, 0.0, 0.0]) == {"acc": 0.9}
    out = m.record(1, [0.7, 0.8, 0.0])
    assert out["acc"] == pytest.approx(0.75)
    assert out["bwt"] == pytest.approx(0.7 - 0.9)
    assert out["forgetting"] == pytest.approx(0.9 - 0.7)
    out = m.record(2, [0.8, 0.5, 0.6])
    assert out["acc"] == pytest.approx((0.8 + 0.5 + 0.6) / 3)
    # BWT: final minus the accuracy right after learning that phase
    assert out["bwt"] == pytest.approx(((0.8 - 0.9) + (0.5 - 0.8)) / 2)
    # forgetting: best earlier accuracy (phase 0: max(0.9, 0.7)) minus final
    assert out["forgetting"] == pytest.approx(((0.9 - 0.8) + (0.8 - 0.5)) / 2)
    assert m.table()[1] == [1, 0.7, 0.8, 0.0]


def test_forgetting_ignores_rows_before_a_phase_was_learned():
    m = AccuracyMatrix(2)
    m.record(0, [0.9, 0.95])          # phase 1 not learned yet: a high value here must not count
    out = m.record(1, [0.9, 0.6])
    assert out["forgetting"] == pytest.approx(0.0) and out["bwt"] == pytest.approx(0.0)


def test_cl_rows_namespaces_and_headline():
    mats = {"routed": AccuracyMatrix(2), "oracle": AccuracyMatrix(2)}
    res = {"routed": (0.1, {"phase_0_accuracy": 0.8, "phase_1_accuracy": 0.1}),
           "oracle": (0.1, {"phase_0_accuracy": 0.9, "phase_1_accuracy": 0.2})}
    row = cl_rows(mats, 0, res, "routed", 2)
    assert row["cl/phase_end"] == 0 and row["cl/acc"] == 0.8 and row["cl/oracle/acc"] == 0.9
    assert "cl/bwt" not in row
    res["routed"] = (0.1, {"phase_0_accuracy": 0.6, "phase_1_accuracy": 0.7})
    row = cl_rows(mats, 1, res, "routed", 2)
    assert row["cl/bwt"] == pytest.approx(-0.2) and row["cl/routed/forgetting"] == pytest.approx(0.2)


def test_context_quality_perfect_catch_all_and_split():
    diag = {(c, c): 10 for c in range(3)}
    q = context_quality(diag)
    assert q["purity"] == 1.0 and q["nmi"] == pytest.approx(1.0) and q["per_phase_mean"] == 1.0
    catch_all = {(0, p): 10 for p in range(3)}          # the trained_signature failure
    q = context_quality(catch_all)
    assert q["purity"] == pytest.approx(1 / 3) and q["nmi"] == 0.0 and q["per_phase_mean"] == 1.0
    split = {(2 * p + i, p): 5 for p in range(3) for i in range(2)}   # niid over-splitting
    q = context_quality(split)
    assert q["purity"] == 1.0 and q["per_phase_mean"] == 2.0 and 0.0 < q["nmi"] < 1.0
    assert context_quality({}) == {}


def test_dominant_context():
    counts = {(0, 0): 3, (1, 0): 7, (2, 1): 4, (3, 1): 4}
    assert dominant_context(counts, 0) == 1
    assert dominant_context(counts, 1) == 2     # tie -> lowest id
    assert dominant_context(counts, 2) is None


def test_auto_threshold_is_rejected():
    with pytest.raises(ConfigError, match="auto was removed"):
        load_config(None, None, ["context.threshold=auto"])
    assert load_config(None, None, []).context.threshold == 0.35
