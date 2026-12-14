from dataclasses import replace

import pytest

from biomedqa.schema import Prediction
from biomedqa.scoring.paired import compare_runs

YES = Prediction("1", "yes", "yes", "", "ok", "a", "hash")
NO = replace(YES, id="2", gold="no")


def test_match_by_id_and_count_invalid_as_wrong():
    invalid = replace(YES, predicted="invalid", parse_status="failed")
    result = compare_runs([YES, NO], [replace(NO, predicted="no"), invalid], ["1", "2"])
    assert result["by_gold"]["no"]["fixed"] == 1
    assert result["by_gold"]["yes"]["regressed"] == 1
    assert result["accuracy_delta_pp"] == 0


@pytest.mark.parametrize(
    "candidate",
    [[YES], [YES, YES], [YES, replace(NO, gold="yes")], [YES, replace(NO, config_hash="other")]],
)
def test_reject_inconsistent_runs(candidate):
    with pytest.raises(ValueError):
        compare_runs([YES, NO], candidate, ["1", "2"])
