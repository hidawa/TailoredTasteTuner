from unittest.mock import patch

import pandas as pd
import pytest

from src.services import blend_service


def test_validate_ratios_rejects_unknown_and_invalid_sum():
    with pytest.raises(ValueError, match="未定義"):
        blend_service._validate_ratios({"グアテマラ": 1.0, "不明": 0.0})
    with pytest.raises(ValueError, match="合計"):
        blend_service._validate_ratios({"グアテマラ": 0.5})


def test_validate_ratios_fills_missing_beans():
    result = blend_service._validate_ratios({"グアテマラ": 1.0})
    assert result == {
        "グアテマラ": 1.0,
        "マンデリン": 0.0,
        "ブラジル": 0.0,
        "タンザニア": 0.0,
    }


def test_empty_history_returns_empty_list():
    with patch.object(blend_service, "_history_dataframe", return_value=pd.DataFrame()):
        assert blend_service.get_history() == []


def test_empty_history_suggest_and_predict_raise():
    empty = pd.DataFrame()
    with patch.object(blend_service, "_history_dataframe", return_value=empty):
        with pytest.raises(ValueError, match="履歴が0件"):
            blend_service.suggest_blends()
        with pytest.raises(ValueError, match="履歴が0件"):
            blend_service.predict_blend({"グアテマラ": 1.0})


def test_suggest_returns_untried_ratios_summing_to_one():
    history = pd.DataFrame(
        [
            {
                "グアテマラ": 1.0,
                "マンデリン": 0.0,
                "ブラジル": 0.0,
                "タンザニア": 0.0,
                "美味しさ": 8.0,
            }
        ]
    )
    candidates = pd.DataFrame(
        [
            {
                "グアテマラ": 0.25,
                "マンデリン": 0.25,
                "ブラジル": 0.25,
                "タンザニア": 0.25,
            }
        ]
    )
    predictions = pd.DataFrame({"美味しさ": [7.5]})
    response = type(
        "Response",
        (),
        {
            "candidates": candidates,
            "predictions": predictions,
            "variance": [0.25],
        },
    )()
    with (
        patch.object(blend_service, "_history_dataframe", return_value=history),
        patch.object(blend_service.CreateCandidates, "__call__", return_value=response),
    ):
        result = blend_service.suggest_blends()

    assert sum(result[0]["ratios"].values()) == pytest.approx(1.0)
    assert result[0]["ratios"] not in history[blend_service.BEANS].to_dict("records")


def test_record_rating_save_failure_propagates():
    with patch.object(
        blend_service,
        "insert_record_to_bigquery",
        side_effect=RuntimeError("save failed"),
    ):
        with pytest.raises(RuntimeError, match="save failed"):
            blend_service.record_rating({"グアテマラ": 1.0}, 8)
