from datetime import datetime
from typing import Any, Mapping, cast

import torch

from src.config import (
    BEANS,
    BQ_DATASET_ID,
    BQ_TABLE_ID,
    SAMPLE_EXPERIMENT_TYPE,
    SAMPLE_USER_ID,
)
from src.model.return_candidates import CandidatesRequest, CreateCandidates
from src.services.extract_dataframe_from_bigquery import (
    extract_dataframe_from_bigquery,
)
from src.services.insert_to_bigquery import (
    InsertRecordData,
    insert_record_to_bigquery,
)


def _history_dataframe():
    df = extract_dataframe_from_bigquery(
        dataset_id=BQ_DATASET_ID,
        table_id=BQ_TABLE_ID,
        user_id=SAMPLE_USER_ID,
        experiment_type=SAMPLE_EXPERIMENT_TYPE,
    )
    if df.empty:
        return df
    return df.reindex(columns=[*BEANS, "美味しさ"], fill_value=0.0)


def _validate_ratios(ratios: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(ratios, Mapping):
        raise ValueError("ratios は豆の名前から割合への辞書で指定してください。")

    unknown = set(ratios) - set(BEANS)
    if unknown:
        raise ValueError(f"未定義の豆があります: {', '.join(sorted(unknown))}")

    result = {bean: 0.0 for bean in BEANS}
    for bean, value in ratios.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{bean} の割合は数値で指定してください。")
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{bean} の割合は0〜1で指定してください。")
        result[bean] = value

    if abs(sum(result.values()) - 1.0) > 1e-6:
        raise ValueError("割合の合計は1である必要があります。")
    return result


def _validate_rating(rating: Any) -> float:
    if isinstance(rating, bool) or not isinstance(rating, (int, float)):
        raise ValueError("評価は数値で指定してください。")
    rating = float(rating)
    if not 1.0 <= rating <= 10.0:
        raise ValueError("評価は1〜10で指定してください。")
    return rating


def get_history() -> list[dict[str, Any]]:
    df = _history_dataframe()
    if df.empty:
        return []
    return df.to_dict(orient="records")


def suggest_blends(num_candidates: int = 3) -> list[dict[str, Any]]:
    if isinstance(num_candidates, bool) or not isinstance(num_candidates, int):
        raise ValueError("候補数は整数で指定してください。")
    if not 1 <= num_candidates <= 10:
        raise ValueError("候補数は1〜10で指定してください。")

    df = _history_dataframe()
    if df.empty:
        raise ValueError("履歴が0件のため、配合を提案できません。")

    response = CreateCandidates()(
        CandidatesRequest(
            X_train=df[BEANS],
            Y_train=df[["美味しさ"]],
            num_candidates=num_candidates,
            bounds=[[0.0] * len(BEANS), [1.0] * len(BEANS)],
        )
    )
    if response.candidates.empty:
        return []

    results = []
    for position, (_, row) in enumerate(response.candidates.iterrows()):
        prediction_value = cast(
            float,
            response.predictions.iat[position, 0],
        )
        prediction = float(prediction_value)
        variance = float(response.variance[position])
        results.append(
            {
                "ratios": {bean: float(row[bean]) for bean in BEANS},
                "prediction": prediction,
                "std": variance**0.5,
            }
        )
    return results


def _trained_model():
    df = _history_dataframe()
    if df.empty:
        raise ValueError("履歴が0件のため、予測できません。")
    response = CreateCandidates()(
        CandidatesRequest(
            X_train=df[BEANS],
            Y_train=df[["美味しさ"]],
            num_candidates=1,
            bounds=[[0.0] * len(BEANS), [1.0] * len(BEANS)],
        )
    )
    return response.gp_model


def predict_blend(ratios: Mapping[str, Any]) -> dict[str, float]:
    validated = _validate_ratios(ratios)
    model = _trained_model()
    device = next(model.parameters()).device
    x = torch.tensor(
        [[validated[bean] for bean in BEANS]],
        dtype=torch.float64,
        device=device,
    )
    model.eval()
    with torch.no_grad():
        posterior = model.posterior(x)
        prediction = posterior.mean.squeeze(-1).item()
        variance = posterior.variance.squeeze(-1).item()
    return {"prediction": float(prediction), "std": float(variance**0.5)}


def record_rating(
    ratios: Mapping[str, Any],
    rating: Any,
) -> None:
    validated = _validate_ratios(ratios)
    validated_rating = _validate_rating(rating)
    record = InsertRecordData(
        user_id=SAMPLE_USER_ID,
        timestamp=datetime.now().isoformat(),
        experiment_type=SAMPLE_EXPERIMENT_TYPE,
        rating=validated_rating,
        ingredients=[{"材料名": bean, "分量": validated[bean]} for bean in BEANS],
    )
    insert_record_to_bigquery(
        record,
        dataset_id=BQ_DATASET_ID,
        table_id=BQ_TABLE_ID,
    )
