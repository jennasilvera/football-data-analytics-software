"""Read-only replay of a forecast from exact recorded operational inputs."""

from datetime import datetime
from typing import Any

from football_analytics.data.contracts import ensure_utc
from football_analytics.data.serialization import json_safe, match_from_dict
from football_analytics.models.postprocessing import content_id
from football_analytics.services.forecasting import forecast_match
from football_analytics.services.lineage import attach_operational_lineage, forecast_lineage
from football_analytics.services.market import attach_market_records
from football_analytics.storage.repository import Repository, RepositoryIntegrityError


def replay_forecast(repo: Repository, forecast_id: str) -> dict[str, Any]:
    lineage = forecast_lineage(repo, forecast_id)
    report: dict[str, Any] = {
        "forecast_id": forecast_id, "comparison": "exact_json_content_identity",
        "note": "Read-only replay with current implementation; not current serving approval",
    }
    if lineage["status"] == "unavailable":
        return {**report, "status": "unavailable", "reason": lineage["reason"]}
    stored = repo.get("forecast", forecast_id)["payload"]
    stored_body = {key: value for key, value in stored.items() if key != "forecast_id"}
    if (stored.get("forecast_id") != forecast_id or
            content_id("forecast_", stored_body) != forecast_id):
        raise RepositoryIntegrityError("Stored forecast content identity mismatch.")
    prediction_time = ensure_utc(datetime.fromisoformat(stored["prediction_time"]))
    report.update(prediction_time=prediction_time.isoformat(), method=stored["method"])
    inputs: dict[str, Any] = {}
    odds = []
    for reference in lineage["records"]:
        try:
            record = repo.get_record(reference["record_id"], as_of=prediction_time)
        except KeyError as exc:
            raise RepositoryIntegrityError(
                "Replay input was not visible at prediction time."
            ) from exc
        if reference["role"] == "market_record_id":
            odds.append(record)
        else:
            inputs[reference["role"]] = record["payload"]
    replayed = forecast_match(
        inputs["model_record_id"], match_from_dict(inputs["match_record_id"]["match"]),
        prediction_time=prediction_time, method=stored["method"],
    )
    replayed = attach_market_records(replayed, prediction_time, odds)
    refs = stored["operational_lineage"]
    replayed = attach_operational_lineage(
        replayed, **{key: refs[key] for key in (
            "model_record_id", "metrics_record_id", "approval_record_id", "match_record_id"
        )},
    )
    replayed = json_safe(replayed)
    changed = sorted(
        key for key in (set(stored) | set(replayed)) - {"forecast_id"}
        if (key not in stored or key not in replayed or
            content_id("field_", stored[key]) != content_id("field_", replayed[key]))
    )
    return {
        **report, "status": "matched" if replayed["forecast_id"] == forecast_id else "mismatch",
        "replayed_forecast_id": replayed["forecast_id"], "changed_fields": changed,
        "input_record_ids": [row["record_id"] for row in lineage["records"]],
    }
