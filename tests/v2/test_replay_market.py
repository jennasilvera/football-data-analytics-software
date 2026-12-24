"""A selected-record replay must not depend on superseded quotes or input order."""

from datetime import UTC, datetime, timedelta

from football_analytics.services.market import attach_market_records


def test_market_consensus_is_stable_for_selected_revisions_in_any_order():
    start = datetime(2020, 1, 1, tzinfo=UTC)
    def quote(identity, book, offset, home):
        at = start + timedelta(seconds=offset)
        return {"entity_id": identity, "record_id": identity, "payload": {
            "match_id": "m", "market_source_id": book, "home_decimal_odds": home,
            "draw_decimal_odds": 3.8, "away_decimal_odds": 5.1,
            "score_basis": "regulation_time", "metadata": {"source": book,
                "ingested_at": at.isoformat(), "available_at": at.isoformat(),
                "leakage_risk": "safe"},
        }}
    old = quote("a", "book-a", 0, 1.2)
    selected = [quote("m", "book-b", 1, 2.8), quote("n", "book-c", 2, 2.3),
                quote("z", "book-a", 3, 1.9)]
    forecast = {"forecast_id": "test", "match": {"match_id": "m"},
                "probabilities": {"home_win": 0.5, "draw": 0.3, "away_win": 0.2}}
    cutoff = start + timedelta(days=1)
    complete = attach_market_records(forecast, cutoff, [old, *selected])
    assert complete == attach_market_records(forecast, cutoff, reversed(selected))
    assert complete["market_disagreement"]["record_ids"] == ["m", "n", "z"]
