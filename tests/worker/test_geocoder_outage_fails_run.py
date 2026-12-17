"""A run whose geocoder was down must not report success.

On 2026-12-04 a 100-article ingest reported 100 succeeded and 0 failed while
every one of its 2270 geocoder calls returned HTTP 401.

The counters that would have shown it were already being recorded, per item.
They were already being read, by the run page. They never met, because the run
API reads provider health from the RUN result and a batch run's result carries
no node output at all. Both halves are tested here: the roll-up, and the
verdict that fails the run.
"""

from __future__ import annotations

import json

from backfield_db import AgateRun
from sqlmodel import Session, select
from worker.jobs import runs as run_jobs

HEALTH_KEY = "geocoder_provider_health"


def _counts(**overrides: int) -> dict[str, int]:
    base = {
        "auth_error": 0,
        "rate_limit": 0,
        "http_error": 0,
        "transport_error": 0,
        "attempted": 0,
        "matched": 0,
        "no_match": 0,
        "failed_call": 0,
        "skipped_no_credential": 0,
    }
    base.update(overrides)
    return base


def _item_payload(health: dict[str, dict[str, int]] | None) -> str:
    """One item's stored node output, shaped as the executor writes it.

    The geocode node's contribution is namespaced under its node id, which is
    why the roll-up has to look one level down as well as at the top.
    """
    payload: dict[str, object] = {"GeocodeAgent_1": {"places": {"areas": {}}}}
    if health is not None:
        payload["GeocodeAgent_1"] = {"places": {"areas": {}}, HEALTH_KEY: health}
    return json.dumps(payload)


def _batch_run(engine, graph_id: str, item_payloads: list[str | None]) -> str:
    from backfield_db import AgateProcessedItem

    with Session(engine) as session:
        run = AgateRun(graph_id=graph_id, status="running")
        session.add(run)
        session.commit()
        session.refresh(run)
        run_id = str(run.id)
        for index, payload in enumerate(item_payloads):
            session.add(
                AgateProcessedItem(
                    run_id=run_id,
                    source_file=f"batch/{index}.json",
                    input_json=json.dumps({"text": "Story."}),
                    result_json=payload,
                    # Every item succeeded. That is the 2026-12-04 shape: the
                    # items really did finish, with no geometry to show for it.
                    status="succeeded",
                )
            )
        session.commit()
        return run_id


def test_a_total_auth_failure_fails_the_run(batch_engine):
    engine, graph_id = batch_engine
    health = {"pelias": _counts(attempted=20, auth_error=20, failed_call=20)}
    run_id = _batch_run(engine, graph_id, [_item_payload(health) for _ in range(5)])

    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        assert run.status == "failed", (
            "a run whose geocoder rejected every call reported success"
        )
        assert run.error_message is not None
        assert "pelias" in run.error_message
        assert "100 of 100 calls failed" in run.error_message

        # The roll-up: the counters now reach the run, summed across items.
        payload = json.loads(run.result_json or "{}")
        assert payload[HEALTH_KEY]["pelias"]["auth_error"] == 100
        assert payload[HEALTH_KEY]["pelias"]["attempted"] == 100
        # The existing item summary is preserved beside it.
        assert len(payload["items"]) == 5


def test_a_run_of_genuine_no_matches_still_succeeds(batch_engine):
    """The negative control for the threshold itself.

    Same number of lookups, same empty geometry, but the provider answered
    every time. If this run also failed, the signal would just be counting
    empty results, and a normal ingest would fail constantly.
    """
    engine, graph_id = batch_engine
    health = {"pelias": _counts(attempted=20, no_match=20)}
    run_id = _batch_run(engine, graph_id, [_item_payload(health) for _ in range(5)])

    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        assert run.status == "succeeded"
        assert run.error_message is None


def test_the_counters_reach_the_run(batch_engine):
    """The aggregation half, on its own.

    Per-item counters existed before this change and never reached the run,
    because the run API reads provider health from the run result and declines
    to scan item results (it would make the run page wait on run size). So the
    roll-up happens once, here, when the run finalizes.
    """
    engine, graph_id = batch_engine
    health = {"pelias": _counts(attempted=20, no_match=20)}
    run_id = _batch_run(engine, graph_id, [_item_payload(health) for _ in range(5)])

    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        payload = json.loads(run.result_json or "{}")
        assert payload[HEALTH_KEY]["pelias"]["no_match"] == 100
        assert payload[HEALTH_KEY]["pelias"]["attempted"] == 100


def test_a_healthy_run_still_succeeds(batch_engine):
    engine, graph_id = batch_engine
    health = {"pelias": _counts(attempted=20, matched=18, no_match=2)}
    run_id = _batch_run(engine, graph_id, [_item_payload(health) for _ in range(5)])

    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        assert run.status == "succeeded"


def test_a_run_with_no_geocoding_at_all_still_succeeds(batch_engine):
    """Most graphs never call a geocoder. They must be unaffected."""
    engine, graph_id = batch_engine
    run_id = _batch_run(engine, graph_id, [_item_payload(None) for _ in range(3)])

    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        assert run.status == "succeeded"
        payload = json.loads(run.result_json or "{}")
        assert HEALTH_KEY not in payload


def test_an_already_failed_item_still_reports_the_item_failure(batch_engine):
    """A real item failure keeps its own message; it is the more specific cause."""
    from backfield_db import AgateProcessedItem

    engine, graph_id = batch_engine
    health = {"pelias": _counts(attempted=20, auth_error=20, failed_call=20)}
    run_id = _batch_run(engine, graph_id, [_item_payload(health) for _ in range(2)])
    with Session(engine) as session:
        item = session.exec(
            select(AgateProcessedItem).where(AgateProcessedItem.run_id == run_id)
        ).first()
        assert item is not None
        item.status = "failed"
        item.error_message = "item blew up"
        session.add(item)
        session.commit()

    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        assert run.status == "failed"
        assert "file task(s) failed" in (run.error_message or "")


def test_the_threshold_is_configurable(batch_engine, monkeypatch):
    """A site that tolerates more failure can say so, within (0, 1]."""
    engine, graph_id = batch_engine
    health = {"pelias": _counts(attempted=20, http_error=4, failed_call=4, matched=16)}
    run_id = _batch_run(engine, graph_id, [_item_payload(health) for _ in range(5)])

    monkeypatch.setenv("BACKFIELD_GEOCODER_ERROR_RATIO_THRESHOLD", "0.1")
    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        assert run.status == "failed"


def test_the_same_block_echoed_by_two_nodes_is_counted_once(batch_engine):
    """Measured on real data: the roll-up was returning exactly double.

    A downstream node that passes its upstream state through carries a verbatim
    copy of the geocode node's health block. On run 65aa2997 every item holds
    the identical block under both ``geocode_agent`` and ``stylebook_output``,
    so summing every occurrence reported 448 auth errors where there were 224.
    """
    engine, graph_id = batch_engine
    health = {"pelias": _counts(attempted=20, auth_error=20, failed_call=20)}
    echoed = json.dumps(
        {
            "geocode_agent": {"places": {"areas": {}}, HEALTH_KEY: health},
            "stylebook_output": {"places": {"areas": {}}, HEALTH_KEY: health},
        }
    )
    run_id = _batch_run(engine, graph_id, [echoed])

    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        payload = json.loads(run.result_json or "{}")
        assert payload[HEALTH_KEY]["pelias"]["attempted"] == 20, "counted twice"
        assert payload[HEALTH_KEY]["pelias"]["auth_error"] == 20


def test_two_genuinely_different_blocks_are_both_counted(batch_engine):
    """The dedupe keys on the block's value, so distinct blocks still sum."""
    engine, graph_id = batch_engine
    payload = json.dumps(
        {
            "geocode_agent": {
                HEALTH_KEY: {"pelias": _counts(attempted=20, matched=20)}
            },
            "second_geocode": {
                HEALTH_KEY: {"pelias": _counts(attempted=5, matched=5)}
            },
        }
    )
    run_id = _batch_run(engine, graph_id, [payload])

    with Session(engine) as session:
        run_jobs.finalize_s3_parent_run_in_session(session, run_id)

    with Session(engine) as session:
        run = session.get(AgateRun, run_id)
        assert run is not None
        counts = json.loads(run.result_json or "{}")[HEALTH_KEY]["pelias"]
        assert counts["attempted"] == 25
