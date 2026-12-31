"""Notices about new place name answers, from the story to the message.

Stories go through the extraction step and the save, and fake services take the messages. These
tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with PostGIS, migrated to head.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from backfield_db import StylebookPlaceNameAnswer, SubstrateLocationSearchRebuild
from backfield_entities.entities.location import notice_settings as conf
from backfield_entities.entities.location import place_name_notices as store
from backfield_entities.entities.location.place_name_notices import RETRY_AFTER, SENDER_TURN
from sqlalchemy import text as sql_text
from sqlmodel import Session
from stylebook_api.routers import stylebook_place_names
from worker.jobs import notices as notices_job
from worker.notices import sender
from worker.notices.transports import SendResult

from tests.project_helpers import dispose_test_engines  # noqa: F401 (autouse fixture)
from tests.worker.test_place_name_fallback_postgres import (
    _CALIF,
    _CALIF_CHECK,
    _CITY,
    _Model,
    _Newsroom,
    editor,  # noqa: F401
    newsroom,  # noqa: F401
)
from tests.worker.test_place_name_undo_postgres import _Desk, desk  # noqa: F401

pytestmark = pytest.mark.skipif(
    not os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "").startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_ONE = "https://x.test/1"
_COLUMBIA = ("Columbia", "city")
_OK = SendResult(True)
_DOWN = SendResult(False, "HTTP 503")


def _url(number: int) -> str:
    return f"https://x.test/{number}"


class _Office:
    """The two services and a clock."""

    def __init__(self, room: _Newsroom) -> None:
        self.room = room
        self.now = datetime.now(UTC)
        self.messages: dict[str, list[str]] = {"email": [], "slack": []}
        self.answers: dict[str, Callable[[str], SendResult]] = {}

    def _service(self, name: str) -> Callable[..., SendResult]:
        def send(_settings: Any, text: str) -> SendResult:
            result = self.answers.get(name, lambda _text: _OK)(text)
            if result.accepted:
                self.messages[name].append(text)
            return result

        return send

    def send(self, after: timedelta = timedelta(0)) -> dict[str, int]:
        # Not before the notices that the database has just saved with its own clock.
        self.now = max(self.now, datetime.now(UTC)) + after
        return sender.send_due_notices(
            self.room.engine,
            conf.notice_settings(),
            senders={name: self._service(name) for name in self.messages},
            now=lambda: self.now,
            sleep=lambda _seconds: None,
        )

    def counts(self) -> tuple[int, int]:
        return len(self.messages["email"]), len(self.messages["slack"])

    def states(self) -> list[tuple[Any, ...]]:
        """Kind, destination, and status of each delivery."""
        return self.room.sql(
            "SELECT n.kind, d.destination, d.status FROM stylebook_place_name_notice n "
            "JOIN stylebook_place_name_notice_delivery d ON d.notice_id = n.id "
            "WHERE n.organization_id = :o ORDER BY n.id, d.destination"
        )

    def kinds(self) -> list[str]:
        return self.room.sql(
            "SELECT kind FROM stylebook_place_name_notice WHERE organization_id = :o ORDER BY id"
        )


@pytest.fixture
def office(newsroom: _Newsroom, monkeypatch: pytest.MonkeyPatch) -> _Office:  # noqa: F811
    found = _Office(newsroom)
    # The next daily time is an hour away, so nothing of today is due for the daily message.
    soon = (found.now + timedelta(hours=1)).strftime("%H:%M")
    monkeypatch.setenv(conf.DAILY_AT_ENV, soon)
    monkeypatch.setenv(conf.LINK_HELP_ENV, "Open the tunnel first.")
    return found


_TOMORROW = timedelta(hours=2)


def _learn(room: _Newsroom, number: int = 1) -> None:
    room.run(_Model(_CALIF, _CALIF_CHECK), _CITY, url=_url(number))


def _learn_texas(room: _Newsroom) -> None:
    room.run(
        _Model({"Dallas, Tex.": ("US-TX", "Tex.")}, {"Tex.": "US-TX"}),
        ("Dallas, Tex.", "city"),
        url=_url(99),
    )


def _one_story(room: _Newsroom, number: int = 1) -> None:
    room.run(_Model({"Columbia": ("US-MD", None)}), _COLUMBIA, url=_url(number))


def _unsure(room: _Newsroom, name: str = "Springfield", number: int = 1) -> None:
    room.run(_Model({name: "not_sure"}), (name, "city"), url=_url(number))


# --- the acceptance criteria -----------------------------------------------------------------


def test_one_spelling_in_twenty_stories_gives_one_message(office: _Office) -> None:
    for number in range(20):
        _learn(office.room, number)

    assert office.send() == {"email": 1, "slack": 1}
    assert office.send(timedelta(days=2)) == {"email": 0, "slack": 0}

    assert office.counts() == (1, 1)
    assert office.kinds() == ["spelling"]


def test_two_spellings_that_wait_are_in_one_message(office: _Office) -> None:
    _learn(office.room)
    _learn_texas(office.room)

    assert office.send() == {"email": 2, "slack": 2}
    for texts in office.messages.values():
        [text] = texts
        assert "“Calif.”" in text and "“Tex.”" in text


def test_the_message_says_everything(office: _Office) -> None:
    _learn(office.room)
    [answer] = office.room.sql(
        "SELECT id FROM stylebook_place_name_answer WHERE organization_id = :o"
    )
    [book] = office.room.sql("SELECT slug FROM stylebook WHERE organization_id = :o")

    office.send()

    link = f"http://localhost:5175/stylebook/{book}/place-names?answer={answer}"
    assert office.messages["email"] == [
        "Backfield has news about how it reads place names in stories.\n\n"
        "“Calif.” was not recognized as a state. A story said “Los Angeles, Calif.”, but our "
        "list only has “CA” and “California”. The AI read it as California. "
        "We now read “Calif.” this way in every story.\n"
        "Story: Article – https://x.test/1\n"
        "Sentence: “The story of https://x.test/1.”\n"
        f"Is this wrong? Undo it here: {link}\n\n"
        "Open the tunnel first."
    ]
    [slack] = office.messages["slack"]
    assert f"<{link}>" in slack and "<https://x.test/1>" in slack


def test_the_daily_message_has_answers_for_one_story_and_reviews(office: _Office) -> None:
    _one_story(office.room)
    _unsure(office.room, number=2)

    assert office.send() == {"email": 0, "slack": 0}, "they wait for the set time"
    assert office.send(_TOMORROW) == {"email": 2, "slack": 2}
    assert office.send(timedelta(days=1)) == {"email": 0, "slack": 0}, "an empty day"

    assert office.counts() == (1, 1)
    [text] = office.messages["email"]
    assert "The AI read it as Columbia, Maryland, for this story only." in text
    assert "“Springfield” needs a person. The AI was not sure" in text
    assert "Decide here: http://localhost:5175/stylebook/" in text


def test_a_sender_that_was_down_at_the_set_time_catches_up(office: _Office) -> None:
    _one_story(office.room)
    office.send()

    assert office.send(timedelta(days=3, hours=5)) == {"email": 1, "slack": 1}


def test_a_solved_place_is_still_in_the_daily_message(
    office: _Office,
    desk: _Desk,  # noqa: F811
) -> None:
    _unsure(office.room)
    [place] = office.room.sql("SELECT id FROM substrate_location WHERE project_id = :p")
    response = desk.client.patch(
        f"/v1/locations/{place}",
        params={"project_slug": office.room.slug},
        json={"name": "Springfield, IL"},
    )
    assert response.status_code == 200, response.text

    office.send(_TOMORROW)

    [text] = office.messages["email"]
    assert "“Springfield” needs a person." in text
    assert "Somebody solved this already." in text


def test_two_hundred_notices_are_all_sent(office: _Office) -> None:
    room = office.room
    room.sql(
        "WITH answer AS (INSERT INTO stylebook_place_name_answer (organization_id, kind, name_key, "
        "name_text, code, first_project_id, first_story_key, first_sentence, first_full_name, "
        "model) SELECT :o, 'state_or_country', 'k' || i, 'Name' || i || ';', 'US-CA', :p, "
        "'[1, \"url\", \"u\"]', "
        "repeat('A & B <go> ', 60), 'Town, Name' || i || ';', 'm' FROM generate_series(1, 200) i "
        "RETURNING id), notice AS (INSERT INTO stylebook_place_name_notice (organization_id, "
        "kind, answer_id) SELECT :o, 'spelling', id FROM answer RETURNING id) "
        "INSERT INTO stylebook_place_name_notice_delivery (notice_id, destination) "
        "SELECT id, d FROM notice, (VALUES ('email'), ('slack')) v(d) RETURNING notice_id"
    )
    ids = room.sql("SELECT id FROM stylebook_place_name_answer WHERE organization_id = :o")
    assert len(ids) == 200

    assert office.send(timedelta(hours=1)) == {"email": 200, "slack": 200}

    for name, texts in office.messages.items():
        for number, answer in enumerate(sorted(ids), start=1):
            having = [t for t in texts if f"“Name{number};” was not recognized" in t]
            assert len(having) == 1, (name, number)
            assert f"place-names?answer={answer}{'>' if name == 'slack' else chr(10)}" in having[0]
    assert len(office.messages["email"]) == 1
    assert max(map(len, office.messages["slack"])) <= 4000
    assert all(state == "sent" for _kind, _destination, state in office.states())


@pytest.mark.parametrize(
    ("variable", "word"), [(conf.SNS_TOPIC_ENV, "email"), (conf.SLACK_WEBHOOK_ENV, "Slack")]
)
def test_without_one_destination_the_ai_is_off_and_the_page_says_why(
    office: _Office,
    desk: _Desk,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    word: str,
) -> None:
    _learn(office.room)
    monkeypatch.delenv(variable)
    model = _Model({})

    office.room.run(model, _CITY, url=_url(2))

    assert model.calls == 0
    assert office.room.sql(
        "SELECT count(*) FROM substrate_place_name_answer_use WHERE project_id = :p"
    ) == [1], "the saved answer is not used"
    page = desk.client.get(f"{desk.base}/answers").json()
    assert page["learning"] is False
    assert page["off_reason"].startswith(f"The AI is off, because the {word} address")

    # An undone answer still sends its place to review.
    desk.undo("calif")
    office.room.run(model, _CITY, url=_url(3))
    assert office.room.reasons()[-1] == "answer_undone"


def test_the_ai_is_off_for_an_organization_without_notices(
    office: _Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(conf.ORGANIZATION_ENV, "another-newsroom")
    model = _Model({})
    office.room.run(model, _CITY)
    assert (model.calls, office.kinds()) == (0, [])


def test_email_works_while_slack_fails(
    office: _Office,
    desk: _Desk,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _learn(office.room)
    office.answers["slack"] = lambda _text: _DOWN

    assert office.send() == {"email": 1, "slack": 0}
    for wait in RETRY_AFTER:
        assert office.send(wait - timedelta(seconds=1)) == {"email": 0, "slack": 0}
        assert office.states()[1] == ("spelling", "slack", "waiting")
        office.send(timedelta(seconds=1))
    assert office.counts() == (1, 0)
    assert office.states() == [("spelling", "email", "sent"), ("spelling", "slack", "failed")]
    [item] = desk.client.get(f"{desk.base}/answers").json()["items"]
    assert (item["notice"]["email"], item["notice"]["slack"]) == ("sent", "failed")

    # One more try each day.
    tries: list[str] = []
    office.answers["slack"] = lambda text: tries.append(text) or _DOWN
    for _hour in range(48):
        office.send(timedelta(hours=1))
    assert len(tries) == 2

    # The button tries again at once, and the email does not go out a second time.
    office.answers.clear()
    started: list[bool] = []
    monkeypatch.setattr(
        stylebook_place_names, "enqueue_notice_sender", lambda: started.append(True)
    )
    path = f"{desk.base}/notices/{item['notice']['id']}/send-again"
    assert desk.client.post(path).status_code == 202
    assert started == [True]
    assert office.send() == {"email": 0, "slack": 1}
    assert office.counts() == (1, 1)
    assert desk.client.post(path).status_code == 202
    office.send(timedelta(days=1))
    assert office.counts() == (1, 1), "what was sent stays sent"


def test_a_story_of_another_organization_causes_no_message(office: _Office) -> None:
    from backfield_entities.catalog.project_teardown import delete_project

    other = _Newsroom(office.room.engine)
    try:
        model = _Model({})
        other.run(model, _CITY)
        assert model.calls == 0
        assert _Office(other).kinds() == []

        # Also when it has a notice: each way to send takes only the organization of the settings.
        [answer] = other.sql(
            "INSERT INTO stylebook_place_name_answer (organization_id, kind, name_key, name_text, "
            "code, first_story_key, first_full_name, model) VALUES (:o, 'state_or_country', 'x', "
            "'X.', 'US-CA', '[1, \"url\", \"u\"]', 'Y, X.', 'm') RETURNING id"
        )
        [notice] = other.sql(
            "INSERT INTO stylebook_place_name_notice (organization_id, kind, answer_id) "
            "VALUES (:o, 'spelling', :a) RETURNING id",
            a=answer,
        )
        other.sql(
            "INSERT INTO stylebook_place_name_notice_delivery (notice_id, destination, status) "
            "VALUES (:n, 'email', 'failed') RETURNING notice_id",
            n=notice,
        )
        with Session(other.engine) as session:
            assert store.send_again(
                session, organization_id=other.organization_id, notice_id=notice, now=office.now
            )
            session.commit()
        assert office.send(timedelta(days=2)) == {"email": 0, "slack": 0}
    finally:
        with Session(other.engine) as session:
            delete_project(session, other.project_id)
            session.commit()
        other.sql("DELETE FROM backfield_workspace WHERE organization_id = :o")
        other.sql("DELETE FROM stylebook WHERE organization_id = :o")
        other.sql("DELETE FROM backfield_organization WHERE id = :o")


# --- which notices ----------------------------------------------------------------------------


def test_a_new_run_makes_no_second_notice(office: _Office) -> None:
    for policy in ("smart_merge", "replace", "smart_merge"):
        office.room.run(_Model({"Springfield": "not_sure"}), ("Springfield", "city"), policy=policy)
    assert office.kinds() == ["review"]

    office.send(_TOMORROW)
    [text] = office.messages["email"]
    assert "Decide here:" in text, "the notice shows the place that the story has now"

    office.room.run(_Model({"Springfield": "not_sure"}), ("Springfield", "city"), policy="replace")
    assert office.kinds() == ["review"]


def test_a_new_text_of_the_story_makes_no_second_review(office: _Office) -> None:
    """The story with the new text gets a new answer with the same meaning."""
    model = _Model({"Columbia": ("US-MD", None)})
    for body in ("One.", "Two."):
        [place] = office.room.extract(model, _COLUMBIA, body=body)
        entry = office.room.entry(place, point=[-81, 34], admin={"country": "US", "state": "SC"})
        office.room.save(entry, body=body)
    assert office.kinds() == ["story", "review", "story"]


def test_a_notice_goes_back_with_a_story_that_goes_back(office: _Office) -> None:
    for body in ("One Springfield.", "Two Springfield.", "One Springfield."):
        office.room.run(
            _Model({"Springfield": "not_sure"}), ("Springfield", "city"), body=body
        )
    assert office.kinds() == ["review"]
    office.send(_TOMORROW)
    assert "Sentence: “One Springfield.”" in office.messages["email"][0]


def test_the_page_shows_the_result_that_the_story_came_back_to(
    office: _Office,
    desk: _Desk,  # noqa: F811
) -> None:
    for answer in ("not_sure", RuntimeError("no answer"), "not_sure"):
        office.room.run(_Model({"Springfield": answer}), ("Springfield", "city"))
    assert office.kinds() == ["review", "review"]
    [item] = desk.client.get(f"{desk.base}/unresolved").json()["items"]
    assert item["reason"] == "The AI was not sure which place the story means."
    assert item["notice"]


def test_two_ways_to_write_one_name_add_nothing_in_a_new_run(office: _Office) -> None:
    names = ("St Springfield", "St. Springfield")
    for _run in range(3):
        office.room.run(
            _Model(dict.fromkeys(names, "not_sure")), *((name, "city") for name in names)
        )
    assert office.room.sql(
        "SELECT count(*) FROM substrate_place_name_answer_use WHERE project_id = :p"
    ) == [2]


def test_a_run_that_stopped_still_gives_the_address_of_its_story(office: _Office) -> None:
    """The story is known by the id of its source first, and by its address second."""
    office.room.extract(_Model(_CALIF, _CALIF_CHECK), _CITY)
    office.room.sql(
        "UPDATE stylebook_place_name_answer SET first_story_key = :key, "
        "story_keys = json_build_array(CAST(:key AS text), first_story_key) "
        "WHERE organization_id = :o RETURNING id",
        key='[1, "id", "news", "77"]',
    )
    office.send(timedelta(minutes=11))
    assert "Story: https://x.test/1\n" in office.messages["email"][0]


def test_a_notice_has_the_time_of_its_save(office: _Office) -> None:
    """Not the start of the transaction, which can be before the daily time."""
    with Session(office.room.engine) as session:
        session.connection().execute(sql_text("SELECT pg_sleep(0.3)"))
        row = StylebookPlaceNameAnswer(
            organization_id=office.room.organization_id,
            kind="state_or_country",
            name_key="x",
            name_text="X.",
            code="US-CA",
            first_story_key="[]",
            first_full_name="Y, X.",
            model="m",
        )
        session.add(row)
        session.flush()
        store.add_answer_notice(session, row)
        session.commit()
    assert office.room.sql(
        "SELECT n.created_at - a.created_at > interval '0.2 seconds' FROM "
        "stylebook_place_name_notice n JOIN stylebook_place_name_answer a ON a.id = n.answer_id "
        "WHERE n.organization_id = :o"
    ) == [True]


def test_a_review_says_that_its_answer_was_undone(
    office: _Office,
    desk: _Desk,  # noqa: F811
) -> None:
    [place] = office.room.extract(_Model(_CALIF, _CALIF_CHECK), _CITY)
    office.room.save(
        office.room.entry(place, point=[-76.6, 39.3], admin={"country": "US", "state": "MD"})
    )
    office.send()
    office.messages["email"].clear()
    # Only the answer: the undo of the page also gives the place another reason.
    office.room.undo("calif")
    office.send(_TOMORROW)
    [text] = office.messages["email"]
    assert "The AI had read it as California. This answer was undone, and we do not use" in text


def test_the_button_works_after_the_daily_time_was_changed(
    office: _Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    _one_story(office.room)
    office.answers["slack"] = lambda _text: _DOWN
    office.send(_TOMORROW)
    office.answers.clear()
    monkeypatch.setenv(conf.DAILY_AT_ENV, (office.now + timedelta(hours=9)).strftime("%H:%M"))
    assert office.send(RETRY_AFTER[0])["slack"] == 1


def test_the_status_goes_with_the_newest_use(
    office: _Office,
    desk: _Desk,  # noqa: F811
) -> None:
    _unsure(office.room)
    office.send(_TOMORROW)
    office.room.run(_Model({"Springfield": "not_sure"}), ("Springfield", "city"), policy="replace")
    newest, _old = desk.client.get(f"{desk.base}/unresolved").json()["items"]
    assert (newest["state"], newest["notice"]["email"]) == ("waiting", "sent")


def test_another_result_is_another_notice(office: _Office) -> None:
    name = "Los Angeles, Calif."
    for spelling in ("US-CO", "US-MD"):
        office.room.run(_Model({name: ("US-CA", "Calif.")}, {"Calif.": spelling}), _CITY)
    assert office.kinds() == ["review", "review"]

    office.send(_TOMORROW)
    [text] = office.messages["email"]
    assert "In the story it read California. For the spelling alone it read Colorado. " in text
    assert "For the spelling alone it read Maryland. We used neither." in text


def test_an_undo_is_no_news_but_a_later_story_is(
    office: _Office,
    desk: _Desk,  # noqa: F811
) -> None:
    _learn(office.room)
    desk.undo("calif")
    office.room.run(_Model({}), _CITY)
    assert office.kinds() == ["spelling"], "the editor asked for this review"

    office.room.run(_Model({}), _CITY, url=_url(2))
    assert office.kinds() == ["spelling", "review"]


def test_an_answer_and_its_review_are_two_notices(office: _Office) -> None:
    """The answer is good, and the point is in another state."""
    places = office.room.extract(_Model(_CALIF, _CALIF_CHECK), _CITY)
    office.room.save(
        office.room.entry(places[0], point=[-76.6, 39.3], admin={"country": "US", "state": "MD"})
    )
    assert office.kinds() == ["spelling", "review"]
    office.send(_TOMORROW)
    [text] = office.messages["email"]
    assert "The point on the map is in another state or country. The AI had read it as" in text


def test_an_answer_that_is_undone_before_it_is_sent_says_so(
    office: _Office,
    desk: _Desk,  # noqa: F811
) -> None:
    _learn(office.room)
    desk.undo("calif")

    assert office.send() == {"email": 1, "slack": 1}

    [text] = office.messages["email"]
    assert "The AI read it as California. An editor undid this answer, and we do not" in text
    assert "in every story" not in text
    assert "Sentence: “The story of" in text and "See it here: http" in text


def test_a_missing_sentence_is_said(office: _Office) -> None:
    _learn(office.room)
    office.room.sql(
        "UPDATE stylebook_place_name_answer SET first_sentence = '' WHERE organization_id = :o "
        "RETURNING id"
    )
    office.send()
    assert (
        "The sentence is not available. The full name is “Los Angeles, Calif.”."
        in office.messages["email"][0]
    )


def test_an_answer_waits_a_little_for_its_story(office: _Office) -> None:
    """The answer is saved while the story is still processed."""
    office.room.extract(_Model(_CALIF, _CALIF_CHECK), _CITY)
    assert office.send() == {"email": 0, "slack": 0}
    assert office.send(timedelta(minutes=11)) == {"email": 1, "slack": 1}, "the run failed"


def test_a_notice_is_saved_with_its_answer_or_not_at_all(
    office: _Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backfield_entities.entities.location import place_name_answers

    def broken(*_args: Any) -> None:
        raise RuntimeError("stop")

    monkeypatch.setattr(place_name_answers, "add_answer_notice", broken)
    try:
        office.room.extract(_Model(_CALIF, _CALIF_CHECK), _CITY)
    except RuntimeError:
        pass
    assert office.room.sql(
        "SELECT count(*) FROM stylebook_place_name_answer WHERE organization_id = :o"
    ) == [0]


# --- the sender -------------------------------------------------------------------------------


def test_a_pause_keeps_the_notices(office: _Office, monkeypatch: pytest.MonkeyPatch) -> None:
    _learn(office.room)
    monkeypatch.setenv(conf.PAUSED_ENV, "1")
    assert office.send(timedelta(days=3)) == {}
    monkeypatch.setenv(conf.PAUSED_ENV, "0")
    assert office.send() == {"email": 1, "slack": 1}


def test_two_senders_send_one_message(office: _Office) -> None:
    _learn(office.room)
    inside, go_on = threading.Event(), threading.Event()

    def slow(_text: str) -> SendResult:
        inside.set()
        assert go_on.wait(20)
        return _OK

    office.answers["email"] = slow
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(office.send)
        assert inside.wait(20)
        # No transaction is open while the service answers, so no connection is in use.
        assert office.room.engine.pool.checkedout() == 0
        other = _Office(office.room)
        assert other.send()["email"] == 0
        go_on.set()
        assert first.result(20)["email"] == 1
    assert len(office.messages["email"]) == 1


def test_a_sender_that_stops_loses_nothing(office: _Office) -> None:
    """It stops after the service took the message and before that is saved."""
    _learn(office.room)

    class _Killed(BaseException):
        pass

    def die(text: str) -> SendResult:
        office.messages["email"].append(text)
        raise _Killed

    office.answers["email"] = die
    original = store.end_turn
    store.end_turn = lambda *_args: None  # a killed process gives nothing back
    try:
        with pytest.raises(_Killed):
            office.send()
    finally:
        store.end_turn = original
    office.answers.clear()

    assert office.send()["email"] == 0, "the turn is still taken"
    assert office.send(SENDER_TURN) == {"email": 1, "slack": 0}
    assert len(office.messages["email"]) == 2, "a message can arrive twice, and none is lost"


def test_a_sender_that_was_too_slow_stops(office: _Office) -> None:
    """Its turn ended, and another one took it. Its result is still saved."""
    room = office.room
    _learn(room)

    def slow(_text: str) -> SendResult:
        office.answers.clear()
        _learn_texas(room)
        office.now = datetime.now(UTC) + SENDER_TURN + timedelta(minutes=1)
        with Session(room.engine) as session:
            assert store.take_turn(
                session,
                organization_id=room.organization_id,
                destination="email",
                now=office.now,
            )
            session.commit()
        return _OK

    office.answers["email"] = slow
    assert office.send()["email"] == 1
    [text] = office.messages["email"]
    assert "Tex." not in text, "the new notice is left to the other sender"
    assert room.sql(
        "SELECT count(*) FROM stylebook_place_name_notice_sender WHERE organization_id = :o"
    ) == [1], "the turn of the other sender stays"


def test_one_bad_notice_does_not_stop_the_others(office: _Office) -> None:
    _learn(office.room)
    _learn_texas(office.room)
    office.answers["slack"] = lambda text: (
        SendResult(False, "HTTP 400", refused=True) if "Tex." in text else _OK
    )

    assert office.send()["slack"] == 0
    assert office.send(RETRY_AFTER[0])["slack"] == 1

    assert ["Calif." in text for text in office.messages["slack"]] == [True]
    assert [state for _k, name, state in office.states() if name == "slack"] == ["sent", "waiting"]


def test_a_refused_notice_stays_alone_after_another_error(office: _Office) -> None:
    _learn(office.room)
    results = iter([SendResult(False, "HTTP 400", refused=True), _DOWN])
    office.answers["slack"] = lambda _text: next(results)
    office.send()
    office.send(RETRY_AFTER[0])
    _learn_texas(office.room)
    office.answers.clear()
    assert office.send(RETRY_AFTER[1])["slack"] == 2
    assert len(office.messages["slack"]) == 2, "not in one message"


def test_a_broken_service_does_not_stop_the_other_one(
    office: _Office, caplog: pytest.LogCaptureFixture
) -> None:
    _learn(office.room)

    def explode(_text: str) -> SendResult:
        raise RuntimeError("https://hooks.slack.com/services/T0/B0/not-a-secret")

    office.answers["email"] = explode
    assert office.send() == {"slack": 1}
    assert "not-a-secret" not in caplog.text


def test_only_the_notices_of_a_message_count_a_try(
    office: _Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The others were in no request, so they must not become failed ones."""
    _learn(office.room)
    _learn_texas(office.room)
    small = replace(sender.STYLES["slack"], limit=600)
    monkeypatch.setitem(sender.STYLES, "slack", small)
    calls: list[str] = []
    office.answers["slack"] = lambda text: calls.append(text) or _DOWN

    office.send()

    assert len(calls) == 1, "the service does not work, so there is no second message now"
    assert office.room.sql(
        "SELECT attempts FROM stylebook_place_name_notice_delivery d JOIN "
        "stylebook_place_name_notice n ON n.id = d.notice_id WHERE organization_id = :o "
        "AND destination = 'slack' ORDER BY n.id"
    ) == [1, 0]


def test_a_sender_that_slept_too_long_prepares_the_message_again(
    office: _Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another sender can have sent it meanwhile."""
    room = office.room
    _learn(room)
    prepare, prepared = sender._prepare, []
    monkeypatch.setattr(sender, "_prepare", lambda *args: prepared.append(1) or prepare(*args))
    office.now = datetime.now(UTC)

    def clock() -> datetime:
        if prepared == [1]:  # the first message is prepared and is not sent yet
            prepared.append(2)
            office.now += SENDER_TURN
            office.send()
        return office.now

    sender.send_due_notices(
        room.engine,
        conf.notice_settings(),
        senders={name: office._service(name) for name in office.messages},
        now=clock,
        sleep=lambda _seconds: None,
    )
    assert office.counts() == (1, 1)


# --- the button and the task ------------------------------------------------------------------


def test_only_an_editor_of_the_organization_can_send_again(
    office: _Office,
    desk: _Desk,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stylebook_api.deps import get_auth
    from stylebook_api.main import app

    _learn(office.room)
    [notice] = office.room.sql(
        "SELECT id FROM stylebook_place_name_notice WHERE organization_id = :o"
    )
    path = f"{desk.base}/notices/{notice}/send-again"
    assert desk.client.post(f"{desk.base}/notices/0/send-again").status_code == 404
    with Session(office.room.engine) as session:
        assert not store.send_again(
            session, organization_id=0, notice_id=notice, now=office.now
        ), "the notice of another organization"
    monkeypatch.setenv(conf.ORGANIZATION_ENV, "another-newsroom")
    assert desk.client.post(path).status_code == 409, "the sender leaves this organization out"
    app.dependency_overrides[get_auth] = lambda: {
        "type": "api_key",
        "organization_id": office.room.organization_id,
    }
    assert desk.client.post(path).status_code == 403


def test_the_task_starts_waiting_rebuilds_once_a_day(
    office: _Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    _learn(office.room)
    [article] = office.room.sql("SELECT id FROM substrate_article WHERE project_id = :p")
    with Session(office.room.engine) as session:
        session.add(
            SubstrateLocationSearchRebuild(project_id=office.room.project_id, article_id=article)
        )
        session.commit()
    jobs: list[Any] = []
    monkeypatch.setattr(
        notices_job.celery_app, "send_task", lambda _name, **k: jobs.append(k["args"])
    )
    settings = conf.notice_settings()
    daily = store.last_daily_time(office.now, settings.daily_at)
    for minutes in range(0, 24 * 60, 3):
        notices_job._start_waiting_rebuilds(
            office.room.engine, settings, daily + timedelta(minutes=minutes, seconds=20)
        )
    assert jobs == [[office.room.project_id, article, "location"]]


def test_the_task_sends_with_the_settings_of_the_worker(
    office: _Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    _learn(office.room)
    monkeypatch.setattr(notices_job, "get_engine", lambda: office.room.engine)
    services = {name: office._service(name) for name in office.messages}
    monkeypatch.setitem(sender.SENDERS, "email", services["email"])
    monkeypatch.setitem(sender.SENDERS, "slack", services["slack"])
    assert notices_job.send_place_name_notices() == {"email": 1, "slack": 1}
