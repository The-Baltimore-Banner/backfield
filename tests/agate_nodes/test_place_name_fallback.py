"""A model fills the part of a place name that the rules could not read.

The model has fixed answers here, and the saved answers are in SQLite. The tests of the lock and
of runs at the same time are in ``tests/worker/test_place_name_fallback_postgres.py``.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from agate_nodes.place_extract import answer_runner
from agate_nodes.place_extract.article_context import ArticleContext
from agate_nodes.place_extract.components_build import build_components
from agate_nodes.place_extract.llm_location_parse import place_from_llm_location_entry
from agate_nodes.place_extract.name_fallback import (
    ANSWERS_METADATA_KEY,
    fill_missing_parts,
    spelling_question,
    story_question,
)
from agate_nodes.place_extract.name_gaps import find_name_gap
from agate_runtime.context import AgateEnvContext
from agate_utils.text_chunking import TRANSIENT_CHUNK_ENVELOPE_KEY, split_document_text
from backfield_db import BackfieldOrganization, StylebookPlaceNameAnswer
from backfield_entities.entities.location import place_name_answers as store
from backfield_entities.entities.location.place_name_answers import (
    AnswerScope,
    ReviewReason,
    spelling_key,
)
from backfield_entities.geo.boundary_lookup import CountyUnit
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

_MARYLAND = (
    CountyUnit(code="24005", name="Baltimore County", boundary_id=5),
    CountyUnit(code="24510", name="Baltimore city", boundary_id=10),
    CountyUnit(code="24021", name="Frederick County", boundary_id=21),
)


class _Model:
    """Answers the first question by place name, and the second one by spelling."""

    def __init__(self, story: dict[str, Any], spellings: dict[str, Any] | None = None) -> None:
        self.story = story
        self.spellings = spellings or {}
        self.prompts: list[str] = []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def __call__(self, prompt: str, _system: str) -> str:
        self.prompts.append(prompt)
        if "Place name: " in prompt:
            answer = self.story[prompt.split("Place name: ")[1].split("\n")[0]]
        else:
            answer = self.spellings[prompt.split("Term as written: ")[1].split("\n")[0]]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, tuple):
            code, spelling = answer
            return json.dumps({"code": code, "spelling": spelling, "reason": "Because."})
        return json.dumps({"code": answer})


class _Answers(answer_runner.StoredPlaceNameAnswers):
    def __init__(self, engine: Any, *, story: str = "s1", text: str = "", on: bool = True) -> None:
        super().__init__(
            project_id=1,
            organization_id=1,
            may_ask=on,
            story_keys=(f"1|url|{story}",),
            text_hash=store.text_hash(text),
            model="test-model",
        )
        self.engine = engine

    def _session(self) -> Session:
        return Session(self.engine)

    def _read_counties(self, state_code: str) -> tuple[CountyUnit, ...]:
        return _MARYLAND if state_code == "US-MD" else ()


@pytest.fixture
def engine() -> Iterator[Any]:
    made = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(made)
    with Session(made) as session:
        session.add(BackfieldOrganization(id=1, name="O", slug="o"))
        session.commit()
    yield made
    made.dispose()


def _place(name: str, location_type: str, text: str = "") -> dict[str, Any]:
    return place_from_llm_location_entry(
        {
            "location": name,
            "type": location_type,
            "components": build_components(name, location_type, ArticleContext()),
            "original_text": text,
            "description": "",
            "mentions": [{"text": text}] if text else [],
        }
    ).model_dump()


def _run(
    engine: Any,
    model: Callable[[str, str], str],
    *names: tuple[str, str],
    story: str = "s1",
    text: str = "A story.",
    on: bool = True,
) -> list[dict[str, Any]]:
    places = [_place(name, kind, text) for name, kind in names]
    return asyncio.run(
        fill_missing_parts(
            places,
            text=text,
            answers=_Answers(engine, story=story, text=text, on=on),
            ask=model,
            deadline=time.monotonic() + 60,
        )
    )


def _rows(engine: Any) -> list[StylebookPlaceNameAnswer]:
    with Session(engine) as session:
        return list(session.exec(select(StylebookPlaceNameAnswer)).all())


def _state(place: dict[str, Any]) -> str:
    return (place["location"]["components"]["state"] or {}).get("abbr", "")


def _country(place: dict[str, Any]) -> str:
    return (place["location"]["components"]["country"] or {}).get("abbr", "")


def _reason(place: dict[str, Any]) -> str | None:
    return place["place_name_fallback"]["review_reason"]


def _undo(engine: Any, **values: Any) -> None:
    fields = {
        "organization_id": 1,
        "kind": "state_or_country",
        "name_text": values["name_key"],
        "code": "US-CA",
        "first_story_key": "x",
        "first_full_name": "x",
        "model": "m",
        "status": "undone",
        **values,
    }
    with Session(engine) as session:
        session.add(StylebookPlaceNameAnswer(**fields))
        session.commit()


@pytest.mark.parametrize(
    ("name", "location_type"),
    [
        ("Los Angeles, CA", "city"),
        ("Central Maryland", "region_state"),
        ("Fells Point", "region_city"),
        ("Chesapeake Bay", "natural"),
        ("Paris, France", "city"),
        ("Holland", "country"),
        ("Loudoun County, VA", "county"),
        ("Baltimore County, MD", "county"),
        ("Baltimore City, MD", "county"),
        ("Perth, W. Aust., Australia", "city"),
        ("Sydney, N.S.W.", "city"),
    ],
)
def test_a_name_that_the_rules_read_causes_no_call_and_no_change(
    engine: Any, name: str, location_type: str
) -> None:
    model = _Model({})
    before = _place(name, location_type, "A story.")

    assert _run(engine, model, (name, location_type)) == [before]
    assert model.calls == 0


def test_a_new_spelling_is_learned_with_two_calls_and_used_again_without_one(engine: Any) -> None:
    model = _Model({"Los Angeles, Calif.": ("US-CA", "Calif.")}, {"Calif.": "US-CA"})

    [first] = _run(engine, model, ("Los Angeles, Calif.", "city"))

    assert model.calls == 2
    assert first["location"]["full"] == "Los Angeles, CA"
    assert first["location"]["components"]["city"] == "Los Angeles"
    assert (_state(first), _country(first)) == ("CA", "US")
    [row] = _rows(engine)
    assert (row.name_key, row.name_text, row.code, row.story_key) == (
        "calif",
        "Calif.",
        "US-CA",
        "",
    )
    assert row.first_full_name == "Los Angeles, Calif."

    [second] = _run(engine, model, ("Fresno, CALIF", "city"), story="s2")

    assert model.calls == 2
    assert second["location"]["full"] == "Fresno, CA"
    assert second["place_name_fallback"]["answer_id"] == row.id


def test_two_names_with_one_new_spelling_in_one_story_ask_once(engine: Any) -> None:
    model = _Model({"Los Angeles, Calif.": ("US-CA", "Calif.")}, {"Calif.": "US-CA"})

    done = _run(engine, model, ("Los Angeles, Calif.", "city"), ("Fresno, Calif.", "city"))

    assert [place["location"]["full"] for place in done] == ["Los Angeles, CA", "Fresno, CA"]
    assert model.calls == 2


@pytest.mark.parametrize(
    ("name", "location_type", "code", "completed"),
    [
        ("Fells Point, Baltimore", "neighborhood", "US-MD", "Fells Point, Baltimore, MD"),
        ("Los Angeles, USA", "city", "US-CA", "Los Angeles, CA"),
        ("Columbia", "city", "US-MD", "Columbia, MD"),
    ],
)
def test_a_name_with_no_spelling_gets_an_answer_for_its_story_only(
    engine: Any, name: str, location_type: str, code: str, completed: str
) -> None:
    model = _Model({name: (code, "none")})

    [place] = _run(engine, model, (name, location_type))
    assert place["location"]["full"] == completed
    assert _state(place) == code.removeprefix("US-")
    assert model.calls == 1

    assert _run(engine, model, (name, location_type)) != []
    assert model.calls == 1, "the same story and text must not ask again"

    _run(engine, model, (name, location_type), text="Another text.")
    assert model.calls == 2, "a new text must ask again"

    _run(engine, model, (name, location_type), story="s2")
    assert model.calls == 3, "another story must ask for itself"


def test_a_spelling_that_the_name_cannot_have_is_ignored(engine: Any) -> None:
    model = _Model({"Los Angeles, USA": ("US-CA", "USA")})

    [place] = _run(engine, model, ("Los Angeles, USA", "city"))

    assert place["location"]["full"] == "Los Angeles, CA"
    assert [row.story_key for row in _rows(engine)] == ["1|url|s1"]


def test_a_neighborhood_keeps_its_city(engine: Any) -> None:
    model = _Model({"Fells Point, Baltimore": ("US-MD", "none")})

    [place] = _run(engine, model, ("Fells Point, Baltimore", "neighborhood"))

    components = place["location"]["components"]
    assert (components["neighborhood"], components["city"]) == ("Fells Point", "Baltimore")


def test_a_venue_gets_its_city_back_when_the_spelling_is_read(engine: Any) -> None:
    name = "Dodger Stadium, Los Angeles, Calif."
    model = _Model({name: ("US-CA", "Calif.")}, {"Calif.": "US-CA"})

    [place] = _run(engine, model, (name, "place"))

    components = place["location"]["components"]
    assert components["place"]["name"] == "Dodger Stadium"
    assert components["city"] == "Los Angeles"


@pytest.mark.parametrize(
    ("name", "location_type", "answer", "spelling", "full", "state", "country"),
    [
        ("Toronto, Ont.", "city", ("CA-ON", "Ont."), "CA-ON", "Toronto, ON", "ON", "CA"),
        ("Ont., Canada", "state", ("CA-ON", "Ont."), "CA-ON", "Ontario, Canada", "ON", "CA"),
        ("Munich, Germnay", "city", ("DE", "Germnay"), "DE", "Munich, Germany", "", "DE"),
        ("Untied States", "country", ("US", "Untied States"), "US", "United States", "", "US"),
        (
            "Loudoun County, Virg.",
            "county",
            ("US-VA", "Virg."),
            "US-VA",
            "Loudoun County, VA",
            "VA",
            "US",
        ),
        (
            "Los Angeles, Calif. 90001",
            "city",
            ("US-CA", "Calif."),
            "US-CA",
            "Los Angeles, CA 90001",
            "CA",
            "US",
        ),
    ],
)
def test_each_kind_of_name_is_completed(
    engine: Any,
    name: str,
    location_type: str,
    answer: tuple[str, str],
    spelling: str,
    full: str,
    state: str,
    country: str,
) -> None:
    [place] = _run(engine, _Model({name: answer}, {answer[1]: spelling}), (name, location_type))

    assert place["place_name_fallback"]["review_reason"] is None
    assert place["location"]["full"] == full
    assert (_state(place), _country(place)) == (state, country)


def test_a_country_and_a_city_use_one_learned_spelling(engine: Any) -> None:
    model = _Model({"Berlin, Deutschland": ("DE", "Deutschland")}, {"Deutschland": "DE"})

    _run(engine, model, ("Berlin, Deutschland", "city"))
    [country] = _run(engine, model, ("Deutschland", "country"), story="s2")

    assert (country["location"]["full"], _country(country)) == ("Germany", "DE")
    assert model.calls == 2
    assert len(_rows(engine)) == 1


def test_a_county_is_matched_with_the_list_of_its_state(engine: Any) -> None:
    model = _Model({"Balto. Co., MD": ("24005", "Balto. Co.")}, {"Balto. Co.": "24005"})

    [place] = _run(engine, model, ("Balto. Co., MD", "county"))

    assert place["location"]["full"] == "Baltimore County, MD"
    assert place["location"]["components"]["county"] == "Baltimore County"
    [row] = _rows(engine)
    assert (row.kind, row.county_state, row.name_key, row.code) == (
        "county",
        "US-MD",
        "balto co",
        "24005",
    )
    assert "24021: Frederick County" in model.prompts[1]
    assert "California" not in model.prompts[1]


@pytest.mark.parametrize(
    ("name", "answer", "spelling", "reason"),
    [
        (
            "Vancouver, Brit. Col., Canada",
            ("US-WA", "Brit. Col."),
            None,
            ReviewReason.bad_answer,
        ),
        ("Los Angeles, Calif.", ("not sure", "none"), None, "model_not_sure"),
        ("Los Angeles, Calif.", ("US-CA", "Los"), None, ReviewReason.bad_answer),
        ("Los Angeles, Calif.", TimeoutError(), None, "model_call_failed"),
        ("Los Angeles, Calif.", ("US-CA", "Calif."), "not sure", "spelling_not_confirmed"),
        ("Los Angeles, Calif.", ("US-CA", "Calif."), "US-CO", "spelling_not_confirmed"),
        ("Los Angeles, Calif.", ("US-CA", "Calif."), TimeoutError(), "spelling_check_failed"),
    ],
)
def test_without_two_good_answers_the_place_goes_to_review_and_nothing_is_saved(
    engine: Any, name: str, answer: Any, spelling: Any, reason: str
) -> None:
    spelled = answer[1] if isinstance(answer, tuple) else ""

    [place] = _run(engine, _Model({name: answer}, {spelled: spelling}), (name, "city"))

    assert _reason(place) == reason
    assert place["location"]["full"] == name
    assert place["location"]["components"]["state"] is None
    assert place["location"]["components"]["country"] is None
    assert _rows(engine) == []


def test_a_country_that_has_states_is_not_enough_for_a_city(engine: Any) -> None:
    name = "Springfield, Estados Unidos"
    model = _Model({name: ("US", "Estados Unidos")}, {"Estados Unidos": "US"})

    [place] = _run(engine, model, (name, "city"))

    assert _reason(place) == ReviewReason.still_missing
    assert [row.name_key for row in _rows(engine)] == ["estados unidos"]


def test_a_county_that_its_new_state_does_not_have_goes_to_review(engine: Any) -> None:
    name = "Loudoun County, Maryl."
    model = _Model({name: ("US-MD", "Maryl.")}, {"Maryl.": "US-MD"})

    [place] = _run(engine, model, (name, "county"))

    assert _reason(place) == ReviewReason.still_missing
    assert model.calls == 2, "one place gets no second fallback"


def test_a_learned_spelling_is_not_used_for_a_place_where_it_is_impossible(engine: Any) -> None:
    learn = _Model({"Seattle, Wash'n": ("US-WA", "Wash'n")}, {"Wash'n": "US-WA"})
    _run(engine, learn, ("Seattle, Wash'n", "city"))
    model = _Model({"Vancouver, Wash'n, Canada": ("CA-BC", "none")})

    [place] = _run(engine, model, ("Vancouver, Wash'n, Canada", "city"), story="s2")

    assert model.calls == 1
    assert _state(place) == "BC"


def test_an_earlier_meaning_of_a_spelling_wins_and_the_place_goes_to_review(engine: Any) -> None:
    """Another story saves the spelling between the look-up and the save of this one."""
    model = _Model({"Tbilisi, Geo.": ("GE", "Geo.")}, {"Geo.": "GE"})

    def ask(prompt: str, system: str) -> str:
        if "Term as written" in prompt:
            other = _Model({"Macon, Geo.": ("US-GA", "Geo.")}, {"Geo.": "US-GA"})
            _run(engine, other, ("Macon, Geo.", "city"), story="s2")
        return model(prompt, system)

    async def run() -> list[dict[str, Any]]:
        return await fill_missing_parts(
            [_place("Tbilisi, Geo.", "city")],
            text="A story.",
            answers=_Answers(engine, text="A story."),
            ask=lambda p, s: ask(p, s),
            deadline=time.monotonic() + 60,
        )

    # The nested run needs an event loop of its own; ``ask`` runs in a worker thread.
    [place] = asyncio.run(run())

    assert _reason(place) == ReviewReason.spelling_conflict
    detail = place["place_name_fallback"]["review_detail"]
    assert "US-GA" in detail and "GE" in detail
    assert [row.code for row in _rows(engine)] == ["US-GA"]


@pytest.mark.parametrize("on", [True, False])
def test_an_undone_spelling_goes_to_review_without_a_call(engine: Any, on: bool) -> None:
    _undo(engine, name_key="calif")
    model = _Model({})

    [place] = _run(engine, model, ("Los Angeles, Calif.", "city"), on=on)

    assert (_reason(place), model.calls) == (ReviewReason.undone, 0)


@pytest.mark.parametrize("on", [True, False])
def test_an_undone_answer_of_a_story_is_for_each_text_and_type(engine: Any, on: bool) -> None:
    """It also counts when another story learned the same term later."""
    _undo(
        engine,
        name_key="los angeles, calif",
        story_key="1|url|s1",
        text_hash="old",
        location_type="place",
    )
    learn = _Model({"Fresno, Calif.": ("US-CA", "Calif.")}, {"Calif.": "US-CA"})
    _run(engine, learn, ("Fresno, Calif.", "city"), story="s2")
    model = _Model({})

    [place] = _run(engine, model, ("Los Angeles, Calif.", "city"), on=on)

    assert (_reason(place), model.calls) == (ReviewReason.undone, 0)


def test_when_it_is_off_no_active_answer_is_used(engine: Any) -> None:
    learn = _Model({"Fresno, Calif.": ("US-CA", "Calif.")}, {"Calif.": "US-CA"})
    _run(engine, learn, ("Fresno, Calif.", "city"), story="s2")
    before = _place("Los Angeles, Calif.", "city", "A story.")

    assert _run(engine, _Model({}), ("Los Angeles, Calif.", "city"), on=False) == [before]


def test_a_sentence_that_is_not_in_the_story_is_left_empty(engine: Any) -> None:
    model = _Model({"Columbia": ("US-MD", "none")})
    place = _place("Columbia", "city", "Invented words.")

    [done] = asyncio.run(
        fill_missing_parts(
            [place],
            text="The real story.",
            answers=_Answers(engine, text="The real story."),
            ask=model,
            deadline=time.monotonic() + 60,
        )
    )

    assert done["place_name_fallback"]["sentence"] == ""
    assert _rows(engine)[0].first_sentence == ""


def _saving_first(engine: Any, model: _Model, save: Callable[[], None]) -> Callable[..., str]:
    """The model, but somebody else saves something while it answers its first question."""

    def ask(prompt: str, system: str) -> str:
        if "Place name: " in prompt:
            save()
        return model(prompt, system)

    return ask


def test_a_spelling_that_is_undone_during_the_question_stops_an_answer_for_the_story(
    engine: Any,
) -> None:
    model = _Model({"Los Angeles, Calif.": ("US-CA", "none")})
    ask = _saving_first(engine, model, lambda: _undo(engine, name_key="calif"))

    [place] = _run(engine, ask, ("Los Angeles, Calif.", "city"))

    assert _reason(place) == ReviewReason.undone
    assert len(_rows(engine)) == 1


def test_an_answer_that_another_run_of_the_story_saved_first_wins(engine: Any) -> None:
    name = ("Los Angeles, Calif.", "city")
    other = _Model({name[0]: ("US-CA", "none")})
    model = _Model({name[0]: ("US-CA", "Calif.")}, {"Calif.": "US-CA"})
    # The other run needs an event loop, so it is on a thread of its own: ``ask`` already is.
    ask = _saving_first(engine, model, lambda: _run(engine, other, name) and None)

    [place] = _run(engine, ask, name)

    [row] = _rows(engine)
    assert row.story_key != ""
    assert place["place_name_fallback"]["answer_id"] == row.id
    assert place["location"]["full"] == "Los Angeles, Calif., CA"


def test_the_first_answer_of_a_story_is_used_when_this_run_has_another_code(engine: Any) -> None:
    name = ("Portland, Oregn", "city")
    other = _Model({name[0]: ("US-ME", "none")})
    model = _Model({name[0]: ("US-OR", "Oregn")}, {"Oregn": "US-OR"})
    ask = _saving_first(engine, model, lambda: _run(engine, other, name) and None)

    [place] = _run(engine, ask, name)

    assert (_reason(place), _state(place)) == (None, "ME")
    assert len(_rows(engine)) == 1


def test_one_spelling_in_two_forms_of_a_name_asks_once(engine: Any) -> None:
    names = [("Los Angeles, Calif., USA", "city"), ("Los Angeles, Calif.", "city")]
    model = _Model({name: ("US-CA", "Calif.") for name, _ in names}, {"Calif.": "US-CA"})

    done = _run(engine, model, *names)

    assert [place["location"]["full"] for place in done] == ["Los Angeles, CA"] * 2
    assert model.calls == 2


def test_an_undo_during_the_check_names_both_codes(engine: Any) -> None:
    model = _Model({"Macon, Geo.": ("US-GA", "Geo.")}, {"Geo.": "US-GA"})
    ask = _saving_first(engine, model, lambda: _undo(engine, name_key="geo", code="GE"))

    [place] = _run(engine, ask, ("Macon, Geo.", "city"))

    detail = place["place_name_fallback"]["review_detail"]
    assert _reason(place) == ReviewReason.undone
    assert "GE" in detail and "US-GA" in detail


def test_five_digits_do_not_name_a_country(engine: Any) -> None:
    model = _Model({"Paris, 75001": ("FR", "none")})

    [place] = _run(engine, model, ("Paris, 75001", "city"))

    assert (_reason(place), _country(place)) == (None, "FR")


def test_an_answer_that_says_nothing_about_the_spelling_is_not_used(engine: Any) -> None:
    def ask(_prompt: str, _system: str) -> str:
        return json.dumps({"code": "US-CA", "reason": "r"})

    [place] = _run(engine, ask, ("Los Angeles, Calif.", "city"))

    assert _reason(place) == ReviewReason.bad_answer
    assert _rows(engine) == []


def test_an_undo_between_the_two_reads_causes_no_call(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    learn = _Model({"Fresno, Calif.": ("US-CA", "Calif.")}, {"Calif.": "US-CA"})
    _run(engine, learn, ("Fresno, Calif.", "city"), story="s2")
    reads: list[str] = []

    def undo_after_the_first(name: str) -> Callable[..., Any]:
        real = getattr(_Answers, name)

        def read(self: _Answers, *args: Any) -> Any:
            found = real(self, *args)
            if not reads:
                with Session(engine) as session:
                    row = session.exec(select(StylebookPlaceNameAnswer)).one()
                    row.status = "undone"
                    session.add(row)
                    session.commit()
            reads.append(name)
            return found

        return read

    for name in ("active", "is_undone"):
        monkeypatch.setattr(_Answers, name, undo_after_the_first(name), raising=False)
    model = _Model({})

    [place] = _run(engine, model, ("Los Angeles, Calif.", "city"))

    assert (_reason(place), model.calls) == (ReviewReason.undone, 0)


def test_the_first_question_has_the_whole_story() -> None:
    gap = find_name_gap("Columbia", "city", {}, ArticleContext())
    assert gap is not None
    story = "x" * 200_000 + " the other Columbia, in South Carolina"

    assert story in story_question(gap, sentence="", story=story)


def test_a_city_with_the_name_of_a_country_stays_a_city(engine: Any) -> None:
    name = "Downtown, Mexico, USA"
    model = _Model({name: ("US-MO", "none")})

    [place] = _run(engine, model, (name, "neighborhood"))

    components = place["location"]["components"]
    assert (components["neighborhood"], components["city"]) == ("Downtown", "Mexico")
    assert place["location"]["full"] == "Downtown, Mexico, MO"


def test_the_second_question_has_nothing_from_the_story() -> None:
    gap = find_name_gap("Los Angeles, Calif.", "city", {}, ArticleContext())
    assert gap is not None
    first = story_question(gap, sentence="A fire in Los Angeles.", story="The whole story.")
    second = spelling_question("Calif.", gap.units, county_state="")

    assert "A fire in Los Angeles." in first and "The whole story." in first
    assert "Los Angeles" not in second and "story" not in second.casefold()
    assert "Calif.\n" in second and "calif\n" in second


@pytest.mark.parametrize(
    ("written", "saved"),
    [
        ("Calif.", "calif"),
        ("CALIF", "calif"),
        ("N. M.", "nm"),
        ("N.M.", "nm"),
        ("  W.  Va. ", "w va"),
        ("Fells Point ,Baltimore", "fells point, baltimore"),
    ],
)
def test_spellings_are_compared_without_periods_spaces_and_case(written: str, saved: str) -> None:
    assert spelling_key(written) == saved


def test_no_scope_finds_the_answers_of_another_organization(engine: Any) -> None:
    learn = _Model({"Fresno, Calif.": ("US-CA", "Calif.")}, {"Calif.": "US-CA"})
    _run(engine, learn, ("Fresno, Calif.", "city"))
    scope = AnswerScope(2, ("1|url|s1",), "h", "city", "Fresno, Calif.", "state_or_country")

    with Session(engine) as session:
        assert store.find_active_answers(session, scope, term="Calif.") == []


@pytest.mark.parametrize("in_parts", [False, True])
def test_the_node_completes_a_whole_document_and_a_document_in_parts(
    engine: Any, monkeypatch: pytest.MonkeyPatch, in_parts: bool
) -> None:
    # Imported here, because agate_runtime must be loaded before the node module.
    from agate_nodes.place_extract.node_port import (
        PlaceExtractInput,
        PlaceExtractNode,
        PlaceExtractParams,
    )

    text = "A fire burned in Los Angeles, Calif. on Monday."
    model = _Model({"Los Angeles, Calif.": ("US-CA", "Calif.")}, {"Calif.": "US-CA"})
    extraction = {
        "locations": [
            {
                "location": "Los Angeles, Calif.",
                "type": "city",
                "original_text": text,
                "description": "",
                "evidence_anchor": "Los Angeles, Calif.",
            }
        ]
    }

    def call_llm(prompt: str, system_message: str, **kwargs: Any) -> str:
        if "fixed list of codes" in system_message:
            assert kwargs["project_system_prompt"] == ""
            return model(prompt, system_message)
        return json.dumps(extraction)

    monkeypatch.setattr("agate_nodes.place_extract.node_port.call_llm", call_llm)
    monkeypatch.setattr(
        "agate_nodes.extraction.chunked_entity_extract.call_llm", call_llm, raising=False
    )
    payload: dict[str, Any] = {"text": text}
    if in_parts:
        payload = _payload_in_parts(text)
    ctx = AgateEnvContext(project_system_prompt="Write like a pirate.")
    ctx.metadata[ANSWERS_METADATA_KEY] = _Answers(engine, text=text)

    out = asyncio.run(
        PlaceExtractNode().run(PlaceExtractInput(**payload), PlaceExtractParams(), ctx)
    )

    [place] = out.model_dump()["locations"]
    assert place["location"]["full"] == "Los Angeles, CA"
    assert place["place_name_fallback"]["sentence"] == text
    assert model.calls == 2


def _payload_in_parts(text: str) -> dict[str, Any]:
    envelope = split_document_text(text)
    return {"text": text, TRANSIENT_CHUNK_ENVELOPE_KEY: envelope.model_dump()}
