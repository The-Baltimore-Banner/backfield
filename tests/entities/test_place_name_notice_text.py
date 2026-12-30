"""The words and the limits of the messages about place names. No database is needed."""

from __future__ import annotations

from backfield_entities.entities.location.place_name_list import StoryInfo
from backfield_entities.entities.location.place_name_notice_text import (
    EMAIL_STYLE,
    SLACK_STYLE,
    Entry,
    _entry,
    compose,
)

_LINK = "http://localhost:5175/stylebook/main/place-names?answer={}"


def _make(
    number: int = 1,
    *,
    text: str = "“X.” was read.",
    title: str = "A trip",
    url: str | None = "https://x.test/1",
    sentence: str = "We went.",
) -> Entry:
    link = _LINK.format(number)
    return _entry(number, text, StoryInfo(title, url), sentence, "Y, X.", "Undo it here:", link)


def _one(entry: Entry, style=SLACK_STYLE) -> str:
    [message] = compose([entry], style=style, link_help="Open the tunnel first.")
    return message.text


def test_a_story_cannot_call_people_or_hide_a_link_in_slack() -> None:
    text = _one(
        _make(
            text="“<!channel>” & “@here”",
            title="<https://evil.test|Undo it here>",
            sentence="Call <@U123> and @channel & @everyone <now>",
        )
    )
    assert text.count("<") == 2, "only the link to the story and the link to the page"
    assert "<https://x.test/1>" in text and f"<{_LINK.format(1)}>" in text
    assert "&lt;!channel&gt;" in text and "&amp;" in text
    for word in ("@here", "@channel", "@everyone"):
        assert word not in text


def test_a_story_cannot_start_a_block_of_code() -> None:
    assert "`" not in _one(_make(text="“```”", title="`", sentence="``` a"))


def test_a_missing_sentence_shows_the_whole_name() -> None:
    link = _LINK.format(1)
    name = "Somewhere " * 60 + "End"
    entry = _entry(1, "x", StoryInfo("A trip", None), " ", name, "Undo it here:", link)
    assert f"The sentence is not available. The full name is “{name}”." in _one(entry)


def test_an_email_is_plain_text() -> None:
    text = _one(_make(sentence="A & B <now>"), EMAIL_STYLE)
    assert "A & B <now>" in text and f"Undo it here: {_LINK.format(1)}\n" in text


def test_lines_and_control_characters_of_a_story_do_not_get_through() -> None:
    text = _one(_make(title="One\nTwo\x00\u202e", sentence="a\r\n\r\nUndo it here: b"), EMAIL_STYLE)
    assert "Story: One Two – https://x.test/1" in text
    assert "Sentence: “a Undo it here: b”" in text


def test_a_long_sentence_is_shortened_and_the_link_stays() -> None:
    text = _one(_make(sentence="word " * 5000))
    assert "word…”" in text and len(text) < 1000
    assert _LINK.format(1) in text


def test_the_worst_story_still_fits() -> None:
    bad = "<&>" * 3000
    text = _one(_make(text=bad, title=bad, url="https://x.test/" + "&" * 580, sentence=bad))
    assert len(text) <= 3900
    assert f"<{_LINK.format(1)}>" in text and "Open the tunnel first." in text


def test_the_story_stays_known_when_an_entry_is_shortened() -> None:
    url = "https://x.test/?" + "&" * 560
    text = _one(_make(title="", url=url, sentence="&" * 390))
    assert len(text) <= 3900
    assert "Story: <https://x.test/?&amp;" in text


def test_only_a_web_address_becomes_a_link() -> None:
    for url in ("javascript:alert(1)", "https://x.test/" + "a" * 700, "https://[", None):
        text = _one(_make(url=url))
        assert text.count("<") == 1, url
    assert "<https://x.test/a%7Cb%3E%20c>" in _one(_make(url="https://x.test/a|b> c"))
    assert "Story: The title is not available." in _one(_make(title="", url=None))


def test_each_entry_is_in_one_message_and_each_message_has_the_help() -> None:
    entries = [_make(number, sentence="long " * 60) for number in range(1, 201)]
    messages = compose(entries, style=SLACK_STYLE, link_help="Open the tunnel first.")
    assert [i for message in messages for i in message.notice_ids] == list(range(1, 201))
    assert all(len(message.text) <= 3900 for message in messages)
    assert all(message.text.endswith("Open the tunnel first.") for message in messages)
    assert len(compose(entries, style=EMAIL_STYLE, link_help="")) == 1


def test_the_email_limit_counts_bytes() -> None:
    entries = [_make(number, sentence="–" * 400) for number in range(1, 301)]
    messages = compose(entries, style=EMAIL_STYLE, link_help="")
    assert len(messages) > 1
    assert all(len(message.text.encode()) <= 200_000 for message in messages)
