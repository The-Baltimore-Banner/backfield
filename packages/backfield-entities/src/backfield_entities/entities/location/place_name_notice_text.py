"""The words of the messages about new place name answers.

The reader is an editor who does not know the program. So there are no codes and no terms of it.
Names, titles, and sentences come from stories: they are shortened, and for Slack its control
characters are escaped, so that a story cannot call people or hide a link.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from urllib.parse import quote, urlsplit

from backfield_db import (
    BackfieldProject,
    Stylebook,
    StylebookPlaceNameAnswer,
    StylebookPlaceNameNotice,
)
from sqlmodel import Session, col, select

from backfield_entities.entities.location.notice_settings import NoticeSettings
from backfield_entities.entities.location.place_name_list import (
    AnswerInfo,
    StoryInfo,
    UseInfo,
    get_answers,
    get_uses,
)

#: Slack recommends 4,000 characters and can split a longer text, also inside a link.
SLACK_CHARACTERS = 3900
#: SNS takes 256 KB with everything around the text.
EMAIL_BYTES = 200_000

_NAME, _FULL_NAME, _TITLE, _SENTENCE, _URL = 150, 1000, 200, 400, 600


@dataclass(frozen=True)
class Style:
    """How a destination writes a text and a link, and how much fits in one message."""

    text: Callable[[str], str]
    link: Callable[[str], str]
    size: Callable[[str], int]
    limit: int


def _slack_text(value: str) -> str:
    # Three backticks would start a block in which the links of the message do not work.
    value = value.replace("`", "'")
    escaped = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Slack calls people for "<!channel>", which cannot occur now. This stops the bare word too.
    return re.sub(r"@(?=channel|here|everyone)", "@\u200b", escaped, flags=re.IGNORECASE)


EMAIL_STYLE = Style(str, str, lambda text: len(text.encode()), EMAIL_BYTES)
SLACK_STYLE = Style(
    _slack_text, lambda url: f"<{url.replace('&', '&amp;')}>", len, SLACK_CHARACTERS
)


@dataclass(frozen=True)
class Entry:
    """One notice. ``story_url`` and ``link`` are links, and the rest is text."""

    notice_id: int
    text: str
    story: str
    story_url: str | None
    sentence: str
    action: str
    link: str


@dataclass(frozen=True)
class Message:
    notice_ids: tuple[int, ...]
    text: str


def _short(value: str, limit: int) -> str:
    """One line without control characters, cut at the limit."""
    line = " ".join("".join(c if c.isprintable() else " " for c in value).split())
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"


def _name(value: str) -> str:
    return f"“{_short(value, _NAME)}”"


def _story_url(value: str | None) -> str | None:
    """A link to the story, or None when it is no web address or too long to show."""
    try:
        parts = urlsplit((value or "").strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    safe = quote(parts.geturl(), safe="/:?#[]@!$&'()*+,;=%~-._")
    return safe if len(safe) <= _URL else None


def _entry(
    notice_id: int,
    text: str,
    story: StoryInfo,
    sentence: str,
    full_name: str,
    action: str,
    link: str,
) -> Entry:
    title, url = _short(story.title or "", _TITLE), _story_url(story.url)
    words = _short(sentence, _SENTENCE)
    return Entry(
        notice_id=notice_id,
        text=text,
        story=title or ("" if url else "The title is not available."),
        story_url=url,
        sentence=f"Sentence: “{words}”"
        if words
        else f"The sentence is not available. The full name is “{_short(full_name, _FULL_NAME)}”.",
        action=action,
        link=link,
    )


def _spelling_text(answer: AnswerInfo) -> str:
    if answer.known_spellings:
        known = " and ".join(f"“{name}”" for name in answer.known_spellings)
        listed = f"but our list only has {known}."
    else:
        within = f" in {answer.within}" if answer.within else ""
        listed = f"but our list of counties{within} does not have it."
    where = f", for places in {answer.within}" if answer.within else ""
    now = (
        "An editor undid this answer, and we do not use it any more."
        if answer.undone
        else f"We now read {_name(answer.name)} this way in every story{where}."
    )
    return (
        f"{_name(answer.name)} was not recognized as a {answer.part}. "
        f"A story said {_name(answer.full_name)}, {listed} "
        f"The AI read it as {answer.meaning}. {now}"
    )


def _story_answer_text(answer: AnswerInfo) -> str:
    text = (
        f"{_name(answer.name)} does not say clearly which {answer.part} it means. "
        f"The AI read it as {_short(answer.read_as, _NAME * 2)}, for this story only."
    )
    if answer.undone:
        text += " An editor undid this answer, and we do not use it any more."
    return text


def _review_text(use: UseInfo) -> str:
    text = f"{_name(use.name)} needs a person. {use.reason or ''}".strip()
    if use.story_meaning:
        alone = f"read {use.spelling_meaning}" if use.spelling_meaning else "was not sure"
        text += (
            f" In the story it read {use.story_meaning}. For the spelling alone it {alone}. "
            "We used neither."
        )
    elif use.answer_meaning:
        text += f" The AI had read it as {use.answer_meaning}."
        if use.answer_undone:
            text += " This answer was undone, and we do not use it any more."
    if use.state == "solved":
        text += " Somebody solved this already."
    elif use.state == "gone":
        text += " The place is not in the story any more."
    return text


def entries_of(
    session: Session,
    notices: Sequence[StylebookPlaceNameNotice],
    *,
    organization_id: int,
    settings: NoticeSettings,
) -> list[Entry]:
    """What the notices say now. All of them belong to the organization."""
    answers = get_answers(
        session,
        organization_id=organization_id,
        answer_ids=[n.answer_id for n in notices if n.answer_id is not None],
    )
    uses = get_uses(
        session,
        organization_id=organization_id,
        use_ids=[n.use_id for n in notices if n.use_id is not None],
    )
    books = _books_of_answers(session, answers)
    any_book = session.exec(
        select(Stylebook.slug)
        .where(col(Stylebook.organization_id) == organization_id)
        .order_by(col(Stylebook.id))
    ).first()

    def link(slug: str | None, query: str) -> str:
        book = quote(slug or any_book or "default", safe="")
        return f"{settings.link_base}/stylebook/{book}/place-names?{query}"

    entries = []
    for notice in notices:
        notice_id = int(notice.id or 0)
        if notice.answer_id is not None:
            answer = answers[notice.answer_id]
            is_spelling = answer.kind == "spelling"
            entries.append(
                _entry(
                    notice_id,
                    _spelling_text(answer) if is_spelling else _story_answer_text(answer),
                    answer.story,
                    answer.sentence,
                    answer.full_name,
                    "See it here:" if answer.undone else "Is this wrong? Undo it here:",
                    link(books.get(answer.id), f"answer={answer.id}"),
                )
            )
        elif notice.use_id is not None:
            use = uses[notice.use_id]
            entries.append(
                _entry(
                    notice_id,
                    _review_text(use),
                    use.story,
                    use.sentence,
                    use.name,
                    "Decide here:" if use.state == "waiting" else "See it here:",
                    link(use.stylebook_slug, f"place={use.id}"),
                )
            )
    return entries


def _books_of_answers(session: Session, answers: dict[int, AnswerInfo]) -> dict[int, str]:
    row = StylebookPlaceNameAnswer
    return {
        int(answer_id or 0): slug
        for answer_id, slug in session.exec(
            select(row.id, Stylebook.slug)
            .join(BackfieldProject, col(BackfieldProject.id) == col(row.first_project_id))
            .join(Stylebook, col(Stylebook.id) == col(BackfieldProject.stylebook_id))
            .where(col(row.id).in_(answers))
        ).all()
    }


def _written(entry: Entry, style: Style) -> str:
    story = " – ".join(
        part
        for part in (
            style.text(entry.story) if entry.story else "",
            style.link(entry.story_url) if entry.story_url else "",
        )
        if part
    )
    return "\n".join(
        (
            style.text(entry.text),
            f"Story: {story}",
            style.text(entry.sentence),
            f"{entry.action} {style.link(entry.link)}",
        )
    )


def _shorter(entry: Entry) -> Iterator[Entry]:
    """For an entry that fills a message alone, because its characters are escaped.

    The link to the page always stays, and the story stays known as long as it can.
    """
    entry = replace(entry, sentence=_short(entry.sentence, 60))
    yield entry
    entry = replace(entry, text=_short(entry.text, 500), story=_short(entry.story, 60))
    yield entry
    story = entry.story or "The address of the story is too long to show."
    yield replace(entry, story=story, story_url=None)


def compose(entries: Sequence[Entry], *, style: Style, link_help: str) -> list[Message]:
    """All entries, in as few messages as the limit allows. Every entry is in one message."""
    first = "Backfield has news about how it reads place names in stories."
    last = style.text(_short(link_help, _TITLE)) if link_help else ""

    def text_of(parts: Sequence[str]) -> str:
        return "\n\n".join(part for part in (first, *parts, last) if part)

    messages: list[Message] = []
    ids: list[int] = []
    parts: list[str] = []
    for entry in entries:
        part = _written(entry, style)
        for shorter in _shorter(entry):
            if style.size(text_of([part])) <= style.limit:
                break
            part = _written(shorter, style)
        if parts and style.size(text_of([*parts, part])) > style.limit:
            messages.append(Message(tuple(ids), text_of(parts)))
            ids, parts = [], []
        ids.append(entry.notice_id)
        parts.append(part)
    if parts:
        messages.append(Message(tuple(ids), text_of(parts)))
    return messages


__all__ = [
    "EMAIL_STYLE",
    "SLACK_STYLE",
    "Entry",
    "Message",
    "Style",
    "compose",
    "entries_of",
]
