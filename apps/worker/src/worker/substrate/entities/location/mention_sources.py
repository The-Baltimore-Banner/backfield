"""Why a story has a mention: the rules read a name, or an answer completed one."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

from backfield_db import SubstrateLocationMention, SubstrateLocationMentionSource
from backfield_db.text_sanitize import strip_nul_bytes
from backfield_entities.entities.location.mention_rows import clear_mention_sources
from sqlmodel import Session, col, delete, select


@dataclass(frozen=True)
class MentionSource:
    original_name: str
    location_type: str
    #: The use record of an answered name. None when the rules read the name.
    use_id: int | None = None


@dataclass
class SourcesOfRun:
    """The sources that one run found for each place.

    All of them are known before the first mention is saved for good. So each mention gets its
    complete list in the transaction that saves it, and a run that stops later leaves no part.
    """

    _by_location: dict[int, dict[MentionSource, None]] = field(default_factory=dict)

    def add(self, location_id: int, source: MentionSource) -> None:
        self._by_location.setdefault(location_id, {})[source] = None

    def move(self, old_location_id: int, new_location_id: int) -> None:
        """The place was saved again as another row."""
        for source in self._by_location.pop(old_location_id, {}):
            self.add(new_location_id, source)

    def save(
        self,
        session: Session,
        *,
        article_id: int,
        location_ids: Collection[int],
    ) -> None:
        """Replace the sources of the live mentions of these places."""
        wanted = set(location_ids)
        if not wanted:
            return
        mentions = session.exec(
            select(SubstrateLocationMention)
            .where(
                col(SubstrateLocationMention.article_id) == article_id,
                col(SubstrateLocationMention.location_id).in_(wanted),
                col(SubstrateLocationMention.deleted).is_(False),
            )
            .order_by(col(SubstrateLocationMention.id))
        ).all()
        row = SubstrateLocationMentionSource
        for mention in mentions:
            mention_id = int(mention.id or 0)
            clear_mention_sources(session, mention_id)
            for source in self._by_location.get(int(mention.location_id), {}):
                session.add(
                    row(
                        mention_id=mention_id,
                        use_id=source.use_id,
                        original_name=strip_nul_bytes(source.original_name),
                        location_type=source.location_type,
                    )
                )
        session.flush()


def clear_sources_of_unnamed_places(
    session: Session, *, article_id: int, named_location_ids: Collection[int]
) -> None:
    """Drop the machine's reasons for each place of the article that the new run does not name.

    Such a mention stays only because of an editor.
    """
    mention = SubstrateLocationMention
    unnamed = select(mention.id).where(
        col(mention.article_id) == article_id,
        col(mention.location_id).not_in(set(named_location_ids)),
    )
    session.exec(
        delete(SubstrateLocationMentionSource).where(
            col(SubstrateLocationMentionSource.mention_id).in_(unnamed)
        )
    )
