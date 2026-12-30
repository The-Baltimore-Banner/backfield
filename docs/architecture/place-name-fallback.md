# Place names that the rules cannot read

The place extraction writes names such as "Los Angeles, CA". A parser with fixed rules splits each name into city, county, state, and country. It cannot know every spelling ("Los Angeles, Calif."), and some names do not say where the place is ("Columbia"). The fallback asks a model about such a name, and it saves the answer.

It is off by default. `BACKFIELD_PLACE_NAME_FALLBACK_ORGANIZATION` names the one organization that uses it (see [runtime configuration](../operations/runtime-configuration.md)).

## When a part is missing

The fallback uses what the rules matched, and not the final country, because the parser fills in the United States when it finds no country.

| Missing part | When | Possible answers |
|---|---|---|
| Country | The type is `country`, and the rules matched none ("Untied States") | All ISO countries |
| State | The type is not `country`. The rules matched no state, and no country other than the United States or Canada | The states, provinces, and territories of the matched country. With no country: those of both countries, and all ISO countries |
| County | The type is `county`, the state has counties in the boundary store, and the name is not one of them ("Balto. Co., MD") | The counties of that state |

Regions and natural places never have a missing part. A match of another country is complete ("Paris, France"). A state that the parser takes from the text of the story counts as a match.

## The order

1. An answer for this story, name, type, and text.
2. A learned spelling: an answer for all stories of the organization. It belongs to the last part of the name that the rules did not match ("Calif."). For a country or a state, that is the whole name without its country.
3. The model.

An answer is used only when it is possible for the place. An undone answer at step 1 or 2 sends the place to review, and nothing more is asked. This is also true while the fallback is off.

## The two questions

The first question has the name, its type, the sentence, and the story. The model chooses a code from the list, or says "not sure". It also says if the unread part is a spelling of the state, country, or county.

- If it is not ("Fells Point, Baltimore"), the answer is saved for this story only.
- If it is, the second question has only that part, as written and as saved. It has nothing from the story. The model says which state, country, or county the part always means. Only when both answers agree is the spelling saved for all stories.

In each other case the place goes to review: the model is not sure, its answer is not in the list, a call fails, the answers differ, or the spelling already has another meaning. Nothing guesses.

After an answer, the name is checked again. A city in the United States or Canada still needs its state, and a county must be in the list of its state. There is no second fallback for one place.

## What is saved

| Table | Holds |
|---|---|
| `stylebook_place_name_answer` | One row for each answer. A learned spelling has an empty story, text hash, and type. An answer never changes. It is `active` or `undone`. |
| `substrate_place_name_answer_use` | One row for each place of a story that needed the fallback: the answer, the reason for review, the codes, and the ids of the rows that it uses, with a flag for each row that it added. It is history, so the ids are not foreign keys. |
| `substrate_location_mention_source` | Why a story has a mention now: the rules read a name (`use_id` is empty), or a use record. A new run replaces the sources of the old one. Mentions from before this table have none. |

Spellings are compared without periods, extra spaces, and upper case. An answer is saved in its own transaction as soon as it is found. The first answer stays when two stories find one at the same time.

A story can get an answer before it has an article row, so an answer is saved under a name of the story: its URL, or else its source and id. A story with neither is known by its text.

`added_by_place_answer` on a place, a mention, or a catalog record says that an answer added the row. Nothing clears it.

To list every row that one answer added:

```sql
SELECT location_id, mention_id, canonical_id, added_location, added_mention, added_canonical
FROM substrate_place_name_answer_use
WHERE answer_id = :answer AND (added_location OR added_mention OR added_canonical);
```

## A place with an answer only adds rows

Many stories share the rows for places. So a place with an answer adds a mention, a place row, and a catalog record, and it changes no row that exists. An undo then has no earlier values to put back.

- It uses an existing place row or catalog record with the same name and type only when the city, county, state, and country are the same too. A county with an outline also needs the same outline. If the outline is another one, the place goes to review.
- It writes no alias on an existing record. It does not read or write the location cache.
- A place with a point goes to review when the geocoder said that the point is in another state or country, or did not say. This includes the point of an existing row. The state and country of the geocoder are saved with the point (`geocoder_admin`) while the fallback is on, so an older row has none.

## Places that wait for a person

An unresolved place has an identity of its own: the story, the name, and the type. It has no state, shape, or catalog link. No other story finds it, and the review run of the Stylebook does not match it.

When a person edits, links, or draws it, the mention stays with the story in later runs, and the use record names it. A later review of the same name makes a new place.

## The lock

Each transaction that writes a saved answer, a place row, a mention, a catalog record of a place, or a search entry of a place takes the lock of the organization first (`geo/place_write_lock.py`). A story save looks for an undone answer again under that lock. No model, geocoder, or other service is called while it is held.
