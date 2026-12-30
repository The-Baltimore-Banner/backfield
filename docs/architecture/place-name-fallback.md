# Place names that the rules cannot read

The place extraction writes names such as "Los Angeles, CA". A parser with fixed rules splits each name into city, county, state, and country. It cannot know every spelling ("Los Angeles, Calif."), and some names do not say where the place is ("Columbia"). The fallback asks a model about such a name, and it saves the answer.

It is off by default. `BACKFIELD_PLACE_NAME_FALLBACK_ORGANIZATION` names the one organization that uses it (see [runtime configuration](../operations/runtime-configuration.md)). It is on only when [notices](#notices) about new answers can go by email and to Slack, because nobody may learn a spelling that no editor hears about.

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
| `stylebook_place_name_answer` | One row for each answer. A learned spelling has an empty story, text hash, and type. An answer never changes. It is `active` or `undone`, and `undo_id` names its undo. An answer for one story also has every name that the story was known by (`story_keys`). |
| `stylebook_place_name_undo` | One row for each undo: who, when, what it removed, and what it kept. |
| `stylebook_place_name_notice` | One row for each answer, and for each place that a story save sent to review. |
| `stylebook_place_name_notice_delivery` | The status of a notice at each destination: `waiting`, `sent`, or `failed`, with the tries, the next try, and a short error code. |
| `stylebook_place_name_notice_sender` | Who sends to a destination now. |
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

## The page and the undo

The Stylebook has a page with the learned spellings, the answers for one story, and the places that went to review. It shows all projects of the organization, also while the fallback is off. `?answer=<id>` and `?place=<use id>` show one entry, and these links stay valid, because neither row is ever deleted.

An editor of any Stylebook of the organization, or an administrator of the organization, can open it and undo an answer. The answers belong to the organization and not to one Stylebook. The server checks this in each route.

An undo is one transaction (`entities/location/place_name_undo.py`):

1. It takes the lock of the organization and sets the answer to `undone`. For an answer for one story, it also undoes the other answers for that name in the story, whatever text or type they are for. A learned spelling stays active. The story is the one that used the answer. When a run stopped before it saved a use, the names decide, and an id of the source counts more than a URL.
2. It removes the sources that name the answer. Each of them that belonged to a live mention becomes a place for review in its story, with the reason `answer_undone`.
3. It removes each mention that has no source left. A mention that a person edited or added stays.
4. It looks at each place row and catalog record that a use of the answer names, also an old use. It removes a row with the mark `added_by_place_answer` when nothing else needs it and no person changed it. A later undo looks at the rows that stay again.
5. It deletes the search entries of the changed rows, and lists the stories in `substrate_location_search_rebuild`.

| Row | It stays when |
|---|---|
| Place | A person changed it (`edited_by_person`, or a drawn shape), or a live mention uses it |
| Catalog record | A person or an agent changed it (`stylebook_activity`, metadata, or an alias that the machine did not write), a saved place is linked to it, or it has an open connection with evidence from a person or from another story |

The undo never changes an alias of a record that stays. An answered place can also have changed the extent of another mention, because it was inside that place. The undo decides these extents again.

A preview is the same undo, rolled back. So it holds the lock of the organization for a short time, and no story is saved then.

### An undo while other work runs

- A story save looks for undone answers again under the lock. When it waits for a model, it gives the lock up. After the wait it looks again, and it takes over the places for review that the undo added. When the undo removed a place that the rules read in this story, the save adds it again.
- An index job writes a vector only when the text of the entry is still the text that it sent to the provider. When the text changed, it starts again.
- An index job of a project also builds the entries of all stories in `substrate_location_search_rebuild` of that project. The undo starts one, and the page starts one when a request is older than five minutes. A request is deleted when its entries are ready.

## Notices

Backfield tells the editors about each new answer and about each place that needs a person, by email (an Amazon SNS topic) and in Slack (an incoming webhook). A notice is saved in the transaction of the answer or of the use record. Its words are written when it is sent, so they say what is true then: an answer that an editor undid in between is shown as undone.

| Notice | When it is saved | When it is due |
|---|---|---|
| A learned spelling | With the answer | At once. It waits up to ten minutes for the story to be saved, because the message has its title |
| An answer for one story | With the answer | At the next daily time |
| A place for review | With the use record of a story save | At the next daily time |

- The use of a saved answer makes no notice. Neither does the undo: the person who undid the answer asked for the review.
- A new run of a story with the same result makes no second notice, also when its text changed. The notice, its status, and its button then go with the place that the story has now. The link in a message that was sent still works.
- A story sentence that is too long is shortened. No notice and no link to the page is left out.

### The sender

The worker starts `worker.tasks.send_place_name_notices` on its own queue every three minutes (`worker/notices/schedule.py`). This is a step of the Celery consumer. It needs no other process, and it does not run when `BACKFIELD_NOTICE_ORGANIZATION` is empty. What is due comes from the database and the clock. So a worker that was down sends what waits when it starts again, and a day with nothing gives no message.

For each destination, the sender:

1. Takes the turn in `stylebook_place_name_notice_sender`, or stops when another sender has it. A sender that stopped loses its turn after five minutes.
2. Puts all notices that are due in one message. A Slack message has at most 3,900 characters, because Slack can split a longer one, and an email has at most 200,000 bytes. What does not fit goes in the next message.
3. Sends it. No database transaction is open then.
4. Saves the status, and goes on until nothing is due.

`sent` means that SNS or Slack accepted the message. When a sender stops between steps 3 and 4, the message can arrive twice. No message is lost.

When a destination does not accept a message, this counts as one try for the notices in it, and the sender stops for this destination. The next tries are after 5 minutes, 15 minutes, 1 hour, and 3 hours. Then the status is `failed`. The page shows it with a button to send it again, and the sender tries it once a day. The other destination is not affected. When a service refuses the content of a message, its notices are sent one by one, so that one of them cannot stop the others.

Once a day, the task also starts the index jobs for the stories that still wait in `substrate_location_search_rebuild`.

The webhook is a secret. It is in no log, no error, and no table. Text from a story is escaped for Slack, so it cannot call people or hide a link.
