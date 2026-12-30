import { stylebookJsonFetch } from "@/lib/stylebook-api/client"

export interface PlaceNameStory {
  title: string | null
  url: string | null
}

export type NoticeStatus = "waiting" | "sent" | "failed"

/** What happened to the messages about an entry. Entries from before the messages have none. */
export interface PlaceNameNotice {
  id: number
  email: NoticeStatus
  slack: NoticeStatus
}

export interface PlaceNameAnswer {
  id: number
  kind: "spelling" | "story"
  name: string
  full_name: string
  part: "state" | "province" | "country" | "county"
  meaning: string
  /** How the AI read the whole name, such as "Columbia, Maryland". */
  read_as: string
  known_spellings: string[]
  within: string | null
  story: PlaceNameStory
  sentence: string
  story_count: number
  created_at: string
  undone: boolean
  undone_at: string | null
  undone_by: string | null
  notice: PlaceNameNotice | null
}

export interface PlaceNameUse {
  id: number
  name: string
  story: PlaceNameStory
  sentence: string
  created_at: string
  reason: string | null
  state: "waiting" | "solved" | "gone" | null
  answer_id: number | null
  answer_meaning: string | null
  answer_undone: boolean
  story_meaning: string | null
  spelling_meaning: string | null
  project_name: string
  project_slug: string
  stylebook_slug: string | null
  notice: PlaceNameNotice | null
}

export interface UndoItem {
  kind: "mention" | "place" | "record"
  id: string
  name: string
  article_id: number | null
  story: string | null
  story_url: string | null
  why: string | null
}

export interface UndoResult {
  answer_ids: number[]
  stories: number
  removed: UndoItem[]
  for_review: UndoItem[]
  kept: UndoItem[]
}

export interface Paged<T> {
  items: T[]
  total: number
}

/** `off_reason` says why no story asks the AI. */
interface Learning {
  learning: boolean
  off_reason: string | null
}

const base = (stylebookSlug: string) =>
  `/v1/stylebooks/${encodeURIComponent(stylebookSlug)}/place-names`

export function listPlaceNameAnswers(
  stylebookSlug: string,
  kind: PlaceNameAnswer["kind"],
  limit: number,
  offset: number,
): Promise<Paged<PlaceNameAnswer> & Learning> {
  return stylebookJsonFetch(
    `${base(stylebookSlug)}/answers?kind=${kind}&limit=${limit}&offset=${offset}`,
  )
}

export function listUnresolvedPlaceNames(
  stylebookSlug: string,
  limit: number,
  offset: number,
): Promise<Paged<PlaceNameUse> & Learning> {
  return stylebookJsonFetch(`${base(stylebookSlug)}/unresolved?limit=${limit}&offset=${offset}`)
}

export function getPlaceNameAnswer(
  stylebookSlug: string,
  id: number,
): Promise<{ item: PlaceNameAnswer } & Learning> {
  return stylebookJsonFetch(`${base(stylebookSlug)}/answers/${id}`)
}

export function getPlaceNameUse(
  stylebookSlug: string,
  id: number,
): Promise<{ item: PlaceNameUse } & Learning> {
  return stylebookJsonFetch(`${base(stylebookSlug)}/uses/${id}`)
}

export function previewPlaceNameUndo(stylebookSlug: string, id: number): Promise<UndoResult> {
  return stylebookJsonFetch(`${base(stylebookSlug)}/answers/${id}/undo-preview`, {
    method: "POST",
  })
}

export function undoPlaceName(stylebookSlug: string, id: number): Promise<UndoResult> {
  return stylebookJsonFetch(`${base(stylebookSlug)}/answers/${id}/undo`, { method: "POST" })
}

export function sendPlaceNameNoticeAgain(stylebookSlug: string, noticeId: number): Promise<unknown> {
  return stylebookJsonFetch(`${base(stylebookSlug)}/notices/${noticeId}/send-again`, {
    method: "POST",
  })
}
