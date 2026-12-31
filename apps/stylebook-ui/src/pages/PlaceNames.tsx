import { useCallback, useEffect, useState, type ReactNode } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { Breadcrumbs } from "@/components/Breadcrumbs"
import { PlaceNameUndoDialog } from "@/components/PlaceNameUndoDialog"
import { StylebookHomeTabs } from "@/components/StylebookHomeTabs"
import { Button } from "@/components/ui/button"
import { useScopeBreadcrumbRoot } from "@/lib/breadcrumbs"
import { useProjectCatalogScope } from "@/lib/catalogNavigation"
import {
  getPlaceNameAnswer,
  getPlaceNameUse,
  listPlaceNameAnswers,
  listUnresolvedPlaceNames,
  sendPlaceNameNoticeAgain,
  type NoticeStatus,
  type PlaceNameAnswer,
  type PlaceNameNotice,
  type PlaceNameStory,
  type PlaceNameUse,
} from "@/lib/stylebook-api/placeNames"
import { StylebookApiError } from "@/lib/stylebook-api/client"
import { stylebookCatalogBasePath } from "@/lib/stylebookPaths"

const PER_PAGE = 25

const VIEWS = [
  { id: "spellings", label: "Spellings" },
  { id: "stories", label: "Answers for one story" },
  { id: "unresolved", label: "Places for review" },
] as const
type View = (typeof VIEWS)[number]["id"]

type Listed = { key: string } & Found
type Found = { total: number; learning: boolean; offReason: string | null } & (
  | { view: "spellings" | "stories"; items: PlaceNameAnswer[] }
  | { view: "unresolved"; items: PlaceNameUse[] }
)

const day = (value: string) => new Date(value).toLocaleDateString()

function knownSpellings(answer: PlaceNameAnswer): string {
  if (answer.known_spellings.length === 0) {
    return `but our list of counties${answer.within ? ` in ${answer.within}` : ""} does not have it.`
  }
  const known = answer.known_spellings.map((name) => `“${name}”`).join(" and ")
  return `but our list only has ${known}.`
}

function answerText(answer: PlaceNameAnswer, learning: boolean): string {
  if (answer.kind === "story") {
    return (
      `“${answer.name}” does not say clearly which ${answer.part} it means. ` +
      `The AI read it as ${answer.read_as}, for this story only.`
    )
  }
  const where = answer.within ? `, for places in ${answer.within}` : ""
  return (
    `“${answer.name}” was not recognized as a ${answer.part}. ` +
    `A story said “${answer.full_name}”, ${knownSpellings(answer)} ` +
    `The AI read it as ${answer.meaning}.` +
    (answer.undone || !learning ? "" : ` We now read “${answer.name}” this way in every story${where}.`)
  )
}

function undoneText(answer: PlaceNameAnswer): string {
  const who = answer.undone_by ? ` by ${answer.undone_by}` : ""
  const when = answer.undone_at ? ` on ${day(answer.undone_at)}` : ""
  return `Undone${who}${when}. We do not use this answer any more.`
}

function Story({ story, sentence }: { story: PlaceNameStory; sentence: string }) {
  const words = sentence.trim()
  const title = story.title ?? story.url ?? "The title is not available"
  return (
    <p className="mt-2 text-sm text-muted-foreground">
      Story:{" "}
      {story.url ? (
        <a className="underline" href={story.url} target="_blank" rel="noreferrer">
          {title}
        </a>
      ) : (
        title
      )}
      <br />
      {words ? `Sentence: “${words}”` : "The sentence is not available."}
    </p>
  )
}

const NOTICE_TEXT: Record<NoticeStatus, string> = {
  waiting: "waits",
  sent: "sent",
  failed: "not sent",
}

/** The messages to the editors about this entry, and a button when one of them did not go out. */
function Notice({
  notice,
  stylebookSlug,
  onSent,
}: {
  notice: PlaceNameNotice
  stylebookSlug: string
  onSent: () => void
}) {
  const [asking, setAsking] = useState(false)
  const [error, setError] = useState("")

  async function sendAgain() {
    setAsking(true)
    setError("")
    try {
      await sendPlaceNameNoticeAgain(stylebookSlug, notice.id)
      onSent()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setAsking(false)
    }
  }

  return (
    <p className="mt-1 text-xs text-muted-foreground">
      Email: {NOTICE_TEXT[notice.email]}. Slack: {NOTICE_TEXT[notice.slack]}.
      {notice.email === "failed" || notice.slack === "failed" ? (
        <Button
          variant="link"
          size="sm"
          className="h-auto px-2 py-0 text-xs"
          disabled={asking}
          onClick={() => void sendAgain()}
        >
          Send again
        </Button>
      ) : null}
      {error ? <span role="alert"> {error}</span> : null}
    </p>
  )
}

function AnswerCard({
  answer,
  learning,
  stylebookSlug,
  onUndo,
  onSent,
}: {
  answer: PlaceNameAnswer
  stylebookSlug: string
  learning: boolean
  onUndo: () => void
  onSent: () => void
}) {
  return (
    <div className="flex items-start justify-between gap-4 p-4">
      <div>
        <p className="text-sm">{answerText(answer, learning)}</p>
        {answer.undone ? <p className="mt-1 text-sm font-medium">{undoneText(answer)}</p> : null}
        <Story story={answer.story} sentence={answer.sentence} />
        <p className="mt-1 text-xs text-muted-foreground">
          {day(answer.created_at)}
          {answer.kind === "spelling"
            ? ` – used in ${answer.story_count === 1 ? "1 story" : `${answer.story_count} stories`}`
            : null}
        </p>
        {answer.notice ? (
          <Notice notice={answer.notice} stylebookSlug={stylebookSlug} onSent={onSent} />
        ) : null}
      </div>
      {answer.undone ? null : (
        <Button variant="outline" onClick={onUndo} aria-label={`Undo “${answer.name}”`}>
          Undo
        </Button>
      )}
    </div>
  )
}

const STATE_TEXT: Record<"waiting" | "solved" | "gone", string> = {
  waiting: "Waits for a decision",
  solved: "Solved",
  gone: "Not in the story any more",
}

function UseCard({
  use,
  stylebookSlug,
  onSent,
}: {
  use: PlaceNameUse
  stylebookSlug: string
  onSent: () => void
}) {
  return (
    <div className="flex items-start justify-between gap-4 p-4">
      <div>
        <p className="text-sm">
          <span className="font-medium">“{use.name}”</span>
          {use.state ? ` – ${STATE_TEXT[use.state]}` : null}
        </p>
        {use.reason ? <p className="mt-1 text-sm">{use.reason}</p> : null}
        {use.story_meaning ? (
          <p className="mt-1 text-sm">
            In the story it read {use.story_meaning}. For the spelling alone it{" "}
            {use.spelling_meaning ? `read ${use.spelling_meaning}` : "was not sure"}. We used neither.
          </p>
        ) : use.answer_meaning ? (
          <p className="mt-1 text-sm">
            The AI read it as {use.answer_meaning}.
            {use.answer_undone ? " This answer was undone, and we do not use it any more." : null}
          </p>
        ) : null}
        <Story story={use.story} sentence={use.sentence} />
        <p className="mt-1 text-xs text-muted-foreground">
          {day(use.created_at)} – {use.project_name}
        </p>
        {use.notice ? (
          <Notice notice={use.notice} stylebookSlug={stylebookSlug} onSent={onSent} />
        ) : null}
      </div>
      {use.state === "waiting" && use.stylebook_slug ? (
        <Button variant="outline" asChild>
          <Link
            to={`${stylebookCatalogBasePath(use.stylebook_slug)}/locations/candidates?project=${encodeURIComponent(use.project_slug)}`}
          >
            Decide
          </Link>
        </Button>
      ) : null}
    </div>
  )
}

function idParam(value: string | null): number | null {
  return value && /^\d+$/.test(value) ? Number(value) : null
}

/**
 * Spellings that the AI taught us, its answers for one story, and the places that need a person.
 *
 * `?answer=<id>` and `?place=<id>` show one entry. Messages to editors link to them.
 */
export default function PlaceNames() {
  const { stylebookSlug } = useProjectCatalogScope()
  const crumbRoot = useScopeBreadcrumbRoot()
  const [params, setParams] = useSearchParams()
  const answerId = idParam(params.get("answer"))
  const placeId = idParam(params.get("place"))
  const view = VIEWS.find((v) => v.id === params.get("view"))?.id ?? "spellings"
  const page = Math.max(1, idParam(params.get("page")) ?? 1)
  const single = answerId !== null || placeId !== null

  /** What the URL asks for. A slow answer for another URL is not shown. */
  const wanted = JSON.stringify([stylebookSlug, answerId, placeId, view, page])

  const [loaded, setListed] = useState<Listed | null>(null)
  const [error, setError] = useState<{ key: string; text: string; denied: boolean } | null>(null)
  const [undoing, setUndoing] = useState<PlaceNameAnswer | null>(null)
  const [version, setVersion] = useState(0)
  const reload = useCallback(() => setVersion((value) => value + 1), [])
  /** The sender can need some minutes, so the state of a message is read again for a while. */
  const [sentAt, setSentAt] = useState(0)
  const reloadAfterSending = useCallback(() => {
    reload()
    setSentAt(Date.now())
  }, [reload])
  useEffect(() => {
    if (!sentAt) return
    const timer = setInterval(() => {
      if (Date.now() - sentAt > 10 * 60_000) clearInterval(timer)
      else reload()
    }, 15_000)
    return () => clearInterval(timer)
  }, [sentAt, reload])
  const listed = loaded?.key === wanted ? loaded : null
  const failed = error?.key === wanted ? error : null

  const show = useCallback(
    (next: { view: View; page?: number }) => {
      setParams((old) => {
        const changed = new URLSearchParams(old)
        changed.delete("answer")
        changed.delete("place")
        changed.set("view", next.view)
        if (next.page && next.page > 1) changed.set("page", String(next.page))
        else changed.delete("page")
        return changed
      })
    },
    [setParams],
  )

  useEffect(() => {
    if (!stylebookSlug) return
    let current = true
    const load = async (): Promise<Found> => {
      if (answerId !== null) {
        const { item, learning, off_reason } = await getPlaceNameAnswer(stylebookSlug, answerId)
        const found = item.kind === "spelling" ? "spellings" : "stories"
        return { view: found, items: [item], total: 1, learning, offReason: off_reason }
      }
      if (placeId !== null) {
        const { item, learning, off_reason } = await getPlaceNameUse(stylebookSlug, placeId)
        return { view: "unresolved", items: [item], total: 1, learning, offReason: off_reason }
      }
      const offset = (page - 1) * PER_PAGE
      if (view === "unresolved") {
        const { off_reason, ...found } = await listUnresolvedPlaceNames(
          stylebookSlug,
          PER_PAGE,
          offset,
        )
        return { view, ...found, offReason: off_reason }
      }
      const kind = view === "spellings" ? "spelling" : "story"
      const { off_reason, ...found } = await listPlaceNameAnswers(
        stylebookSlug,
        kind,
        PER_PAGE,
        offset,
      )
      return { view, ...found, offReason: off_reason }
    }
    setError(null)
    load()
      .then((found) => current && setListed({ ...found, key: wanted }))
      .catch((e: unknown) => {
        if (!current) return
        setListed(null)
        setError({
          key: wanted,
          text: e instanceof Error ? e.message : String(e),
          denied: e instanceof StylebookApiError && e.status === 403,
        })
      })
    return () => {
      current = false
    }
  }, [stylebookSlug, answerId, placeId, view, page, version, wanted])

  const active = single ? listed?.view : view
  const totalPages = Math.max(1, Math.ceil((listed?.total ?? 0) / PER_PAGE))

  let body: ReactNode
  if (failed) {
    body = (
      <p role="alert" className="p-6 text-sm text-destructive">
        {failed.text}
      </p>
    )
  } else if (!listed) {
    body = <p className="p-6 text-sm text-muted-foreground">Loading…</p>
  } else if (listed.items.length === 0) {
    body = <p className="p-6 text-sm text-muted-foreground">There is nothing here yet.</p>
  } else {
    body = (
      <ul className="divide-y">
        {listed.view === "unresolved"
          ? listed.items.map((use) => (
              <li key={use.id}>
                <UseCard use={use} stylebookSlug={stylebookSlug} onSent={reloadAfterSending} />
              </li>
            ))
          : listed.items.map((answer) => (
              <li key={answer.id}>
                <AnswerCard
                  answer={answer}
                  learning={listed.learning}
                  stylebookSlug={stylebookSlug}
                  onUndo={() => setUndoing(answer)}
                  onSent={reloadAfterSending}
                />
              </li>
            ))}
      </ul>
    )
  }

  if (failed?.denied) {
    return (
      <p role="alert" className="text-sm">
        Only people who can edit this Stylebook can see this page.
      </p>
    )
  }

  return (
    <div className="space-y-6">
      <div>
        <Breadcrumbs items={[{ label: crumbRoot.label }]} className="mb-3" />
        <h1 className="text-3xl font-bold">Place names</h1>
        <p className="mt-2 text-muted-foreground">
          Some stories write a place in a way that we do not know. The AI then says which state,
          country, or county is meant. Check its answers here, and undo the ones that are wrong.
          This page has the stories of all projects.
        </p>
      </div>

      <StylebookHomeTabs />

      <div className="flex gap-2" role="group" aria-label="What to show">
        {VIEWS.map((entry) => (
          <Button
            key={entry.id}
            variant={active === entry.id ? "default" : "outline"}
            aria-pressed={active === entry.id}
            onClick={() => show({ view: entry.id })}
          >
            {entry.label}
          </Button>
        ))}
      </div>

      {listed && !listed.learning ? (
        <p className="text-sm text-muted-foreground">
          {listed.offReason ?? "The AI is turned off."} It gives no new answers, and its saved
          answers are not used.
        </p>
      ) : null}

      <div className="rounded-md border">{body}</div>

      {single ? (
        <Button variant="outline" onClick={() => show({ view: active ?? "spellings" })}>
          Show all
        </Button>
      ) : (
        <div className="flex items-center justify-between">
          <p className="text-sm text-muted-foreground">
            Page {page} of {totalPages}
          </p>
          <div className="flex gap-2">
            <Button
              variant="outline"
              disabled={page <= 1}
              onClick={() => show({ view, page: page - 1 })}
            >
              Previous
            </Button>
            <Button
              variant="outline"
              disabled={page >= totalPages}
              onClick={() => show({ view, page: page + 1 })}
            >
              Next
            </Button>
          </div>
        </div>
      )}

      {undoing ? (
        <PlaceNameUndoDialog
          answer={undoing}
          stylebookSlug={stylebookSlug}
          onClose={() => setUndoing(null)}
          onUndone={reload}
        />
      ) : null}
    </div>
  )
}
