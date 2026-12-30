import { useEffect, useState } from "react"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { StylebookApiError } from "@/lib/stylebook-api/client"
import {
  previewPlaceNameUndo,
  undoPlaceName,
  type PlaceNameAnswer,
  type UndoItem,
  type UndoResult,
} from "@/lib/stylebook-api/placeNames"

const SHOWN = 50

function itemText(item: UndoItem): string {
  if (item.kind === "place") return `Saved place “${item.name}”`
  if (item.kind === "record") return `Stylebook location “${item.name}”`
  return `“${item.name}” in the story ${item.story ? `“${item.story}”` : (item.story_url ?? "")}`.trim()
}

function ItemList({ title, items }: { title: string; items: UndoItem[] }) {
  const [all, setAll] = useState(false)
  if (items.length === 0) return null
  const shown = all ? items : items.slice(0, SHOWN)
  return (
    <section>
      <h3 className="text-sm font-semibold">
        {title} ({items.length})
      </h3>
      <ul className="mt-1 list-disc space-y-1 pl-5 text-sm">
        {shown.map((item, index) => (
          <li key={`${item.kind}-${item.id}-${index}`}>
            {itemText(item)}
            {item.why ? <span className="text-muted-foreground"> – {item.why}</span> : null}
          </li>
        ))}
      </ul>
      {items.length > shown.length ? (
        <Button variant="link" className="px-0" onClick={() => setAll(true)}>
          Show {items.length - shown.length} more
        </Button>
      ) : null}
    </section>
  )
}

function storyCount(count: number): string {
  return count === 1 ? "1 story" : `${count} stories`
}

/** Shows what an undo would do, does it after the editor confirms, and shows what it did. */
export function PlaceNameUndoDialog({
  answer,
  stylebookSlug,
  onClose,
  onUndone,
}: {
  answer: PlaceNameAnswer
  stylebookSlug: string
  onClose: () => void
  onUndone: () => void
}) {
  const [preview, setPreview] = useState<UndoResult | null>(null)
  const [done, setDone] = useState<UndoResult | null>(null)
  const [working, setWorking] = useState(false)
  const [error, setError] = useState<unknown>(null)
  /** Somebody else undid it. There is nothing left to confirm. */
  const tooLate = error instanceof StylebookApiError && error.status === 409

  useEffect(() => {
    let current = true
    previewPlaceNameUndo(stylebookSlug, answer.id)
      .then((result) => current && setPreview(result))
      .catch((e: unknown) => current && setError(e))
    return () => {
      current = false
    }
  }, [stylebookSlug, answer.id])

  function close() {
    if (tooLate) onUndone()
    onClose()
  }

  async function confirm() {
    setWorking(true)
    setError(null)
    try {
      setDone(await undoPlaceName(stylebookSlug, answer.id))
      onUndone()
    } catch (e) {
      setError(e)
      if (e instanceof StylebookApiError && e.status === 409) onUndone()
    } finally {
      setWorking(false)
    }
  }

  const shown = done ?? (tooLate ? null : preview)
  const later =
    answer.kind === "spelling"
      ? `Later stories with “${answer.name}”${answer.within ? ` for a place in ${answer.within}` : ""} go to review, if we still do not know it then. The AI is not asked about it again.`
      : `“${answer.name}” goes to review in this story, also when the story is processed again. Other stories do not change.`

  return (
    <Dialog open onOpenChange={(open) => !open && !working && close()}>
      <DialogContent className="max-h-[85vh] max-w-2xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle>
            {done
              ? `“${answer.name}” is no longer read as ${answer.meaning}`
              : `Stop reading “${answer.name}” as ${answer.meaning}?`}
          </DialogTitle>
          <DialogDescription>
            {shown
              ? `${done ? "This changed" : "This changes"} ${storyCount(shown.stories)}. ${later}`
              : later}
          </DialogDescription>
        </DialogHeader>
        {error ? (
          <p role="alert" className="text-sm text-destructive">
            {error instanceof Error ? error.message : String(error)}
          </p>
        ) : null}
        {!shown && !error ? (
          <p className="text-sm text-muted-foreground">Checking what would change…</p>
        ) : null}
        {shown ? (
          <div className="space-y-4">
            <ItemList title={done ? "Removed" : "Will be removed"} items={shown.removed} />
            <ItemList title={done ? "Went to review" : "Will go to review"} items={shown.for_review} />
            <ItemList title={done ? "Kept" : "Will be kept"} items={shown.kept} />
          </div>
        ) : null}
        <DialogFooter>
          <Button variant="outline" onClick={close} disabled={working}>
            {done ? "Close" : "Cancel"}
          </Button>
          {done ? null : (
            <Button variant="destructive" onClick={() => void confirm()} disabled={!preview || working || tooLate}>
              {working ? "Undoing…" : "Undo"}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
