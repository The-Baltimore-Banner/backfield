import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { Link, MemoryRouter, Route, Routes } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import * as api from "@/lib/stylebook-api/placeNames"
import type { PlaceNameAnswer, PlaceNameUse, UndoResult } from "@/lib/stylebook-api/placeNames"
import { StylebookApiError } from "@/lib/stylebook-api/client"
import { StylebookEditProvider } from "@/lib/stylebookEditContext"
import PlaceNames from "./PlaceNames"

vi.mock("@/lib/stylebook-api/placeNames", () => ({
  getPlaceNameAnswer: vi.fn(),
  getPlaceNameUse: vi.fn(),
  listPlaceNameAnswers: vi.fn(),
  listUnresolvedPlaceNames: vi.fn(),
  sendPlaceNameNoticeAgain: vi.fn(),
  previewPlaceNameUndo: vi.fn(),
  undoPlaceName: vi.fn(),
}))
vi.mock("@/lib/breadcrumbs", () => ({ useScopeBreadcrumbRoot: () => ({ label: "Stylebook" }) }))

const calif: PlaceNameAnswer = {
  id: 7,
  kind: "spelling",
  name: "Calif.",
  full_name: "Los Angeles, Calif.",
  part: "state",
  meaning: "California",
  read_as: "California",
  known_spellings: ["CA", "California"],
  within: null,
  story: { title: "A trip west", url: "https://x.test/1" },
  sentence: "They flew to Los Angeles, Calif., on Monday.",
  story_count: 3,
  created_at: "2027-01-02T12:00:00Z",
  undone: false,
  undone_at: null,
  undone_by: null,
  notice: { id: 70, email: "sent", slack: "failed" },
}
const waiting: PlaceNameUse = {
  id: 9,
  name: "Columbia",
  story: { title: null, url: null },
  sentence: "",
  created_at: "2027-01-02T12:00:00Z",
  reason: "The AI was not sure which place the story means.",
  state: "waiting",
  answer_id: null,
  answer_meaning: null,
  answer_undone: false,
  story_meaning: null,
  spelling_meaning: null,
  project_name: "News",
  project_slug: "news",
  stylebook_slug: "main",
  notice: { id: 90, email: "waiting", slack: "waiting" },
}
const item = { article_id: null, story: null, story_url: null, why: null }
const result: UndoResult = {
  answer_ids: [7],
  stories: 2,
  removed: [{ ...item, kind: "place", id: "1", name: "Los Angeles, CA" }],
  for_review: [
    { ...item, kind: "mention", id: "2", name: "Los Angeles, Calif.", story: "A trip west" },
  ],
  kept: [{ ...item, kind: "record", id: "3", name: "Zoo", why: "A person changed it." }],
}

function open(query = "", canEdit = true) {
  render(
    <StylebookEditProvider canEditStylebook={canEdit}>
      <MemoryRouter initialEntries={[`/stylebook/main/place-names${query}`]}>
        <Routes>
          <Route path="/stylebook/:stylebookSlug/place-names" element={<PlaceNames />} />
        </Routes>
      </MemoryRouter>
    </StylebookEditProvider>,
  )
}

beforeEach(() => {
  vi.mocked(api.listPlaceNameAnswers).mockResolvedValue({
    items: [calif],
    total: 1,
    learning: true,
    off_reason: null,
  })
  vi.mocked(api.listUnresolvedPlaceNames).mockResolvedValue({
    items: [waiting],
    total: 1,
    learning: true,
    off_reason: null,
  })
  vi.mocked(api.previewPlaceNameUndo).mockResolvedValue(result)
  vi.mocked(api.undoPlaceName).mockResolvedValue({ ...result, stories: 3 })
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe("PlaceNames", () => {
  it("says in plain words what happened to a spelling", async () => {
    open()

    expect(
      await screen.findByText(
        "“Calif.” was not recognized as a state. A story said “Los Angeles, Calif.”, but our " +
          "list only has “CA” and “California”. The AI read it as California. We now read " +
          "“Calif.” this way in every story.",
      ),
    ).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "A trip west" })).toHaveAttribute(
      "href",
      "https://x.test/1",
    )
    expect(screen.getByText(/used in 3 stories/)).toBeInTheDocument()
  })

  it("shows what an undo would do, and undoes only after the editor confirms", async () => {
    open()
    fireEvent.click(await screen.findByRole("button", { name: "Undo “Calif.”" }))

    const dialog = await screen.findByRole("dialog")
    expect(await within(dialog).findByText("Will be removed (1)")).toBeInTheDocument()
    expect(within(dialog).getByText(/This changes 2 stories/)).toBeInTheDocument()
    expect(within(dialog).getByText("Saved place “Los Angeles, CA”")).toBeInTheDocument()
    expect(within(dialog).getByText(/A person changed it/)).toBeInTheDocument()
    expect(api.undoPlaceName).not.toHaveBeenCalled()

    fireEvent.click(within(dialog).getByRole("button", { name: "Undo" }))

    expect(await within(dialog).findByText("Removed (1)")).toBeInTheDocument()
    expect(within(dialog).getByText(/This changed 3 stories/)).toBeInTheDocument()
    expect(api.undoPlaceName).toHaveBeenCalledExactlyOnceWith("main", 7)
    await waitFor(() => expect(api.listPlaceNameAnswers).toHaveBeenCalledTimes(2))
  })

  it("does not offer the undo when the preview fails", async () => {
    vi.mocked(api.previewPlaceNameUndo).mockRejectedValue(
      new StylebookApiError(409, "This answer was undone already."),
    )
    open()
    fireEvent.click(await screen.findByRole("button", { name: "Undo “Calif.”" }))

    expect(await screen.findByRole("alert")).toHaveTextContent("This answer was undone already.")
    expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(api.listPlaceNameAnswers).toHaveBeenCalledTimes(2))
  })

  it("shows every row of a long list when the editor asks for it", async () => {
    const removed = Array.from({ length: 52 }, (_, n) => ({
      ...item,
      kind: "place" as const,
      id: String(n),
      name: `Place ${n}`,
    }))
    vi.mocked(api.previewPlaceNameUndo).mockResolvedValue({ ...result, removed })
    open()
    fireEvent.click(await screen.findByRole("button", { name: "Undo “Calif.”" }))
    fireEvent.click(await screen.findByRole("button", { name: "Show 2 more" }))
    expect(screen.getByText("Saved place “Place 51”")).toBeInTheDocument()
  })

  it("shows nothing but a message to a person who cannot edit", async () => {
    vi.mocked(api.listPlaceNameAnswers).mockRejectedValue(new StylebookApiError(403, "No"))
    open("", false)
    expect(await screen.findByRole("alert")).toHaveTextContent(/Only people who can edit/)
    expect(screen.queryByRole("heading", { name: "Place names" })).toBeNull()
  })

  it("does not show the old answer while a new link loads", async () => {
    vi.mocked(api.getPlaceNameAnswer).mockImplementation((_slug, id) =>
      id === 7 ? Promise.resolve({
      item: calif,
      learning: true,
    off_reason: null }) : new Promise(() => undefined),
    )
    render(
      <MemoryRouter initialEntries={["/stylebook/main/place-names?answer=7"]}>
        <Link to="/stylebook/main/place-names?answer=8">next</Link>
        <Routes>
          <Route path="/stylebook/:stylebookSlug/place-names" element={<PlaceNames />} />
        </Routes>
      </MemoryRouter>,
    )
    expect(await screen.findByText(/was not recognized/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("link", { name: "next" }))
    expect(await screen.findByText("Loading…")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /Undo/ })).toBeNull()
  })

  it("offers no second undo when somebody else was first", async () => {
    vi.mocked(api.undoPlaceName).mockRejectedValue(
      new StylebookApiError(409, "This answer was undone already."),
    )
    open()
    fireEvent.click(await screen.findByRole("button", { name: "Undo “Calif.”" }))
    const dialog = await screen.findByRole("dialog")
    await within(dialog).findByText("Will be removed (1)")
    fireEvent.click(within(dialog).getByRole("button", { name: "Undo" }))
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("undone already")
    expect(within(dialog).getByRole("button", { name: "Undo" })).toBeDisabled()
    expect(within(dialog).queryByText("Will be removed (1)")).toBeNull()
    await waitFor(() => expect(api.listPlaceNameAnswers).toHaveBeenCalledTimes(2))
  })

  it("keeps an undone spelling in the list without a button", async () => {
    vi.mocked(api.listPlaceNameAnswers).mockResolvedValue({
      items: [{ ...calif, undone: true, undone_by: "Ada", undone_at: "2027-01-03T12:00:00Z" }],
      total: 1,
      learning: false,
      off_reason: "The AI is off, because the email address is missing.",
    })
    open()

    expect(await screen.findByText(/^Undone by Ada on /)).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /Undo/ })).toBeNull()
    expect(screen.queryByText(/in every story/)).toBeNull()
    expect(screen.getByText(/because the email address is missing/)).toBeInTheDocument()
  })

  it("links a waiting place to the page where an editor decides", async () => {
    open("?view=unresolved")

    expect(await screen.findByText("The AI was not sure which place the story means.")).toBeVisible()
    expect(screen.getByText(/The sentence is not available/)).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Decide" })).toHaveAttribute(
      "href",
      "/stylebook/main/locations/candidates?project=news",
    )
  })

  it("opens one answer and one place from a link", async () => {
    vi.mocked(api.getPlaceNameAnswer).mockResolvedValue({
      item: calif,
      learning: true,
      off_reason: null,
    })
    open("?answer=7")
    expect(await screen.findByText(/was not recognized as a state/)).toBeInTheDocument()
    expect(api.getPlaceNameAnswer).toHaveBeenCalledWith("main", 7)
    expect(api.listPlaceNameAnswers).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Show all" }))
    await waitFor(() => expect(api.listPlaceNameAnswers).toHaveBeenCalled())
    cleanup()

    vi.mocked(api.getPlaceNameUse).mockResolvedValue({
      item: {
        ...waiting,
        state: "solved",
        story_meaning: "California",
        spelling_meaning: "Maryland",
      },
      learning: true,
      off_reason: null,
    })
    open("?place=9")
    expect(await screen.findByText(/We used neither/)).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Decide" })).toBeNull()
  })

  it("shows its tab only to people who can edit", async () => {
    open("", false)
    await screen.findByText(/was not recognized/)
    expect(screen.queryByRole("link", { name: "Place names" })).toBeNull()
    cleanup()
    open()
    expect(await screen.findByRole("link", { name: "Place names" })).toBeInTheDocument()
  })

  it("shows a message that was not sent, sends it again, and then shows its new state", async () => {
    vi.mocked(api.sendPlaceNameNoticeAgain).mockResolvedValue({})
    open()
    expect(await screen.findByText(/Email: sent\. Slack: not sent\./)).toBeInTheDocument()

    vi.mocked(api.listPlaceNameAnswers).mockResolvedValue({
      items: [{ ...calif, notice: { id: 70, email: "sent", slack: "waiting" } }],
      total: 1,
      learning: true,
      off_reason: null,
    })
    fireEvent.click(screen.getByRole("button", { name: "Send again" }))

    expect(await screen.findByText(/Email: sent\. Slack: waits\./)).toBeInTheDocument()
    expect(api.sendPlaceNameNoticeAgain).toHaveBeenCalledWith("main", 70)
    expect(screen.queryByRole("button", { name: "Send again" })).toBeNull()
  })

  it("says when a new try did not start", async () => {
    vi.mocked(api.sendPlaceNameNoticeAgain).mockRejectedValue(new Error("Not set up."))
    open()
    fireEvent.click(await screen.findByRole("button", { name: "Send again" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Not set up.")
    expect(screen.getByRole("button", { name: "Send again" })).toBeEnabled()
  })

  it("says why the AI is off also for one place for review", async () => {
    vi.mocked(api.getPlaceNameUse).mockResolvedValue({
      item: waiting,
      learning: false,
      off_reason: "The AI is off, because the email address is missing.",
    })
    open("?place=9")
    expect(await screen.findByText(/because the email address is missing/)).toBeInTheDocument()
    expect(screen.getByText(/Email: waits\. Slack: waits\./)).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Send again" })).toBeNull()
  })
})
