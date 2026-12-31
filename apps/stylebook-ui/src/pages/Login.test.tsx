import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom"
import { afterEach, describe, expect, it, vi } from "vitest"
import Login from "./Login"

vi.mock("@/lib/auth", () => ({ useAuth: () => ({ checkAuth: vi.fn() }) }))

function Here() {
  const { pathname, search } = useLocation()
  return <p>{`at ${pathname}${search}`}</p>
}

function signIn(wanted: string | undefined, ...answers: object[]) {
  const fetched = vi.fn()
  for (const answer of answers) fetched.mockResolvedValueOnce({ ok: true, json: async () => answer })
  vi.stubGlobal("fetch", fetched)
  render(
    <MemoryRouter initialEntries={[{ pathname: "/login", state: wanted ? { wanted } : null }]}>
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route path="*" element={<Here />} />
      </Routes>
    </MemoryRouter>,
  )
  fireEvent.change(screen.getByLabelText("Email"), { target: { value: "e@example.com" } })
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: "x" } })
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("sign-in", () => {
  const link = "/stylebook/main/place-names?answer=7"

  it("opens the page of the link", async () => {
    signIn(link, {})
    expect(await screen.findByText(`at ${link}`)).toBeInTheDocument()
  })

  it("opens the start page without a link", async () => {
    signIn(undefined, {})
    expect(await screen.findByText("at /")).toBeInTheDocument()
  })

  it("asks for a new password first", async () => {
    signIn(link, { must_change_password: true })
    expect(await screen.findByText("at /account/password")).toBeInTheDocument()
  })

  it("opens the page of the link in the organization that the person chose", async () => {
    signIn(
      link,
      {
        organization_selection_required: true,
        organizations: [{ id: 1, name: "Acme", slug: "acme" }],
      },
      {},
    )
    fireEvent.click(await screen.findByRole("button", { name: "Acme" }))
    expect(await screen.findByText(`at /org/acme${link}`)).toBeInTheDocument()
  })
})
