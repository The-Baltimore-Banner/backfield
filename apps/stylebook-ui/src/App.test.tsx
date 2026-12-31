import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { MemoryRouter, Outlet, useLocation } from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useSignOut } from "@/lib/useSignOut"
import App from "./App"

vi.mock("@/components/Layout", () => ({
  default: () => {
    const signOut = useSignOut()
    return (
      <>
        <button onClick={() => void signOut()}>Sign out</button>
        <Outlet />
      </>
    )
  },
}))
vi.mock("@/pages/Login", () => ({
  default: () => <p>{`sign-in, wanted: ${useLocation().state?.wanted ?? "nothing"}`}</p>,
}))

let signedIn: boolean
beforeEach(() => {
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
    if (String(input).includes("/logout")) signedIn = false
    const me = signedIn
      ? { authenticated: true, email: "e@example.com", organization_id: 1, organization_slug: "acme" }
      : { authenticated: false }
    return new Response(JSON.stringify(me), { headers: { "Content-Type": "application/json" } })
  })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const page = "/org/acme/stylebook/main/agents/x?answer=7"

function open() {
  render(
    <MemoryRouter initialEntries={[page]}>
      <App />
    </MemoryRouter>,
  )
}

describe("the way to the sign-in page", () => {
  it("keeps the page that a signed-out person asked for", async () => {
    signedIn = false
    open()
    expect(await screen.findByText(`sign-in, wanted: ${page}`)).toBeInTheDocument()
  })

  it("keeps nothing for the next person after a sign-out", async () => {
    signedIn = true
    open()
    fireEvent.click(await screen.findByRole("button", { name: "Sign out" }))
    await screen.findByText(/^sign-in/)
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(screen.getByText("sign-in, wanted: nothing")).toBeInTheDocument()
  })
})
