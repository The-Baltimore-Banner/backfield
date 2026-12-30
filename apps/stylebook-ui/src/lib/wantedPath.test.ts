import { describe, expect, it } from "vitest"
import { wantedPath, wantedPathInOrganization } from "./wantedPath"

const page = "/stylebook/main/place-names?answer=7"

describe("the page that a person wanted before the sign-in", () => {
  it("is kept, with its query", () => {
    expect(wantedPath({ wanted: page })).toBe(page)
    expect(wantedPath({ wanted: `/org/acme${page}` })).toBe(`/org/acme${page}`)
  })

  it.each([
    null,
    undefined,
    {},
    { wanted: 7 },
    { wanted: "https://evil.test/" },
    { wanted: "//evil.test/" },
    { wanted: "/\\evil.test/" },
    { wanted: "/login" },
    { wanted: "/login?x=1" },
    { wanted: "/org/acme/account/password" },
  ])("is the start page for %j", (state) => {
    expect(wantedPath(state)).toBe("/")
  })

  it("moves to the organization that the person chose", () => {
    expect(wantedPathInOrganization({ wanted: page }, "acme")).toBe(`/org/acme${page}`)
    expect(wantedPathInOrganization({ wanted: `/org/acme${page}` }, "acme")).toBe(`/org/acme${page}`)
    expect(wantedPathInOrganization({ wanted: `/org/old${page}` }, "acme")).toBe("/org/acme/")
    expect(wantedPathInOrganization({ wanted: `/org/acme2${page}` }, "acme")).toBe("/org/acme/")
    expect(wantedPathInOrganization({ wanted: "/org/acme?stylebook=metro" }, "acme")).toBe(
      "/org/acme?stylebook=metro",
    )
    expect(wantedPathInOrganization(null, "a b")).toBe("/org/a%20b/")
  })
})
