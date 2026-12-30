/** The page that a signed-out person asked for, kept in the router state of the sign-in page. */
export interface SignInState {
  wanted?: string
}

/** Only a path of this site. Anything else gives the start page. */
export function wantedPath(state: unknown): string {
  const wanted = (state as SignInState | null)?.wanted
  if (typeof wanted !== "string" || !/^\/(?![/\\])/.test(wanted) || /^\/login(?![^/?])/.test(wanted)) {
    return "/"
  }
  return wanted
}

/** The same page in the organization that the person chose. */
export function wantedPathInOrganization(state: unknown, organizationSlug: string): string {
  const page = wantedPath(state).replace(/^\/org\/[^/?]+(?=\/|\?|$)/, "")
  return `/org/${encodeURIComponent(organizationSlug)}${page.startsWith("/") ? page : `/${page}`}`
}
