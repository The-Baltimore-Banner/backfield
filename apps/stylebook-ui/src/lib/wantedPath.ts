/** The page that a signed-out person asked for, kept in the router state of the sign-in page. */
export interface SignInState {
  wanted?: string
}

const SIGN_IN_PAGES = /^(?:\/org\/[^/?]+)?\/(?:login|account\/password)(?:[/?]|$)/

/** Only a path of this site. Anything else gives the start page. */
export function wantedPath(state: unknown): string {
  const wanted = (state as SignInState | null)?.wanted
  if (typeof wanted !== "string" || !/^\/(?![/\\])/.test(wanted) || SIGN_IN_PAGES.test(wanted)) {
    return "/"
  }
  return wanted
}

/**
 * The same page in the organization that the person chose. A page of another organization has ids
 * that this one does not know, so the person gets the start page.
 */
export function wantedPathInOrganization(state: unknown, organizationSlug: string): string {
  const base = `/org/${encodeURIComponent(organizationSlug)}`
  const page = wantedPath(state)
  if (!page.startsWith("/org/")) return `${base}${page}`
  const isTheSame = page.startsWith(base) && /^(?:[/?]|$)/.test(page.slice(base.length))
  return isTheSame ? page : `${base}/`
}
