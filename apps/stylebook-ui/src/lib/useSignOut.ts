import { useCallback } from "react"
import { useNavigate } from "react-router-dom"
import { useAuth } from "@/lib/auth"

/**
 * Sign out and show the sign-in page.
 *
 * It leaves the page first. Otherwise the page is asked for again without a session, and the next
 * person who signs in here gets the page of this one.
 */
export function useSignOut(): () => Promise<void> {
  const { logout } = useAuth()
  const navigate = useNavigate()
  return useCallback(async () => {
    navigate("/login", { replace: true })
    await logout()
  }, [logout, navigate])
}
