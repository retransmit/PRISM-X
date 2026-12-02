import { ApiError, postDemoSession } from '../api/client'

export type DemoRole = 'analyst' | 'admin' | 'customer'

export interface AuthUser {
  id: string
  name: string
  email: string
  role: DemoRole
  title: string
}

/** The demo login's personas. They are not accounts: nothing checks who signs in as
 *  one, and the emails use the reserved .invalid domain so none can reach a person. */
export const DEMO_USERS: Record<DemoRole, AuthUser> = {
  analyst: {
    id: 'demo-analyst',
    name: 'Demo Analyst',
    email: 'analyst@demo.invalid',
    role: 'analyst',
    title: 'Fraud analyst (demo persona)',
  },
  admin: {
    id: 'demo-admin',
    name: 'Demo Admin',
    email: 'admin@demo.invalid',
    role: 'admin',
    title: 'Risk operations (demo persona, analyst and cardholder)',
  },
  customer: {
    id: 'demo-customer',
    name: 'Demo Cardholder',
    email: 'cardholder@demo.invalid',
    role: 'customer',
    title: 'Cardholder (demo persona)',
  },
}

const STORAGE_KEY = 'prism.auth.user'
// The verdict roles whose credentials the last demo session stored, so signing out
// removes exactly those and leaves a token the person set by hand alone.
const ISSUED_KEY = 'prism.demo.issued'

/** Read the signed-in persona from localStorage. */
export function getStoredUser(): AuthUser | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    return JSON.parse(raw) as AuthUser
  } catch {
    return null
  }
}

/** Remember the signed-in persona. It carries no credential: verdicts still need
 *  the role's token, from a demo session or set by hand. */
export function setStoredUser(user: AuthUser | null): void {
  try {
    if (user) {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(user))
    } else {
      window.localStorage.removeItem(STORAGE_KEY)
    }
  } catch {
    // Non-fatal if localStorage is disabled in restricted browser modes
  }
}

/** Ask the service for the persona's verdict credentials and keep them in this
 *  browser. Null when they were stored; otherwise the reason, in the service's own
 *  words when it gave one (a deployment without api.demo_login answers 404). */
export async function startDemoSession(role: DemoRole | 'guest'): Promise<string | null> {
  try {
    const session = await postDemoSession(role)
    const issued = Object.keys(session.credentials)
    for (const [name, token] of Object.entries(session.credentials)) {
      window.localStorage.setItem(`prism.credential.${name}`, token)
    }
    window.localStorage.setItem(ISSUED_KEY, JSON.stringify(issued))
    return null
  } catch (error) {
    if (error instanceof ApiError) return error.detail ?? error.message
    return 'The demo credentials could not be stored in this browser.'
  }
}

/** Remove the credentials the last demo session stored. */
export function endDemoSession(): void {
  try {
    const raw = window.localStorage.getItem(ISSUED_KEY)
    const issued: unknown = raw ? JSON.parse(raw) : []
    if (Array.isArray(issued)) {
      for (const name of issued) window.localStorage.removeItem(`prism.credential.${String(name)}`)
    }
    window.localStorage.removeItem(ISSUED_KEY)
  } catch {
    // Nothing stored, or storage is disabled.
  }
}

export function clearStoredUser(): void {
  endDemoSession()
  setStoredUser(null)
}
