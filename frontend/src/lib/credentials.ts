import type { DecisionActor } from '../api/types'
import { accessToken } from './oidc'

type StaticRole = 'viewer' | 'analyst' | 'customer'

const ENV_KEYS: Record<StaticRole, string> = {
  viewer: 'VITE_VIEWER_TOKEN',
  analyst: 'VITE_ANALYST_TOKEN',
  customer: 'VITE_CUSTOMER_TOKEN',
}

const ROLE_NAMES: Record<DecisionActor, string> = {
  analyst: 'analyst console',
  customer: 'cardholder channel',
}

/** A static role's token. A shared build takes it from localStorage, set once per
 *  browser by the person using that role (or by the demo login). A token built into the
 *  bundle is readable by anyone who can open the page, so VITE_*_TOKEN is for a build
 *  only its owner can reach. */
function storedToken(role: StaticRole): string | null {
  const built = (import.meta.env as Record<string, string | undefined>)[ENV_KEYS[role]]
  if (built) return built
  try {
    return window.localStorage.getItem(`prism.credential.${role}`)
  } catch {
    return null
  }
}

export type Need = 'read' | DecisionActor

/** The bearer token a call carries: the bank sign-in's access token when signed in that
 *  way (it holds every role the person has), else the static token of the role the call
 *  needs; reading the boards takes the viewer token, or the analyst's, which also reads. */
export function bearerFor(need: Need): string | null {
  const signedIn = accessToken()
  if (signedIn) return signedIn
  if (need === 'read') return storedToken('viewer') ?? storedToken('analyst')
  return storedToken(need)
}

/** The token a board posts verdicts with. */
export function credentialFor(actor: DecisionActor): string | null {
  return bearerFor(actor)
}

export const MISSING_CREDENTIAL = (actor: DecisionActor): string =>
  `No credential for the ${ROLE_NAMES[actor]}: sign in, set ${ENV_KEYS[actor]} when building, ` +
  `or localStorage prism.credential.${actor} in this browser.`
