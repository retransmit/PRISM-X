import { UserManager, WebStorageStateStore, type User } from 'oidc-client-ts'
import type { AuthConfig } from '../api/types'

/** Sign-in through the bank's OpenID Connect provider: the authorisation code flow with
 *  PKCE, configured from the service at runtime so one build serves any bank. The
 *  signed-in user is kept in sessionStorage, which ends with the browser tab.
 *
 *  The access token is renewed before it expires (with the refresh token the provider
 *  issues to the dashboard's client); the token sent with each call follows the renewals,
 *  and is dropped when the token expires or the session ends. Signing out ends the
 *  session at the provider too, so the next person at the desk signs in as themselves. */

let manager: UserManager | null = null
let token: string | null = null
let idToken: string | null = null

function remember(user: User | null): void {
  token = user && !user.expired ? user.access_token : null
  idToken = user ? (user.id_token ?? null) : null
}

function managerFor(config: AuthConfig): UserManager {
  if (!manager) {
    const redirect = `${window.location.origin}/`
    manager = new UserManager({
      authority: config.issuer ?? '',
      client_id: config.client_id ?? '',
      redirect_uri: redirect,
      post_logout_redirect_uri: redirect,
      response_type: 'code',
      scope: config.scopes ?? 'openid',
      automaticSilentRenew: true,
      userStore: new WebStorageStateStore({ store: window.sessionStorage }),
    })
    manager.events.addUserLoaded((user) => remember(user))
    manager.events.addUserUnloaded(() => remember(null))
    manager.events.addAccessTokenExpired(() => {
      token = null
    })
    manager.events.addSilentRenewError(() => {
      // The renewal failed; the token stands until it expires, then the next call's 401
      // sends the person to sign in again.
    })
  }
  return manager
}

export async function startSignIn(config: AuthConfig): Promise<void> {
  await managerFor(config).signinRedirect()
}

/** Complete a sign-in when the provider has redirected back with ?code=&state=; true
 *  when one was completed. The code and state are removed from the address. */
export async function finishSignIn(config: AuthConfig): Promise<boolean> {
  const query = new URLSearchParams(window.location.search)
  if (!query.has('code') || !query.has('state')) return false
  const user = await managerFor(config).signinRedirectCallback()
  remember(user)
  window.history.replaceState(null, '', `${window.location.pathname}${window.location.hash}`)
  return true
}

/** Pick up a sign-in kept from earlier in this tab, if it has not expired. */
export async function restoreSignIn(config: AuthConfig): Promise<boolean> {
  remember(await managerFor(config).getUser())
  return token !== null
}

export function accessToken(): string | null {
  return token
}

/** End the session here and at the provider (which then returns to the dashboard). */
export async function signOut(): Promise<void> {
  const hint = idToken
  token = null
  idToken = null
  if (!manager) return
  await manager.removeUser()
  await manager.signoutRedirect(hint ? { id_token_hint: hint } : undefined)
}
