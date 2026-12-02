import { afterEach, describe, expect, it, vi } from 'vitest'

const signinRedirectCallback = vi.fn(async () => ({ access_token: 'at-1', id_token: 'id-1', expired: false }))
const signinRedirect = vi.fn(async () => undefined)
const signoutRedirect = vi.fn(async () => undefined)
const handlers: Record<string, (user?: unknown) => void> = {}
const on = (name: string) => vi.fn((callback: (user?: unknown) => void) => {
  handlers[name] = callback
})

vi.mock('oidc-client-ts', () => ({
  UserManager: vi.fn().mockImplementation(function () {
    return {
      signinRedirectCallback,
      signinRedirect,
      signoutRedirect,
      getUser: vi.fn(async () => ({ access_token: 'at-1', id_token: 'id-1', expired: false })),
      removeUser: vi.fn(),
      events: {
        addUserLoaded: on('userLoaded'),
        addUserUnloaded: on('userUnloaded'),
        addAccessTokenExpired: on('accessTokenExpired'),
        addSilentRenewError: on('silentRenewError'),
      },
    }
  }),
  WebStorageStateStore: vi.fn(),
}))

const config = { mode: 'oidc' as const, demo_login: false, issuer: 'https://idp.test', client_id: 'prism', scopes: 'openid' }

afterEach(() => window.history.replaceState(null, '', '/'))

describe('oidc', () => {
  it('finishes a sign-in from the redirect and clears the code from the address', async () => {
    const { finishSignIn, accessToken } = await import('./oidc')
    window.history.replaceState(null, '', '/?code=abc&state=xyz#home')
    expect(await finishSignIn(config)).toBe(true)
    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#home')
    expect(accessToken()).toBe('at-1')
  })

  it('does nothing when the address carries no code', async () => {
    const { finishSignIn } = await import('./oidc')
    signinRedirectCallback.mockClear()
    expect(await finishSignIn(config)).toBe(false)
    expect(signinRedirectCallback).not.toHaveBeenCalled()
  })

  it('starts the authorisation code flow at the provider', async () => {
    const { startSignIn } = await import('./oidc')
    await startSignIn(config)
    expect(signinRedirect).toHaveBeenCalled()
  })
})


describe('the session', () => {
  it('keeps the token current when the library renews it, and drops it when it expires', async () => {
    const { finishSignIn, accessToken } = await import('./oidc')
    window.history.replaceState(null, '', '/?code=abc&state=xyz')
    await finishSignIn(config)
    handlers.userLoaded({ access_token: 'at-2', id_token: 'id-2', expired: false })
    expect(accessToken()).toBe('at-2')
    handlers.accessTokenExpired()
    expect(accessToken()).toBeNull()
  })

  it('signs out at the provider, so the next person is not signed in as this one', async () => {
    const { finishSignIn, signOut, accessToken } = await import('./oidc')
    window.history.replaceState(null, '', '/?code=abc&state=xyz')
    await finishSignIn(config)
    await signOut()
    expect(signoutRedirect).toHaveBeenCalledWith(expect.objectContaining({ id_token_hint: 'id-1' }))
    expect(accessToken()).toBeNull()
  })
})
