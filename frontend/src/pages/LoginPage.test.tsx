import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { clearStoredUser } from '../lib/auth'
import { LoginPage } from './LoginPage'

function stubDemoSession(ok: boolean) {
  vi.stubGlobal('fetch', vi.fn(() =>
    Promise.resolve(
      ok
        ? { ok: true, status: 200, json: async () => ({ role: 'analyst', credentials: { analyst: 'issued-token' } }) }
        : { ok: false, status: 404, json: async () => ({ detail: 'Demo login is off on this service (api.demo_login).' }) },
    ),
  ))
}

beforeEach(() => window.localStorage.clear())
afterEach(() => vi.unstubAllGlobals())

describe('LoginPage', () => {
  it('offers the three demo personas and says nothing is checked', () => {
    render(<LoginPage onLogin={() => {}} onGuestAccess={() => {}} />)

    expect(screen.getByRole('heading', { name: /Security & Operations Login/i })).toBeInTheDocument()
    expect(screen.getByText('Fraud Analyst')).toBeInTheDocument()
    expect(screen.getByText('Admin')).toBeInTheDocument()
    expect(screen.getByText('Cardholder')).toBeInTheDocument()
    expect(screen.getByText(/No email or password is checked/i)).toBeInTheDocument()
    expect(screen.getByLabelText(/Email/i)).toHaveValue('analyst@demo.invalid')
    expect(screen.getByLabelText('Password')).toHaveValue('')
  })

  it('switches persona when a chip is clicked', async () => {
    render(<LoginPage onLogin={() => {}} onGuestAccess={() => {}} />)

    await userEvent.click(screen.getByText('Cardholder'))
    expect(screen.getByLabelText(/Email/i)).toHaveValue('cardholder@demo.invalid')
    expect(screen.getByRole('button', { name: /Sign In as Demo Cardholder/i })).toBeInTheDocument()
  })

  it('stores the credentials the service hands out, and signing out removes them', async () => {
    stubDemoSession(true)
    const onLogin = vi.fn()
    render(<LoginPage onLogin={onLogin} onGuestAccess={() => {}} />)

    await userEvent.click(screen.getByRole('button', { name: /Sign In as Demo Analyst/i }))

    await waitFor(() => expect(onLogin).toHaveBeenCalledWith(expect.objectContaining({ role: 'analyst' }), null))
    expect(window.localStorage.getItem('prism.credential.analyst')).toBe('issued-token')
    clearStoredUser()
    expect(window.localStorage.getItem('prism.credential.analyst')).toBeNull()
  })

  it('signs in without credentials when the service has no demo login, and says why', async () => {
    stubDemoSession(false)
    const onLogin = vi.fn()
    render(<LoginPage onLogin={onLogin} onGuestAccess={() => {}} />)

    await userEvent.click(screen.getByRole('button', { name: /Sign In as Demo Analyst/i }))

    await waitFor(() =>
      expect(onLogin).toHaveBeenCalledWith(expect.objectContaining({ role: 'analyst' }), expect.stringContaining('api.demo_login')),
    )
    expect(window.localStorage.getItem('prism.credential.analyst')).toBeNull()
  })

  it('leaves a credential set by hand alone on sign out', async () => {
    window.localStorage.setItem('prism.credential.customer', 'set-by-hand')
    stubDemoSession(true)
    render(<LoginPage onLogin={() => {}} onGuestAccess={() => {}} />)

    await userEvent.click(screen.getByRole('button', { name: /Sign In as Demo Analyst/i }))
    await waitFor(() => expect(window.localStorage.getItem('prism.credential.analyst')).toBe('issued-token'))
    clearStoredUser()
    expect(window.localStorage.getItem('prism.credential.customer')).toBe('set-by-hand')
  })

  it('offers read-only guest access', async () => {
    const onGuestAccess = vi.fn()
    render(<LoginPage onLogin={() => {}} onGuestAccess={onGuestAccess} />)

    await userEvent.click(screen.getByRole('button', { name: /Continue as Guest/i }))
    expect(onGuestAccess).toHaveBeenCalled()
  })
})

describe('LoginPage with the bank sign-in', () => {
  it('shows only the bank sign-in button and starts the sign-in', async () => {
    const start = vi.fn(async () => undefined)
    const config = { mode: 'oidc' as const, demo_login: false, issuer: 'https://idp.test', client_id: 'prism', scopes: 'openid' }
    render(<LoginPage onLogin={() => {}} onGuestAccess={() => {}} authConfig={config} startSignIn={start} />)
    expect(screen.queryByText('Fraud Analyst')).not.toBeInTheDocument()
    expect(screen.queryByText(/Continue as Guest/i)).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /Sign in with your bank's account/i }))
    expect(start).toHaveBeenCalledWith(config)
  })
})
