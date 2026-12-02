import { useState, type FormEvent } from 'react'
import type { AuthConfig } from '../api/types'
import { DEMO_USERS, setStoredUser, startDemoSession, type AuthUser, type DemoRole } from '../lib/auth'
import { startSignIn as startBankSignIn } from '../lib/oidc'
import '../styles/login.css'

interface Props {
  /** The signed-in persona and, when the service handed out no verdict
   *  credentials, the reason in its own words. */
  onLogin: (user: AuthUser, notice: string | null) => void
  onGuestAccess: () => void
  /** The service's sign-in settings; with mode oidc the page offers only the bank's sign-in. */
  authConfig?: AuthConfig | null
  startSignIn?: (config: AuthConfig) => Promise<void>
}

export function LoginPage({ onLogin, onGuestAccess, authConfig = null, startSignIn = startBankSignIn }: Props) {
  const [selectedRole, setSelectedRole] = useState<DemoRole>('analyst')
  const [email, setEmail] = useState(DEMO_USERS.analyst.email)
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [rememberMe, setRememberMe] = useState(true)
  const [isSubmitting, setIsSubmitting] = useState(false)

  const handleSelectRole = (role: DemoRole) => {
    setSelectedRole(role)
    setEmail(DEMO_USERS[role].email)
  }

  // A demo persona, not an account: the email and password are not checked. The
  // service decides whether the persona's verdicts can be recorded (api.demo_login).
  const signIn = async (role: DemoRole) => {
    setIsSubmitting(true)
    const user = DEMO_USERS[role]
    const notice = await startDemoSession(role)
    if (rememberMe) setStoredUser(user)
    setIsSubmitting(false)
    onLogin(user, notice)
  }

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    void signIn(selectedRole)
  }

  if (authConfig?.mode === 'oidc') {
    // The bank's own sign-in: no personas, no guest, no password typed here.
    return (
      <div className="login-shell">
        <div className="login-bg-glow" />
        <div className="login-matrix-grid" />
        <div className="login-card">
          <div className="login-brand">
            <div className="login-brand-glyph">
              <span />
            </div>
            <span className="login-brand-name">PRISM</span>
          </div>
          <div className="login-header">
            <h2>Sign In</h2>
            <p>You sign in at your bank's identity provider; Prism never sees your password.</p>
          </div>
          <button type="button" className="login-submit-btn" onClick={() => void startSignIn(authConfig)}>
            <span>Sign in with your bank's account</span>
            <span>&rarr;</span>
          </button>
          <div className="login-footer">
            <span>Prism: explainable real-time card fraud detection</span>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="login-shell">
      <div className="login-bg-glow" />
      <div className="login-matrix-grid" />

      <div className="login-card">
        <div className="login-brand">
          <div className="login-brand-glyph">
            <span />
          </div>
          <span className="login-brand-name">PRISM</span>
          <span className="login-brand-badge">PRISM-X GATEWAY</span>
        </div>

        <div className="login-header">
          <h2>Security & Operations Login</h2>
          <p>Demo login: pick a persona. No email or password is checked.</p>
        </div>

        <div className="login-demo-bar">
          <span className="login-demo-label">Demo personas:</span>
          <div className="login-roles-wrap">
            <button
              type="button"
              className={`login-role-chip ${selectedRole === 'analyst' ? 'active' : ''}`}
              onClick={() => handleSelectRole('analyst')}
              title="Select, or double click to sign in"
              onDoubleClick={() => void signIn('analyst')}
            >
              <span className="role-icon">🔍</span>
              <span>Fraud Analyst</span>
            </button>
            <button
              type="button"
              className={`login-role-chip ${selectedRole === 'admin' ? 'active' : ''}`}
              onClick={() => handleSelectRole('admin')}
              title="Select, or double click to sign in"
              onDoubleClick={() => void signIn('admin')}
            >
              <span className="role-icon">🛡️</span>
              <span>Admin</span>
            </button>
            <button
              type="button"
              className={`login-role-chip ${selectedRole === 'customer' ? 'active' : ''}`}
              onClick={() => handleSelectRole('customer')}
              title="Select, or double click to sign in"
              onDoubleClick={() => void signIn('customer')}
            >
              <span className="role-icon">👤</span>
              <span>Cardholder</span>
            </button>
          </div>
        </div>

        <form className="login-form" onSubmit={handleSubmit}>
          <div className="form-group">
            <label className="form-label" htmlFor="login-email">
              Email
            </label>
            <div className="form-input-wrap">
              <input
                id="login-email"
                type="email"
                className="form-input"
                placeholder="analyst@demo.invalid"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                autoComplete="email"
                readOnly
              />
            </div>
          </div>

          <div className="form-group">
            <div className="form-label-row">
              <label className="form-label" htmlFor="login-password">
                Password
              </label>
              <span className="form-link-btn">Not checked in the demo</span>
            </div>
            <div className="form-input-wrap">
              <input
                id="login-password"
                type={showPassword ? 'text' : 'password'}
                className="form-input"
                placeholder="Any value"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete="off"
              />
              <button
                type="button"
                className="form-input-action"
                onClick={() => setShowPassword(!showPassword)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
              >
                {showPassword ? '👁️' : '🔒'}
              </button>
            </div>
          </div>

          <div className="form-row-between">
            <label className="checkbox-wrap">
              <input
                type="checkbox"
                checked={rememberMe}
                onChange={(e) => setRememberMe(e.target.checked)}
              />
              <span>Remember this persona</span>
            </label>
            <span className="auth-level-tag">Demo mode</span>
          </div>

          <button
            type="submit"
            className="login-submit-btn"
            disabled={isSubmitting}
          >
            {isSubmitting ? (
              <span>Signing in</span>
            ) : (
              <>
                <span>Sign In as {DEMO_USERS[selectedRole].name}</span>
                <span>→</span>
              </>
            )}
          </button>
        </form>

        <div className="login-divider">
          <span>or look around</span>
        </div>

        <button
          type="button"
          className="login-guest-btn"
          onClick={onGuestAccess}
        >
          <span>Continue as Guest (read only)</span>
          <span style={{ opacity: 0.6 }}>→</span>
        </button>

        <div className="login-footer">
          <span>Prism: explainable real-time card fraud detection</span>
          <span>Open source, Apache 2.0</span>
        </div>
      </div>
    </div>
  )
}
