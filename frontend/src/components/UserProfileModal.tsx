import { Icon } from './Icon'
import { DEMO_USERS, type AuthUser, type DemoRole } from '../lib/auth'

interface UserProfileModalProps {
  isOpen: boolean
  onClose: () => void
  user: AuthUser | null
  onSwitchUser: (user: AuthUser) => void
  onLogout: () => void
  onActionFeedback: (message: string) => void
}

export function UserProfileModal({
  isOpen,
  onClose,
  user,
  onSwitchUser,
  onLogout,
  onActionFeedback,
}: UserProfileModalProps) {
  if (!isOpen) return null

  const handleSelectDemo = (role: DemoRole) => {
    const targetUser = DEMO_USERS[role]
    if (targetUser) {
      onSwitchUser(targetUser)
      onActionFeedback(`Switched persona to ${targetUser.name} (${targetUser.title})`)
      onClose()
    }
  }

  const handleSignOut = () => {
    onLogout()
    onClose()
  }

  const initials = user
    ? user.name
        .split(' ')
        .map((p) => p[0])
        .join('')
        .slice(0, 2)
        .toUpperCase()
    : '?'

  return (
    <div className="modal-backdrop" onClick={onClose} role="presentation">
      <div
        className="modal-panel"
        style={{ maxWidth: '420px' }}
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="user-modal-title"
      >
        <header className="modal-header">
          <div>
            <span className="eyebrow">Workstation Session</span>
            <h3 id="user-modal-title" style={{ margin: '4px 0 0', color: '#FFF', fontSize: '18px' }}>
              Operator Profile
            </h3>
          </div>
          <button
            type="button"
            className="icon-button"
            onClick={onClose}
            aria-label="Close dialog"
          >
            ✕
          </button>
        </header>

        <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          {/* Active User Card */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '14px',
              padding: '16px',
              borderRadius: '12px',
              background: 'rgba(255, 255, 255, 0.03)',
              border: '1px solid var(--line)',
            }}
          >
            <div className="avatar" style={{ width: '44px', height: '44px', fontSize: '15px' }}>
              {initials}
            </div>
            <div>
              <strong style={{ display: 'block', fontSize: '15px', color: '#FFF' }}>
                {user?.name ?? 'Not signed in'}
              </strong>
              <span style={{ fontSize: '11px', color: 'var(--violet-bright)' }}>
                {user?.title ?? 'Sign in from the login page'}
              </span>
              <span style={{ display: 'block', fontSize: '10px', color: '#7e788b', marginTop: '2px' }}>
                {user?.email ?? ''}
              </span>
            </div>
          </div>

          {/* Persona Switcher */}
          <div>
            <span style={{ display: 'block', fontSize: '10px', color: '#767180', textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: '8px' }}>
              Switch Demo Operator
            </span>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {[
                { role: 'analyst' as const, icon: 'search' as const },
                { role: 'admin' as const, icon: 'shield' as const },
                { role: 'customer' as const, icon: 'user' as const },
              ].map(({ role, icon }) => ({ role, icon, name: DEMO_USERS[role].name, title: DEMO_USERS[role].title })).map((p) => (
                <button
                  key={p.role}
                  type="button"
                  onClick={() => handleSelectDemo(p.role)}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '10px 14px',
                    borderRadius: '8px',
                    background: user?.role === p.role ? 'rgba(255, 255, 255, 0.08)' : 'rgba(255, 255, 255, 0.02)',
                    border: '1px solid',
                    borderColor: user?.role === p.role ? 'var(--violet-bright)' : 'var(--line)',
                    color: '#ded9e8',
                    cursor: 'pointer',
                    textAlign: 'left',
                    transition: 'all 150ms ease',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <Icon name={p.icon} size={15} />
                    <div>
                      <div style={{ fontSize: '12px', fontWeight: 600, color: '#FFF' }}>{p.name}</div>
                      <div style={{ fontSize: '10px', color: '#888296' }}>{p.title}</div>
                    </div>
                  </div>
                  {user?.role === p.role && (
                    <span style={{ fontSize: '10px', color: 'var(--cyan)', fontWeight: 600 }}>Active</span>
                  )}
                </button>
              ))}
            </div>
          </div>

          {/* Action buttons */}
          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px', marginTop: '4px' }}>
            <button
              type="button"
              className="secondary-button"
              onClick={handleSignOut}
              style={{ color: 'var(--rose)', borderColor: 'rgba(244, 63, 94, 0.3)' }}
            >
              Sign out
            </button>
            <button
              type="button"
              className="primary-button compact"
              onClick={onClose}
            >
              Done
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
