import { Icon, type IconName } from './Icon'
import type { Board } from '../boards/board'
import type { AuthUser } from '../lib/auth'
import type { Health, Stats } from '../api/types'

interface NavEntry {
  id: Board
  label: string
  icon: IconName
}

const NAVIGATION: NavEntry[] = [
  { id: 'home', label: 'Overview', icon: 'grid' },
  { id: 'overall', label: 'Simulator', icon: 'pulse' },
  { id: 'analyst', label: 'Investigations', icon: 'search' },
]

interface FigmaSidebarProps {
  activeBoard: Board
  onSelectBoard: (board: Board) => void
  user: AuthUser | null
  health: Health | null
  stats?: Stats | null
  onOpenSettings: () => void
  onOpenUserProfile: () => void
  onOpenEngineDiagnostics: () => void
}

export function FigmaSidebar({
  activeBoard,
  onSelectBoard,
  user,
  health,
  stats,
  onOpenSettings,
  onOpenUserProfile,
  onOpenEngineDiagnostics,
}: FigmaSidebarProps) {
  const isLive = health?.status === 'ready'
  const modelsCount = health?.models.length ?? 3
  const openCount = stats?.flagged ?? 12

  const isNavActive = (item: NavEntry) => {
    if (item.label === 'Overview') return activeBoard === 'home'
    if (item.label === 'Simulator') return activeBoard === 'overall'
    if (item.label === 'Investigations') return activeBoard === 'analyst'
    return false
  }

  const handleNavClick = (item: NavEntry) => {
    if (item.label === 'Overview') {
      onSelectBoard('home')
    } else if (item.label === 'Simulator') {
      onSelectBoard('overall')
    } else if (item.label === 'Investigations') {
      onSelectBoard('analyst')
    }
  }

  const userInitials = user
    ? user.name
        .split(' ')
        .map((p) => p[0])
        .join('')
        .slice(0, 2)
        .toUpperCase()
    : 'AM'

  return (
    <aside className="sidebar" aria-label="Main sidebar">
      <button
        type="button"
        className="brand"
        onClick={() => onSelectBoard('home')}
        aria-label="PRISM Home"
      >
        <span className="brand-mark" aria-hidden="true">
          <span />
        </span>
        <span>PRISM<span style={{ color: 'var(--cyan)' }}>-X</span></span>
      </button>

      <nav className="primary-nav" aria-label="Primary navigation">
        <p className="nav-label">Workspace</p>
        {NAVIGATION.map((item) => {
          const active = isNavActive(item)
          return (
            <button
              type="button"
              className={`nav-item ${active ? 'active' : ''}`}
              key={item.label}
              onClick={() => handleNavClick(item)}
            >
              <Icon name={item.icon} size={17} />
              <span>{item.label}</span>
              {item.label === 'Investigations' && (
                <span className="nav-count">{openCount > 0 ? openCount : 12}</span>
              )}
            </button>
          )
        })}
      </nav>

      <div className="sidebar-bottom">
        <div
          className="engine-card"
          onClick={onOpenEngineDiagnostics}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && onOpenEngineDiagnostics()}
          aria-label="Inference engine diagnostics"
          title="Click to view inference engine diagnostics"
        >
          <div className="engine-orbit">
            <Icon name="shield" size={19} />
          </div>
          <p>Inference engine</p>
          <strong>
            <span className={`status-dot ${isLive ? '' : 'off'}`} />
            {isLive ? 'Fully operational' : 'Engine standby'}
          </strong>
          <small>{modelsCount} models running</small>
        </div>

        <button
          type="button"
          className="nav-item"
          onClick={onOpenSettings}
          title="Open workspace settings"
        >
          <Icon name="settings" size={17} />
          <span>Settings</span>
        </button>

        <div className="user-card">
          <div className="avatar">{userInitials}</div>
          <div
            onClick={onOpenUserProfile}
            style={{ cursor: 'pointer' }}
            title="Open operator profile"
          >
            <strong>{user?.name ?? 'Not signed in'}</strong>
            <span>{user?.title ?? 'Sign in from the login page'}</span>
          </div>
          <button
            type="button"
            className="user-card-menu-btn"
            aria-label="Open user menu"
            onClick={onOpenUserProfile}
            title="Switch operator persona or sign out"
          >
            •••
          </button>
        </div>
      </div>
    </aside>
  )
}
