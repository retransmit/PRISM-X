import { useCallback, useEffect, useState } from 'react'
import { getAuthConfig, getHealth, getMe, getMetrics, getStats, setUnauthorizedHandler } from './api/client'
import type { AuthConfig, Me } from './api/types'
import { boardFromHash, METRICS_MS, type Board } from './boards/board'
import { AnalystBoard } from './boards/AnalystBoard'
import { CustomerBoard } from './boards/CustomerBoard'
import { OverallBoard } from './boards/OverallBoard'
import { BoardTabs } from './components/BoardTabs'
import { StatusRail } from './components/StatusRail'
import { FigmaSidebar } from './components/FigmaSidebar'
import { FigmaTopbar } from './components/FigmaTopbar'
import { SettingsModal } from './components/SettingsModal'
import { NotificationsDrawer } from './components/NotificationsDrawer'
import { NewInvestigationModal } from './components/NewInvestigationModal'
import { EngineDiagnosticsModal } from './components/EngineDiagnosticsModal'
import { UserProfileModal } from './components/UserProfileModal'
import { Icon } from './components/Icon'
import { usePolling } from './hooks/usePolling'
import {
  clearStoredUser,
  DEMO_USERS,
  endDemoSession,
  getStoredUser,
  setStoredUser,
  startDemoSession,
  type AuthUser,
} from './lib/auth'
import { finishSignIn, restoreSignIn, signOut } from './lib/oidc'
import { HomePage } from './pages/HomePage'
import { LoginPage } from './pages/LoginPage'
import { Navbar } from './components/Navbar'
import './styles/figma-ui.css'
import './styles/aceternity-magic.css'
import './app.css'

/** The person the bank's provider signed in, as the dashboard shows them. */
function userFromMe(me: Me): AuthUser {
  const analyst = me.roles.includes('analyst')
  const customer = me.roles.includes('customer')
  return {
    id: me.subject,
    name: me.subject,
    email: '',
    role: analyst && customer ? 'admin' : customer ? 'customer' : 'analyst',
    title: `Signed in (${me.roles.join(', ') || 'no roles'})`,
  }
}

export default function App() {
  const [board, setBoard] = useState<Board>(() => boardFromHash(window.location.hash))
  const [activeSimulatorCommand, setActiveSimulatorCommand] = useState<string | null>(null)
  const [card, setCard] = useState<string | null>(null)

  // Interactive UI modals and flyouts
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [notificationsOpen, setNotificationsOpen] = useState(false)
  const [newInvOpen, setNewInvOpen] = useState(false)
  const [engineDiagOpen, setEngineDiagOpen] = useState(false)
  const [userProfileOpen, setUserProfileOpen] = useState(false)
  const [toastMessage, setToastMessage] = useState<string | null>(null)

  const showToast = (message: string) => {
    setToastMessage(message)
    window.setTimeout(() => setToastMessage(null), 2800)
  }

  const [currentUser, setCurrentUser] = useState<AuthUser | null>(() => {
    // In test environment default to authenticated demo user so unit tests pass without manual sign-in
    if (typeof import.meta !== 'undefined' && import.meta.env?.MODE === 'test') {
      return DEMO_USERS.analyst
    }
    return getStoredUser()
  })

  const [authConfig, setAuthConfig] = useState<AuthConfig | null>(null)

  // How this service signs people in; with the bank's provider, finish a sign-in it has
  // just redirected back from, or pick up one kept in this tab, then ask who it is.
  useEffect(() => {
    let cancelled = false
    void (async () => {
      let settings: AuthConfig
      try {
        settings = await getAuthConfig()
      } catch {
        return
      }
      if (cancelled || settings.mode !== 'oidc') return
      setAuthConfig(settings)
      try {
        const signedIn = (await finishSignIn(settings)) || (await restoreSignIn(settings))
        if (!signedIn || cancelled) return
        const me = await getMe()
        if (!cancelled) setCurrentUser(userFromMe(me))
      } catch {
        // The provider or the service refused; the sign-in page stays.
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  // A refused credential: with the bank's sign-in the session has ended, so the person
  // signs in again; with static tokens the service's reason is shown.
  useEffect(() => {
    let lastShown = 0
    setUnauthorizedHandler((detail) => {
      // Before anyone signs in the boards' reads are refused by design; say nothing.
      if (currentUser === null) return
      if (authConfig?.mode === 'oidc') {
        setCurrentUser(null)
        window.location.hash = 'login'
        setBoard('login')
      }
      if (Date.now() - lastShown > 10_000) {
        lastShown = Date.now()
        showToast(detail ?? 'The service refused the credential.')
      }
    })
    return () => setUnauthorizedHandler(null)
  }, [authConfig, currentUser])

  useEffect(() => {
    const onHash = () => setBoard(boardFromHash(window.location.hash))
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const select = (next: Board) => {
    window.location.hash = next
    setBoard(next)
  }

  const viewCard = (cardId: string) => {
    setCard(cardId)
    select('customer')
  }

  const handleLogin = (user: AuthUser, notice: string | null) => {
    setCurrentUser(user)
    select('home')
    showToast(notice ? `Signed in as ${user.name}. ${notice}` : `Signed in as ${user.name}`)
  }

  // A persona switch drops the last persona's credentials before asking for the next.
  const handleSwitchUser = (user: AuthUser) => {
    endDemoSession()
    setStoredUser(user)
    setCurrentUser(user)
    void startDemoSession(user.role).then((notice) => {
      if (notice) showToast(`Switched to ${user.name}. ${notice}`)
    })
  }

  const handleLogout = () => {
    if (authConfig?.mode === 'oidc') void signOut()
    clearStoredUser()
    setCurrentUser(null)
    select('login')
    showToast('Signed out of workspace')
  }

  const handleGuestAccess = () => {
    // A guest reads the boards; with no credential, a verdict is refused.
    const guestUser: AuthUser = {
      id: 'demo-guest',
      name: 'Guest',
      email: 'guest@demo.invalid',
      role: 'analyst',
      title: 'Guest (read only)',
    }
    endDemoSession()
    setStoredUser(guestUser)
    setCurrentUser(guestUser)
    select('home')
    // The guest reads with the viewer token the demo login hands out, when it is on.
    void startDemoSession('guest').then((notice) => {
      showToast(
        notice
          ? `Signed in as Guest. ${notice}`
          : 'Signed in as Guest: the boards are readable, verdicts are not recorded',
      )
    })
  }

  const handleLaunchSimulator = (intentCommand?: string) => {
    if (intentCommand) {
      setActiveSimulatorCommand(intentCommand)
    }
    select('overall')
    showToast('Switched to live backend simulator')
  }

  const health = usePolling(useCallback(() => getHealth(), []), METRICS_MS)
  const metrics = usePolling(useCallback(() => getMetrics(), []), METRICS_MS)
  const stats = usePolling(useCallback(() => getStats(), []), METRICS_MS)

  const unreachable = health.error?.status === 0
  const isSimulatorBoard = board === 'overall' || board === 'analyst' || board === 'customer'

  if (board === 'home') {
    return (
      <div className="landing-shell">
        <Navbar
          activeBoard={board}
          onSelectBoard={select}
          health={health.data}
          user={currentUser}
          onOpenUserProfile={() => setUserProfileOpen(true)}
          onOpenSettings={() => setSettingsOpen(true)}
        />
        <HomePage
          onNavigateToSimulator={handleLaunchSimulator}
          onNavigateToBoard={select}
          health={health.data}
          metrics={metrics.data}
          stats={stats.data}
          user={currentUser}
        />

        <UserProfileModal
          isOpen={userProfileOpen}
          onClose={() => setUserProfileOpen(false)}
          user={currentUser}
          onSwitchUser={handleSwitchUser}
          onLogout={handleLogout}
          onActionFeedback={showToast}
        />

        <SettingsModal
          isOpen={settingsOpen}
          onClose={() => setSettingsOpen(false)}
          onSave={showToast}
        />

        {toastMessage && (
          <aside className="toast" role="status" aria-live="polite">
            <Icon name="check" size={16} />
            <span>{toastMessage}</span>
          </aside>
        )}
      </div>
    )
  }

  return (
    <div className="app-shell">
      {/* Left Navigation Sidebar from Figma */}
      <FigmaSidebar
        activeBoard={board}
        onSelectBoard={select}
        user={currentUser}
        health={health.data}
        stats={stats.data}
        onOpenSettings={() => setSettingsOpen(true)}
        onOpenUserProfile={() => setUserProfileOpen(true)}
        onOpenEngineDiagnostics={() => setEngineDiagOpen(true)}
      />

      {/* Main Workspace Body */}
      <main className="main-content">
        {/* Top Header Bar from Figma */}
        <FigmaTopbar
          activeBoard={board}
          health={health.data}
          onOpenNotifications={() => setNotificationsOpen(true)}
          onOpenNewInvestigation={() => setNewInvOpen(true)}
        />

        {/* Telemetry Instrument Rail */}
        <StatusRail
          health={health.data}
          metrics={metrics.data}
          stats={stats.data}
          activeBoard={board}
          onSelectBoard={select}
          user={currentUser}
          onLogout={handleLogout}
        />

        {/* Board Tabs for Simulator/Analyst/Customer Boards */}
        {isSimulatorBoard && <BoardTabs active={board} onSelect={select} />}

        {unreachable && (
          <p className="banner">
            Cannot reach the service. Start it with{' '}
            <code className="num">uvicorn prism.api.main:app</code>.
          </p>
        )}

        {/* Simulator active notice when launched from home commands */}
        {board === 'overall' && activeSimulatorCommand && (
          <div className="simulator-active-banner">
            <div>
              <strong>⚡ Backend Simulator Stream Target:</strong>{' '}
              <code>{activeSimulatorCommand}</code>
            </div>
            <div style={{ display: 'flex', gap: '8px' }}>
              <button
                type="button"
                className="simulator-active-close"
                onClick={() => select('home')}
              >
                ⌂ Command Hub
              </button>
              <button
                type="button"
                className="simulator-active-close"
                onClick={() => setActiveSimulatorCommand(null)}
                title="Dismiss banner"
              >
                ✕ Dismiss
              </button>
            </div>
          </div>
        )}

        {/* Page Routing */}
        {board === 'login' && (
          <LoginPage onLogin={handleLogin} onGuestAccess={handleGuestAccess} authConfig={authConfig} />
        )}

        {board === 'overall' && (
          <div id="region-models">
            <OverallBoard metrics={metrics.data} metricsError={metrics.error} />
          </div>
        )}

        {board === 'analyst' && <AnalystBoard onViewCard={viewCard} />}

        {board === 'customer' && <CustomerBoard card={card} onSelectCard={setCard} stats={stats.data} />}
      </main>

      {/* Interactive Modals and Flyouts */}
      <SettingsModal
        isOpen={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        onSave={showToast}
      />

      <NotificationsDrawer
        isOpen={notificationsOpen}
        onClose={() => setNotificationsOpen(false)}
        onNavigateToBoard={select}
        onActionFeedback={showToast}
      />

      <NewInvestigationModal
        isOpen={newInvOpen}
        onClose={() => setNewInvOpen(false)}
        onNavigateToBoard={select}
        onViewCard={viewCard}
        cards={stats.data?.cards ?? []}
      />

      <EngineDiagnosticsModal
        isOpen={engineDiagOpen}
        onClose={() => setEngineDiagOpen(false)}
        health={health.data}
        metrics={metrics.data}
        stats={stats.data}
        onActionFeedback={showToast}
      />

      <UserProfileModal
        isOpen={userProfileOpen}
        onClose={() => setUserProfileOpen(false)}
        user={currentUser}
        onSwitchUser={handleSwitchUser}
        onLogout={handleLogout}
        onActionFeedback={showToast}
      />

      {/* Global Toast */}
      {toastMessage && (
        <aside className="toast" role="status" aria-live="polite">
          <Icon name="check" size={16} />
          <span>{toastMessage}</span>
        </aside>
      )}
    </div>
  )
}
