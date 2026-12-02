import { Icon } from './Icon'
import type { Board } from '../boards/board'
import type { Health } from '../api/types'

interface FigmaTopbarProps {
  activeBoard: Board
  health: Health | null
  onOpenNotifications: () => void
  onOpenNewInvestigation: () => void
}

const BOARD_TITLES: Record<Board, string> = {
  home: 'Overview',
  overall: 'Live Simulator',
  analyst: 'Investigations',
  customer: 'Investigations',
  login: 'Sign In',
}

export function FigmaTopbar({
  activeBoard,
  health,
  onOpenNotifications,
  onOpenNewInvestigation,
}: FigmaTopbarProps) {
  const isLive = health?.status === 'ready'
  const title = BOARD_TITLES[activeBoard] ?? 'Workspace'

  return (
    <header className="topbar">
      <div>
        <p className="eyebrow">Intelligence workspace</p>
        <h1>{title}</h1>
      </div>

      <div className="topbar-actions">
        <div className="system-live">
          <span className={`status-dot ${isLive ? '' : 'off'}`} />
          <span>{isLive ? 'System live' : 'Offline'}</span>
        </div>

        <button
          type="button"
          className="icon-button"
          aria-label="Notifications"
          onClick={onOpenNotifications}
          title="Open live intelligence alerts"
        >
          <Icon name="bell" size={17} />
          <span className="notification-dot" />
        </button>

        <button
          type="button"
          className="primary-button compact"
          onClick={onOpenNewInvestigation}
          title="Start new investigation case"
        >
          <Icon name="search" size={15} />
          <span>New investigation</span>
        </button>
      </div>
    </header>
  )
}
