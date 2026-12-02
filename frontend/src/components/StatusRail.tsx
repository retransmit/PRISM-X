import type { Health, Metrics, Stats } from '../api/types'
import type { Board } from '../boards/board'
import type { AuthUser } from '../lib/auth'

interface Props {
  health: Health | null
  metrics: Metrics | null
  stats?: Stats | null
  activeBoard?: Board
  onSelectBoard?: (board: Board) => void
  user?: AuthUser | null
  onLogout?: () => void
}

/** Reads left to right as an instrument strip: liveness, throughput, and auth. */
export function StatusRail({
  health,
  metrics,
  stats = null,
  activeBoard: _activeBoard,
  onSelectBoard,
  user,
  onLogout,
}: Props) {
  const live = health?.status === 'ready'

  return (
    <header className="rail">
      <span className={`rail__stat ${live ? 'rail__stat--live' : 'rail__stat--offline'}`}>
        <span className="risk__marker" data-flagged={!live} aria-hidden="true" />
        {live ? 'Live' : 'No models'}
      </span>
      {health && (
        <span className="rail__stat">
          <span className="eyebrow">models</span>
          <span className="num">{health.models.length}</span>
        </span>
      )}
      {health?.track && (
        <span className="rail__stat">
          <span className="eyebrow">track</span>
          <span>{health.track}</span>
        </span>
      )}
      {metrics && (
        <>
          <span className="rail__stat">
            <span className="eyebrow">scored</span>
            <span className="num">{metrics.processed.toLocaleString('en-GB')}</span>
          </span>
          <span className="rail__stat">
            <span className="eyebrow">flagged</span>
            <span className="num">{metrics.flagged.toLocaleString('en-GB')}</span>
          </span>
          <span className="rail__stat">
            <span className="eyebrow">mean latency</span>
            <span className="num">{metrics.mean_latency_ms.toFixed(1)} ms</span>
          </span>
        </>
      )}
      {stats?.latency_ms && (
        <>
          <span className="rail__stat">
            <span className="eyebrow">flag rate</span>
            <span className="num">{(stats.flag_rate * 100).toFixed(1)}%</span>
          </span>
          <span className="rail__stat">
            <span className="eyebrow">p99 latency</span>
            <span className="num">{stats.latency_ms.p99.toFixed(1)} ms</span>
          </span>
          <span className="rail__stat">
            <span className="eyebrow">decided</span>
            <span className="num">{stats.decided.toLocaleString('en-GB')}</span>
          </span>
          <span className="rail__stat">
            <span className="eyebrow">audit events</span>
            <span className="num">{stats.customer_responses.toLocaleString('en-GB')}</span>
          </span>
        </>
      )}

      {user ? (
        <div className="rail__user-area">
          <div className="rail__user-badge">
            <span style={{ fontSize: '0.8rem' }}>👤</span>
            <span style={{ fontWeight: 500 }}>{user.name.split(' ')[0]}</span>
            <span className="rail__user-role">{user.role}</span>
          </div>
          <button
            type="button"
            className="rail__auth-btn"
            onClick={onLogout}
            title="Log out of workstation"
          >
            Log Out
          </button>
        </div>
      ) : onSelectBoard ? (
        <div className="rail__user-area">
          <button
            type="button"
            className="rail__auth-btn"
            style={{ color: 'var(--spec-cyan)' }}
            onClick={() => onSelectBoard('login')}
          >
            Sign In
          </button>
        </div>
      ) : null}
    </header>
  )
}
