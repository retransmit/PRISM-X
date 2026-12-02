import { useEffect, useState } from 'react'
import { Icon } from './Icon'
import { ApiError, getTransactions } from '../api/client'
import type { TransactionRecord } from '../api/types'
import type { Board } from '../boards/board'

interface NotificationItem {
  id: string
  title: string
  description: string
  time: string
  severity: 'high' | 'medium' | 'info'
  targetBoard?: Board
}

// The newest alerts the service has flagged; the drawer reads them each time it opens.
const ALERT_ROWS = 10

function fromAlert(row: TransactionRecord): NotificationItem {
  const amount = row.currency ? `${row.amount.toLocaleString()} ${row.currency}` : row.amount.toLocaleString()
  const card = row.card_id ? `Card ${row.card_id}` : 'A payment'
  const verdict = row.decisions?.analyst ? ` Analyst verdict: ${row.decisions.analyst.verdict}.` : ' No verdict yet.'
  return {
    id: row.transaction_id,
    title: `Alert on ${row.transaction_id}`,
    description: `${card}, ${amount}: risk score ${(row.risk_score * 100).toFixed(0)}% from ${row.primary_model}.${verdict}`,
    time: new Date(row.received_at).toLocaleTimeString(),
    severity: row.risk_score >= 0.9 ? 'high' : 'medium',
    targetBoard: 'analyst',
  }
}

interface NotificationsDrawerProps {
  isOpen: boolean
  onClose: () => void
  onNavigateToBoard: (board: Board) => void
  onActionFeedback: (message: string) => void
}

export function NotificationsDrawer({
  isOpen,
  onClose,
  onNavigateToBoard,
  onActionFeedback,
}: NotificationsDrawerProps) {
  const [alerts, setAlerts] = useState<NotificationItem[]>([])
  const [read, setRead] = useState<ReadonlySet<string>>(new Set())
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!isOpen) return
    let cancelled = false
    getTransactions(ALERT_ROWS, { flagged: true })
      .then((rows) => {
        if (cancelled) return
        setAlerts(rows.map(fromAlert))
        setError(null)
      })
      .catch((err: unknown) => {
        if (cancelled) return
        setError(err instanceof ApiError ? err.detail ?? err.message : 'The alerts could not be loaded.')
      })
    return () => {
      cancelled = true
    }
  }, [isOpen])

  if (!isOpen) return null

  const items = alerts.filter((item) => !read.has(item.id))

  const handleClearAll = () => {
    setRead(new Set([...read, ...items.map((item) => item.id)]))
    onActionFeedback('Alerts marked as read in this browser')
  }

  const handleInspect = (item: NotificationItem) => {
    onClose()
    if (item.targetBoard) {
      onNavigateToBoard(item.targetBoard)
      onActionFeedback(`Opened the ${item.targetBoard} board for ${item.id}`)
    }
  }

  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="drawer-panel" role="dialog" aria-modal="true" aria-labelledby="notif-title">
        <header className="drawer-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ color: 'var(--rose)' }}>
              <Icon name="bell" size={18} />
            </span>
            <h3 id="notif-title">Latest Alerts</h3>
            {items.length > 0 && (
              <span
                style={{
                  background: 'rgba(244, 63, 94, 0.16)',
                  color: 'var(--rose)',
                  fontSize: '10px',
                  fontFamily: 'DM Mono, monospace',
                  padding: '2px 7px',
                  borderRadius: '10px',
                  fontWeight: 600,
                }}
              >
                {items.length}
              </span>
            )}
          </div>
          <button type="button" className="modal-close-btn" onClick={onClose} aria-label="Close notifications">
            <Icon name="x" size={18} />
          </button>
        </header>

        <div className="drawer-body">
          {error ? (
            <p role="alert" style={{ margin: 0, fontSize: '12px', color: 'var(--rose)' }}>{error}</p>
          ) : items.length === 0 ? (
            <div style={{ textAlign: 'center', padding: '40px 10px', color: '#797584' }}>
              <Icon name="check" size={32} style={{ margin: '0 auto 12px', color: 'var(--green)' }} />
              <p style={{ margin: 0, fontSize: '13px', fontWeight: 600, color: '#e0dce8' }}>
                No unread alerts
              </p>
              <small style={{ fontSize: '11px', color: '#797584' }}>
                The newest {ALERT_ROWS} payments the service flagged appear here.
              </small>
            </div>
          ) : (
            items.map((item) => (
              <div
                key={item.id}
                style={{
                  background: 'rgba(255, 255, 255, 0.025)',
                  border: '1px solid',
                  borderColor:
                    item.severity === 'high'
                      ? 'rgba(244, 63, 94, 0.25)'
                      : item.severity === 'medium'
                        ? 'rgba(227, 189, 115, 0.25)'
                        : 'rgba(255, 255, 255, 0.06)',
                  borderRadius: '10px',
                  padding: '14px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '8px',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <span
                      style={{
                        width: '7px',
                        height: '7px',
                        borderRadius: '50%',
                        background:
                          item.severity === 'high'
                            ? 'var(--rose)'
                            : item.severity === 'medium'
                              ? 'var(--gold)'
                              : 'var(--cyan)',
                      }}
                    />
                    <strong style={{ fontSize: '12px', color: '#e7e3f0' }}>{item.title}</strong>
                  </div>
                  <span style={{ fontSize: '10px', color: '#6d6878', fontFamily: 'DM Mono, monospace' }}>
                    {item.time}
                  </span>
                </div>

                <p style={{ margin: 0, fontSize: '11px', color: '#9791a2', lineHeight: 1.5 }}>
                  {item.description}
                </p>

                <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '4px' }}>
                  <button
                    type="button"
                    className="secondary-button"
                    style={{ padding: '6px 12px', fontSize: '10px' }}
                    onClick={() => handleInspect(item)}
                  >
                    <span>Inspect</span>
                    <Icon name="arrow" size={12} />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>

        {items.length > 0 && (
          <footer className="modal-footer" style={{ justifyContent: 'space-between' }}>
            <button
              type="button"
              className="text-button"
              onClick={handleClearAll}
              style={{ fontSize: '11px', color: '#928c9e' }}
            >
              Mark all as read
            </button>
            <button
              type="button"
              className="primary-button compact"
              onClick={() => {
                onClose()
                onNavigateToBoard('analyst')
              }}
            >
              Open the Analyst Board
            </button>
          </footer>
        )}
      </aside>
    </>
  )
}
