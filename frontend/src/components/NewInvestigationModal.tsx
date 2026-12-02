import { useState } from 'react'
import { Icon } from './Icon'
import type { CardSummary } from '../api/types'
import type { Board } from '../boards/board'

interface NewInvestigationModalProps {
  isOpen: boolean
  onClose: () => void
  onNavigateToBoard: (board: Board) => void
  /** Open one card's payments and verdicts on the Customer board. */
  onViewCard: (cardId: string) => void
  /** The cards the audit log has seen most recently, from /stats. */
  cards: CardSummary[]
}

// Cards offered as quick picks: the ones with held payments first.
const QUICK_PICKS = 4

export function NewInvestigationModal({
  isOpen,
  onClose,
  onNavigateToBoard,
  onViewCard,
  cards,
}: NewInvestigationModalProps) {
  const [query, setQuery] = useState('')

  if (!isOpen) return null

  const open = (cardId: string) => {
    onClose()
    onViewCard(cardId)
  }

  const handleSearch = (e?: React.FormEvent) => {
    if (e) e.preventDefault()
    const target = query.trim()
    if (target) open(target)
  }

  const picks = [...cards].sort((a, b) => b.held - a.held).slice(0, QUICK_PICKS)

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-labelledby="inv-modal-title">
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <header className="modal-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ color: 'var(--violet-bright)' }}>
              <Icon name="search" size={20} />
            </span>
            <h3 id="inv-modal-title">Look Up a Card</h3>
          </div>
          <button type="button" className="modal-close-btn" onClick={onClose} aria-label="Close modal">
            <Icon name="x" size={18} />
          </button>
        </header>

        <form onSubmit={handleSearch}>
          <div className="modal-body">
            <p style={{ margin: 0, fontSize: '12px', color: '#9d97a8', lineHeight: 1.6 }}>
              Open a card's payments, alerts and verdicts on the Customer board.
            </p>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              <label htmlFor="inv-query-input" style={{ fontSize: '11px', fontWeight: 600, color: '#ded9e8' }}>
                Card ID
              </label>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  background: 'rgba(0, 0, 0, 0.4)',
                  border: '1px solid var(--line)',
                  borderRadius: '8px',
                  padding: '8px 12px',
                  gap: '8px',
                }}
              >
                <Icon name="search" size={16} style={{ color: '#7b7687' }} />
                <input
                  id="inv-query-input"
                  type="text"
                  placeholder={picks[0]?.card_id ?? "a card id from the audit log"}
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  style={{
                    background: 'transparent',
                    border: 'none',
                    color: '#FFF',
                    fontSize: '13px',
                    width: '100%',
                    outline: 'none',
                    fontFamily: 'inherit',
                  }}
                  autoFocus
                />
              </div>
            </div>

            <div>
              <span style={{ display: 'block', fontSize: '10px', color: '#747080', textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: '8px' }}>
                Recent cards
              </span>
              {picks.length === 0 && (
                <p style={{ margin: 0, fontSize: '11px', color: '#747080' }}>No card has been scored yet.</p>
              )}
              <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                {picks.map((c) => ({
                  val: c.card_id,
                  label: `${c.card_id} (${c.transactions} payments, ${c.held} held)`,
                })).map((s) => (
                  <button
                    key={s.val}
                    type="button"
                    onClick={() => open(s.val)}
                    style={{
                      background: 'rgba(255, 255, 255, 0.03)',
                      border: '1px solid var(--line)',
                      borderRadius: '6px',
                      padding: '6px 10px',
                      color: '#c9c4d4',
                      fontSize: '11px',
                      cursor: 'pointer',
                      textAlign: 'left',
                      transition: 'all 140ms ease',
                    }}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <footer className="modal-footer">
            <button
              type="button"
              className="secondary-button"
              onClick={() => {
                onClose()
                onNavigateToBoard('analyst')
              }}
            >
              Open the Alert Queue
            </button>
            <button
              type="submit"
              className="primary-button compact"
            >
              <Icon name="search" size={14} />
              Open the Card
            </button>
          </footer>
        </form>
      </div>
    </div>
  )
}
