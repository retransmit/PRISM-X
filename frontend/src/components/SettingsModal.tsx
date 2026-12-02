import { useState } from 'react'
import { Icon } from './Icon'

interface SettingsModalProps {
  isOpen: boolean
  onClose: () => void
  onSave: (message: string) => void
}

export function SettingsModal({ isOpen, onClose, onSave }: SettingsModalProps) {
  const [pollRate, setPollRate] = useState(() => localStorage.getItem('prism_poll_rate') || '2.0')

  if (!isOpen) return null

  const handleSave = () => {
    localStorage.setItem('prism_poll_rate', pollRate)
    onSave('Poll rate saved in this browser')
    onClose()
  }

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-labelledby="settings-title">
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <header className="modal-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ color: 'var(--violet-bright)' }}>
              <Icon name="settings" size={20} />
            </span>
            <h3 id="settings-title">Workspace Settings</h3>
          </div>
          <button type="button" className="modal-close-btn" onClick={onClose} aria-label="Close settings">
            <Icon name="x" size={18} />
          </button>
        </header>

        <div className="modal-body">
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <label style={{ fontSize: '12px', fontWeight: 600, color: '#e0dce9' }}>
              Stream Polling Cadence
            </label>
            <p style={{ margin: 0, fontSize: '11px', color: '#888394' }}>
              Controls how frequently the UI fetches transaction stream updates from FastAPI.
            </p>
            <div style={{ display: 'flex', gap: '8px', marginTop: '4px' }}>
              {[
                { label: '1.0s (Fast)', val: '1.0' },
                { label: '2.0s (Standard)', val: '2.0' },
                { label: '5.0s (Relaxed)', val: '5.0' },
              ].map((opt) => (
                <button
                  key={opt.val}
                  type="button"
                  onClick={() => setPollRate(opt.val)}
                  style={{
                    padding: '8px 12px',
                    borderRadius: '7px',
                    border: '1px solid',
                    borderColor: pollRate === opt.val ? 'var(--violet-bright)' : 'var(--line)',
                    background: pollRate === opt.val ? 'rgba(139, 124, 246, 0.16)' : 'rgba(255, 255, 255, 0.02)',
                    color: pollRate === opt.val ? '#FFF' : '#9f9aa9',
                    cursor: 'pointer',
                    fontSize: '11px',
                    fontWeight: 500,
                  }}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <p style={{ margin: 0, fontSize: '11px', color: '#7c7787', lineHeight: 1.6, borderTop: '1px solid var(--line)', paddingTop: '10px' }}>
            The track (Indian card or ULB) is set where the service runs, with PRISM_TRACK or config.local.yaml,
            not in the browser.
          </p>
        </div>

        <footer className="modal-footer">
          <button
            type="button"
            className="secondary-button"
            onClick={onClose}
          >
            Cancel
          </button>
          <button
            type="button"
            className="primary-button compact"
            onClick={handleSave}
          >
            <Icon name="check" size={14} />
            Save Preferences
          </button>
        </footer>
      </div>
    </div>
  )
}
