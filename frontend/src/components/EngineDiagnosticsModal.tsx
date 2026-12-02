import { useState } from 'react'
import { Icon } from './Icon'
import { getHealth } from '../api/client'
import type { Health, Metrics, Stats } from '../api/types'

interface EngineDiagnosticsModalProps {
  isOpen: boolean
  onClose: () => void
  health: Health | null
  metrics: Metrics | null
  stats?: Stats | null
  onActionFeedback: (message: string) => void
}

export function EngineDiagnosticsModal({
  isOpen,
  onClose,
  health,
  metrics,
  stats,
  onActionFeedback,
}: EngineDiagnosticsModalProps) {
  const [pinging, setPinging] = useState(false)

  if (!isOpen) return null

  const isLive = health?.status === 'ready'
  const models = health?.models ?? []
  // Figures from the service only; n/a until it has scored something.
  const p99 = stats && stats.processed > 0 ? stats.latency_ms.p99 : null
  const meanLatency = metrics && metrics.processed > 0 ? metrics.mean_latency_ms : null
  const ms = (value: number | null) => (value === null ? 'n/a' : `${value.toFixed(1)}ms`)

  // Times one real round trip to /health from this browser.
  const handleTestPing = () => {
    setPinging(true)
    const started = performance.now()
    getHealth()
      .then((answer) => {
        const took = performance.now() - started
        onActionFeedback(`/health answered ${answer.status} in ${took.toFixed(0)} ms from this browser`)
      })
      .catch(() => onActionFeedback('/health did not answer'))
      .finally(() => setPinging(false))
  }

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-labelledby="engine-diag-title">
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <header className="modal-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ color: 'var(--green)' }}>
              <Icon name="shield" size={20} />
            </span>
            <h3 id="engine-diag-title">Inference Engine Diagnostics</h3>
          </div>
          <button type="button" className="modal-close-btn" onClick={onClose} aria-label="Close modal">
            <Icon name="x" size={18} />
          </button>
        </header>

        <div className="modal-body">
          {/* Status Banner */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '14px 18px',
              borderRadius: '10px',
              background: isLive ? 'rgba(85, 219, 154, 0.08)' : 'rgba(244, 63, 94, 0.08)',
              border: `1px solid ${isLive ? 'rgba(85, 219, 154, 0.25)' : 'rgba(244, 63, 94, 0.25)'}`,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span className={`status-dot ${isLive ? '' : 'off'}`} />
              <div>
                <strong style={{ display: 'block', fontSize: '13px', color: isLive ? '#bdf1d7' : '#ffd0d8' }}>
                  {isLive ? 'Inference Pipeline Operational' : 'Engine Standby / Offline'}
                </strong>
                <span style={{ fontSize: '11px', color: '#8d8997' }}>
                  {isLive ? <>Scoring at <code>/api/v1/predict</code></> : health?.status === 'no_models' ? 'The service answers but has no models' : 'The service is not answering'}
                </span>
              </div>
            </div>
            <button
              type="button"
              className="secondary-button"
              style={{ padding: '6px 12px', fontSize: '10px' }}
              onClick={handleTestPing}
              disabled={pinging}
            >
              Test Ping
            </button>
          </div>

          {/* Model Roster */}
          <div>
            <span style={{ display: 'block', fontSize: '10px', color: '#767180', textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: '10px' }}>
              Deployed Machine Learning Models
            </span>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {models.map((m) => (
                <div
                  key={m}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '10px 14px',
                    borderRadius: '8px',
                    background: 'rgba(255, 255, 255, 0.025)',
                    border: '1px solid var(--line)',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <span style={{ color: 'var(--violet-bright)' }}>
                      <Icon name="layers" size={16} />
                    </span>
                    <div>
                      <strong style={{ fontSize: '12px', color: '#dedae6', textTransform: 'uppercase' }}>{m}</strong>
                      <span style={{ display: 'block', fontSize: '10px', color: '#787383' }}>
                        {m === 'xgboost'
                          ? 'Gradient Boosted Decision Trees • Tree-SHAP Enabled'
                          : m === 'iforest'
                            ? 'Isolation Forest Anomaly Partitioning'
                            : 'Deep Autoencoder Reconstruction Error'}
                      </span>
                    </div>
                  </div>
                  <span
                    style={{
                      fontFamily: 'DM Mono, monospace',
                      fontSize: '10px',
                      color: 'var(--green)',
                      background: 'rgba(85, 219, 154, 0.1)',
                      padding: '3px 8px',
                      borderRadius: '5px',
                    }}
                  >
                    READY
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Latency against the budget */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '10px' }}>
            <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255, 255, 255, 0.02)', border: '1px solid var(--line)' }}>
              <span style={{ display: 'block', fontSize: '9px', color: '#777281', textTransform: 'uppercase' }}>Mean Latency</span>
              <strong style={{ display: 'block', fontSize: '16px', color: '#FFF', fontFamily: 'DM Mono, monospace', marginTop: '2px' }}>
                {ms(meanLatency)}
              </strong>
            </div>
            <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255, 255, 255, 0.02)', border: '1px solid var(--line)' }}>
              <span style={{ display: 'block', fontSize: '9px', color: '#777281', textTransform: 'uppercase' }}>Service p99</span>
              <strong style={{ display: 'block', fontSize: '16px', color: p99 !== null && p99 > 100 ? 'var(--rose)' : 'var(--green)', fontFamily: 'DM Mono, monospace', marginTop: '2px' }}>
                {ms(p99)}
              </strong>
            </div>
            <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255, 255, 255, 0.02)', border: '1px solid var(--line)' }}>
              <span style={{ display: 'block', fontSize: '9px', color: '#777281', textTransform: 'uppercase' }}>p99 Budget</span>
              <strong style={{ display: 'block', fontSize: '16px', color: 'var(--cyan)', fontFamily: 'DM Mono, monospace', marginTop: '2px' }}>
                100ms
              </strong>
            </div>
          </div>
        </div>

        <footer className="modal-footer">
          <button type="button" className="primary-button compact" onClick={onClose}>
            Close Diagnostics
          </button>
        </footer>
      </div>
    </div>
  )
}
