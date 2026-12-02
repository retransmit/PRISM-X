import React, { useState } from 'react'
import {
  ArrowRight,
  Shield,
  Zap,
  Layers,
  Cpu,
  Sparkles,
  BarChart3,
  ChevronRight,
  Database,
  Terminal,
  Activity,
  FileText,
  Search,
  Lock,
  Users,
} from 'lucide-react'
import type { Health, Metrics, Stats } from '../api/types'
import type { Board } from '../boards/board'
import type { AuthUser } from '../lib/auth'
import { Boxes } from '../components/ui/background-boxes'
import { GlowingEffect } from '../components/ui/glowing-effect'
import '../styles/aceternity-magic.css'

interface Props {
  onNavigateToSimulator?: (intentCommand?: string) => void
  onNavigateToBoard: (board: Board) => void
  health?: Health | null
  metrics?: Metrics | null
  stats?: Stats | null
  user?: AuthUser | null
}

const SOURCE_URL = 'https://github.com/retransmit/PRISM-X'

interface ExamplePayment {
  id: string
  label: string
  amount: string
  place: string
  riskScore: number
  status: 'flagged' | 'approved'
  channel: string
  features: { name: string; shap: number }[]
}

// Illustrative payments for the preview, shaped like the Indian track's alerts. They
// are not scored rows: the boards show what the service actually scored.
const EXAMPLE_PAYMENTS: ExamplePayment[] = [
  {
    id: 'example-1',
    label: 'Online purchase, new merchant category',
    amount: '₹48,200',
    place: 'Card not present',
    riskScore: 0.93,
    status: 'flagged',
    channel: 'CNP_WEB',
    features: [
      { name: 'merchant categories used in the last 30 minutes', shap: 2.9 },
      { name: 'amount as a share of the limit', shap: 2.1 },
      { name: 'first card-not-present payment on this card in 30 days', shap: 1.4 },
      { name: 'hour of day', shap: -0.6 },
    ],
  },
  {
    id: 'example-2',
    label: 'Burst of payments on one card',
    amount: '₹9,750',
    place: 'Card not present',
    riskScore: 0.81,
    status: 'flagged',
    channel: 'CNP_MOBILE',
    features: [
      { name: 'transactions on this card in the last hour', shap: 2.4 },
      { name: 'seconds since the card\'s previous transaction', shap: 1.8 },
      { name: 'distance between the IP address and home, in km', shap: 1.1 },
      { name: 'CVV match', shap: -0.7 },
    ],
  },
  {
    id: 'example-3',
    label: 'Grocery payment at a usual store',
    amount: '₹1,240',
    place: 'Card present',
    riskScore: 0.02,
    status: 'approved',
    channel: 'CP_POS_CHIP',
    features: [
      { name: 'amount as a share of the limit', shap: -2.2 },
      { name: 'transactions on this card in the last day', shap: -1.5 },
      { name: 'entry mode', shap: -1.1 },
      { name: 'share of the limit in use', shap: -0.4 },
    ],
  },
]

const TICKER_ITEMS = [
  'PR-AUC, never accuracy',
  'SHAP after the answer',
  'XGBoost, autoencoder, isolation forest',
  'Thresholds tuned on validation',
  'Latency judged at p99',
  'Retrains on delayed labels',
  'Champion and challenger on a paired interval',
  'Drift by population stability',
  'One answer per transaction id',
  'Append-only verdicts',
]

const MORE_FEATURES = [
  {
    icon: <Activity size={18} />,
    title: 'Card velocity features',
    desc: 'Payments in the last hour and day, merchant categories in the last 30 minutes, first card-not-present payment in 30 days: computed at serving time from the card\'s own history in the audit log.',
  },
  {
    icon: <FileText size={18} />,
    title: 'Reason codes',
    desc: 'Every explanation groups its drivers into reason codes an analyst can file and search by.',
  },
  {
    icon: <Search size={18} />,
    title: 'Nearest training cases',
    desc: 'An alert says how many of its 50 nearest training cases were fraud, so a score comes with precedent.',
  },
  {
    icon: <Users size={18} />,
    title: 'Analyst and cardholder verdicts',
    desc: 'The Analyst board and the Customer board each record a verdict under their own credential; the record is append-only.',
  },
  {
    icon: <Database size={18} />,
    title: 'Delayed labels',
    desc: 'Chargebacks, investigator verdicts and clean maturities arrive through a label feed with its own credential, when the bank learns them.',
  },
  {
    icon: <Cpu size={18} />,
    title: 'Champion and challenger',
    desc: 'A retrain backtests a challenger against the serving champion and promotes it only when the paired interval of the PR-AUC difference lies above zero.',
  },
  {
    icon: <BarChart3 size={18} />,
    title: 'Drift monitoring',
    desc: 'The population stability of every input and of the score, against the serving bundle\'s own training reference.',
  },
  {
    icon: <Terminal size={18} />,
    title: 'Evaluation harness',
    desc: 'Rolling-origin backtests over seeded streams, operational and full label regimes, and intervals over folds.',
  },
  {
    icon: <Zap size={18} />,
    title: 'Transaction generator included',
    desc: 'A synthetic card-payment generator ships with Prism; on the Indian track, requests are checked against its data contract before they are scored.',
  },
]

// The rules every number rests on, and where each is enforced.
const PRINCIPLES = [
  {
    quote: 'On the ULB benchmark, where 0.17 percent of payments are fraud, a model that never flags anything is 99.8 percent accurate. Prism reports PR-AUC, against a no-skill baseline equal to the prevalence.',
    author: 'Never report accuracy',
    role: 'prism.evaluation.metrics',
    tag: 'Metrics',
  },
  {
    quote: 'The scaler, the encoder and every resampling step are fitted on training rows only. A test asserts it.',
    author: 'Split before fitting',
    role: 'tests/test_no_leakage.py',
    tag: 'Leakage',
  },
  {
    quote: 'Thresholds are tuned on the validation window. The test window is scored once.',
    author: 'Thresholds tune on validation',
    role: 'prism.evaluation.threshold',
    tag: 'Evaluation',
  },
  {
    quote: 'A fast average hides the tail where authorisations time out, so the budget is set and measured at p99.',
    author: 'Latency is judged on p99',
    role: 'prism.evaluation.latency',
    tag: 'Latency',
  },
  {
    quote: 'A retry with the same transaction id gets the stored answer; a different request under that id is refused.',
    author: 'One answer per transaction',
    role: 'POST /api/v1/predict',
    tag: 'Audit',
  },
]

interface GridItemProps {
  area: string
  icon: React.ReactNode
  badge?: string
  title: string
  description: React.ReactNode
  highlights?: string[]
}

const GridItem = ({ area, icon, badge, title, description, highlights }: GridItemProps) => {
  return (
    <li className={`min-h-[14rem] list-none ${area}`}>
      <div className="glowing-bento-outer relative h-full rounded-2xl border p-2 md:rounded-3xl md:p-3">
        <GlowingEffect
          spread={40}
          glow={true}
          disabled={false}
          proximity={64}
          inactiveZone={0.01}
        />
        <div className="glowing-bento-inner border-0.75 relative flex h-full flex-col justify-between gap-6 overflow-hidden rounded-xl p-6 md:p-6 dark:shadow-[0px_0px_27px_0px_#2D2D2D]">
          <div className="relative flex flex-1 flex-col justify-between gap-3">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%' }}>
              <div className="w-fit rounded-lg border border-gray-600 p-2">
                {icon}
              </div>
              {badge && <span className="glowing-bento-badge">{badge}</span>}
            </div>
            <div className="space-y-3">
              <h3 className="-tracking-4 pt-0.5 font-sans text-xl/[1.375rem] font-semibold text-balance text-black md:text-2xl/[1.875rem] dark:text-white">
                {title}
              </h3>
              <div className="font-sans text-sm/[1.125rem] text-black md:text-base/[1.375rem] dark:text-neutral-400 [&_b]:md:font-semibold [&_strong]:md:font-semibold">
                {description}
              </div>
            </div>
          </div>
          {highlights && highlights.length > 0 && (
            <div className="glowing-bento-highlights">
              {highlights.map((item, idx) => (
                <div key={idx} className="glowing-bento-highlight-item">
                  <span className="glowing-bento-highlight-dot">◈</span>
                  <span>{item}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </li>
  )
}

const TRACK_NAMES: Record<string, string> = {
  india: 'Indian card track',
  ulb: 'ULB benchmark track',
}

export const HomePage: React.FC<Props> = ({
  onNavigateToSimulator,
  onNavigateToBoard,
  health,
  metrics,
  stats,
}) => {
  const [selectedPayment, setSelectedPayment] = useState<ExamplePayment>(EXAMPLE_PAYMENTS[0])
  const [activePreviewTab, setActivePreviewTab] = useState<'stream' | 'detectors' | 'tracks' | 'verdicts'>('stream')

  const handleLaunchSimulator = (cmd?: string) => {
    if (onNavigateToSimulator) {
      onNavigateToSimulator(cmd)
    } else {
      window.location.hash = 'overall'
      onNavigateToBoard('overall')
    }
  }

  const go = (board: Board) => {
    window.location.hash = board
    onNavigateToBoard(board)
  }

  // Every figure below comes from the service; with no answer the page says so
  // rather than showing a number of its own.
  const activeTrack = health?.track ? TRACK_NAMES[health.track] ?? health.track : 'Service not reached'
  const modelsOnline = health ? `${health.models.length} serving` : 'n/a'
  const serviceP99 = stats && stats.processed > 0 ? `${stats.latency_ms.p99.toFixed(1)} ms` : 'n/a'
  const scored = stats ? `${stats.processed.toLocaleString()} payments` : 'n/a'
  const prAucOf = (model: string): string | null => {
    const row = metrics?.benchmark?.find((r) => r.model === model)
    return row ? row.pr_auc.toFixed(4) : null
  }
  const primary = health?.primary_model ?? null
  const primaryPrAuc = primary ? prAucOf(primary) : null

  return (
    <div className="ac-page-wrapper">
      {/* ------------------------------------------------------------------
          1. Hero Section with Aceternity Background Boxes
          ------------------------------------------------------------------ */}
      <section className="ac-hero-section" id="overview">
        <div className="ac-boxes-hero-wrapper">
          <div className="ac-boxes-mask-overlay" />
          <div className="ac-boxes-bottom-fade" />
          <Boxes />
        </div>

        <div className="ac-hero-content">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '10px', flexWrap: 'wrap', marginBottom: '2rem' }}>
          <button
            type="button"
            className="ac-pill-badge"
            style={{ marginBottom: 0 }}
            onClick={() => {
              const el = document.getElementById('capabilities')
              el?.scrollIntoView({ behavior: 'smooth' })
            }}
          >
            <span className="ac-pill-icon">
              <Sparkles size={14} />
            </span>
            <span>Prism • explainable card fraud detection • open source</span>
            <ChevronRight size={14} className="ac-pill-arrow" />
          </button>
        </div>

        <h1 className="ac-hero-heading">
          <span className="ac-gradient-text">Real-Time Fraud Detection</span>
          <br />
          <span className="ac-spectral-text">That Explains Itself.</span>
        </h1>

        <p className="ac-hero-subtitle">
          Prism scores card payments to a 100 ms p99 budget, explains its alerts with SHAP
          attributions and reason codes, and retrains on labels as they arrive, promoting a new
          model only when it beats the one serving.
        </p>

        <div className="ac-hero-cta-group">
          <button
            type="button"
            className="ac-hero-btn-primary"
            onClick={() => handleLaunchSimulator()}
          >
            <span>Open the Live Board</span>
            <ArrowRight size={16} />
          </button>

          <button
            type="button"
            className="ac-hero-btn-secondary"
            onClick={() => {
              const el = document.getElementById('architecture')
              el?.scrollIntoView({ behavior: 'smooth' })
            }}
          >
            <span>How a Payment Is Scored</span>
          </button>
        </div>

        {/* Live figures from the service */}
        <div className="ac-specs-strip">
          <div className="ac-spec-item">
            <span className="ac-pulse-dot" />
            <span>Track:</span>
            <strong>{activeTrack}</strong>
          </div>
          <span style={{ opacity: 0.3 }}>•</span>
          <div className="ac-spec-item">
            <span>Models:</span>
            <strong>{modelsOnline}</strong>
          </div>
          <span style={{ opacity: 0.3 }}>•</span>
          <div className="ac-spec-item">
            <span>Service p99:</span>
            <strong>{serviceP99}</strong>
          </div>
          <span style={{ opacity: 0.3 }}>•</span>
          <div className="ac-spec-item">
            <span>Explanations:</span>
            <strong>{health ? (health.explainer ? 'SHAP ready' : 'unavailable') : 'n/a'}</strong>
          </div>
          <span style={{ opacity: 0.3 }}>•</span>
          <div className="ac-spec-item">
            <span>Scored:</span>
            <strong>{scored}</strong>
          </div>
        </div>

        <div className="raze-ticker-wrap">
          <div className="raze-ticker-track">
            {TICKER_ITEMS.concat(TICKER_ITEMS).map((item, idx) => (
              <div key={idx} className="raze-ticker-chip">
                <span className="raze-ticker-dot" />
                <span>{item}</span>
              </div>
            ))}
          </div>
        </div>

        </div>
      </section>

      {/* ------------------------------------------------------------------
          2. Interactive preview
          ------------------------------------------------------------------ */}
      <section className="raze-preview-section" id="interactive-preview">
        <div className="raze-preview-pill-header">
          <div>
            <div className="ac-section-eyebrow">How It Works</div>
            <h2 style={{ fontSize: '1.65rem', fontWeight: 700, margin: '4px 0 0', color: '#FFF' }}>
              Pick a part to preview it
            </h2>
          </div>
          <div className="raze-preview-tabs" role="tablist" aria-label="Previews">
            <button
              type="button"
              className={`raze-preview-tab-btn ${activePreviewTab === 'stream' ? 'active' : ''}`}
              onClick={() => setActivePreviewTab('stream')}
            >
              <Cpu size={14} />
              <span>An Alert, Explained</span>
            </button>
            <button
              type="button"
              className={`raze-preview-tab-btn ${activePreviewTab === 'detectors' ? 'active' : ''}`}
              onClick={() => setActivePreviewTab('detectors')}
            >
              <Shield size={14} />
              <span>Three Detectors</span>
            </button>
            <button
              type="button"
              className={`raze-preview-tab-btn ${activePreviewTab === 'tracks' ? 'active' : ''}`}
              onClick={() => setActivePreviewTab('tracks')}
            >
              <Layers size={14} />
              <span>Two Tracks</span>
            </button>
            <button
              type="button"
              className={`raze-preview-tab-btn ${activePreviewTab === 'verdicts' ? 'active' : ''}`}
              onClick={() => setActivePreviewTab('verdicts')}
            >
              <FileText size={14} />
              <span>Verdicts and Labels</span>
            </button>
          </div>
        </div>

        <div className="ac-showcase-card">
          <div className="ac-window-header">
            <div className="ac-window-controls">
              <span className="ac-dot red" />
              <span className="ac-dot yellow" />
              <span className="ac-dot green" />
            </div>
            <div className="ac-window-title">
              <Cpu size={13} style={{ color: '#38BDF8' }} />
              <span>prism://preview</span>
            </div>
            <div className="ac-window-status">
              <span className="ac-pulse-dot" />
              <span>{activePreviewTab === 'stream' ? 'Illustrative example' : 'From the service'}</span>
            </div>
          </div>

          {activePreviewTab === 'stream' && (
            <div className="ac-showcase-body">
              <div className="ac-stream-panel">
                <div className="ac-panel-title">
                  <span>Example payments</span>
                  <span style={{ fontSize: '0.7rem', color: '#38BDF8' }}>Illustrative, not scored</span>
                </div>
                <div className="ac-packet-list" role="tablist" aria-label="Example payments">
                  {EXAMPLE_PAYMENTS.map((payment) => {
                    const isSelected = selectedPayment.id === payment.id
                    return (
                      <button
                        key={payment.id}
                        type="button"
                        role="tab"
                        aria-selected={isSelected}
                        className={`ac-packet-card ${isSelected ? 'active' : ''}`}
                        onClick={() => setSelectedPayment(payment)}
                      >
                        <div className="ac-packet-top">
                          <span className="ac-packet-id">{payment.channel}</span>
                          <span className={`ac-packet-tag ${payment.status}`}>
                            {payment.status}
                          </span>
                        </div>
                        <div style={{ fontSize: '0.8rem', color: '#E2E8F0', fontWeight: 500 }}>
                          {payment.label}
                        </div>
                        <div className="ac-packet-bottom">
                          <span className="ac-packet-amount">{payment.amount}</span>
                          <span>{payment.place}</span>
                        </div>
                      </button>
                    )
                  })}
                </div>
              </div>

              <div className="ac-inspect-panel">
                <div className="ac-verdict-summary">
                  <div>
                    <div className="ac-score-label">Risk score</div>
                    <div className="ac-score-block">
                      <span
                        className={`ac-score-val ${
                          selectedPayment.riskScore > 0.8
                            ? 'high'
                            : selectedPayment.riskScore > 0.5
                              ? 'med'
                              : 'low'
                        }`}
                      >
                        {(selectedPayment.riskScore * 100).toFixed(0)}%
                      </span>
                      <span style={{ color: '#94A3B8', fontSize: '0.85rem' }}>
                        {selectedPayment.status === 'flagged' ? 'Flagged for the analyst' : 'Not flagged'}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="ac-shap-list">
                  <div className="ac-panel-title">
                    <span>SHAP attribution</span>
                    <span style={{ color: '#64748B' }}>Push towards fraud (+) or away (-)</span>
                  </div>
                  {selectedPayment.features.map((feat, idx) => {
                    const isPos = feat.shap >= 0
                    const barWidth = Math.min(Math.abs(feat.shap) * 25, 100)
                    return (
                      <div key={idx} className="ac-shap-item">
                        <div className="ac-shap-info">
                          <span className="ac-shap-name">{feat.name}</span>
                          <span className={`ac-shap-val ${isPos ? 'pos' : 'neg'}`}>
                            {isPos ? `+${feat.shap.toFixed(1)}` : feat.shap.toFixed(1)}
                          </span>
                        </div>
                        <div className="ac-shap-bar-bg">
                          <div
                            className={`ac-shap-bar-fill ${isPos ? 'pos' : 'neg'}`}
                            style={{ width: `${barWidth}%` }}
                          />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>
          )}

          {activePreviewTab === 'detectors' && (
            <div style={{ padding: '2rem', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1.5rem' }}>
              {[
                {
                  model: 'xgboost',
                  title: 'XGBoost',
                  icon: <Zap size={16} />,
                  color: '#34D399',
                  text: 'Gradient-boosted trees trained on labelled payments, weighted for the class imbalance. The champion on both tracks.',
                },
                {
                  model: 'autoencoder',
                  title: 'Autoencoder',
                  icon: <Shield size={16} />,
                  color: '#38BDF8',
                  text: 'Learns what legitimate payments look like and scores how badly it reconstructs a new one. Needs no fraud labels.',
                },
                {
                  model: 'isolation_forest',
                  title: 'Isolation Forest',
                  icon: <Cpu size={16} />,
                  color: '#818CF8',
                  text: 'Scores how few random splits isolate a payment. Needs no labels either; on these tracks it is the weakest of the three.',
                },
              ].map((d) => (
                <div key={d.model} style={{ background: '#131316', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '1rem', padding: '1.5rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: d.color, fontWeight: 600, fontSize: '0.9rem', marginBottom: '8px' }}>
                    {d.icon} {d.title}
                  </div>
                  <div style={{ fontSize: '2rem', fontWeight: 700, color: d.color, margin: '8px 0' }}>
                    {prAucOf(d.model) ?? 'n/a'}
                  </div>
                  <div style={{ fontSize: '0.7rem', color: '#64748B', marginBottom: '8px' }}>
                    PR-AUC on the test window, from the service
                  </div>
                  <p style={{ fontSize: '0.825rem', color: '#9CA3AF', lineHeight: 1.5, margin: 0 }}>{d.text}</p>
                </div>
              ))}
            </div>
          )}

          {activePreviewTab === 'tracks' && (
            <div style={{ padding: '2rem', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1.5rem' }}>
              <div style={{ background: '#131316', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '1rem', padding: '1.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
                  <span style={{ fontSize: '0.9rem', fontWeight: 700, color: '#FFF' }}>Indian card track</span>
                  <span style={{ fontSize: '0.7rem', padding: '2px 8px', borderRadius: '999px', background: 'rgba(56,189,248,0.1)', color: '#38BDF8', border: '1px solid rgba(56,189,248,0.2)' }}>INR</span>
                </div>
                <ul style={{ margin: 0, padding: '0 0 0 16px', fontSize: '0.825rem', color: '#9CA3AF', lineHeight: 1.8 }}>
                  <li>Credit and debit card payments from the bundled generator; its average credit-card amount is checked against RBI figures</li>
                  <li>Only what the authorisation request carries, plus the card's own history</li>
                  <li>A time-ordered split and thresholds set by a false-alert budget</li>
                </ul>
              </div>

              <div style={{ background: '#131316', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '1rem', padding: '1.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
                  <span style={{ fontSize: '0.9rem', fontWeight: 700, color: '#FFF' }}>ULB benchmark track</span>
                  <span style={{ fontSize: '0.7rem', padding: '2px 8px', borderRadius: '999px', background: 'rgba(129,140,248,0.1)', color: '#818CF8', border: '1px solid rgba(129,140,248,0.2)' }}>Real data</span>
                </div>
                <ul style={{ margin: 0, padding: '0 0 0 16px', fontSize: '0.825rem', color: '#9CA3AF', lineHeight: 1.8 }}>
                  <li>284,807 real card payments by European cardholders, 492 of them fraud</li>
                  <li>Features are anonymised components, so explanations describe measured facts, not component names</li>
                  <li>A stratified split, the standard benchmark for comparison</li>
                </ul>
              </div>

              <div style={{ background: '#131316', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '1rem', padding: '1.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
                  <span style={{ fontSize: '0.9rem', fontWeight: 700, color: '#FFF' }}>A live feed</span>
                  <span style={{ fontSize: '0.7rem', padding: '2px 8px', borderRadius: '999px', background: 'rgba(52,211,153,0.1)', color: '#34D399', border: '1px solid rgba(52,211,153,0.2)' }}>Contract</span>
                </div>
                <ul style={{ margin: 0, padding: '0 0 0 16px', fontSize: '0.825rem', color: '#9CA3AF', lineHeight: 1.8 }}>
                  <li>On the Indian track, requests must match the data contract the generator publishes</li>
                  <li>Closed code sets are refused with a 422; open vocabularies still score</li>
                  <li>Labels arrive later through the label feed</li>
                </ul>
              </div>
            </div>
          )}

          {activePreviewTab === 'verdicts' && (
            <div style={{ padding: '2rem', display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '1rem', gap: '1rem', flexWrap: 'wrap' }}>
                <div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700, color: '#FFF' }}>From an alert to a label</div>
                  <div style={{ fontSize: '0.8rem', color: '#9CA3AF' }}>
                    {stats ? `${stats.decided.toLocaleString()} verdicts recorded on this service` : 'Verdicts recorded on this service show here'}
                  </div>
                </div>
                <div style={{ display: 'flex', gap: '8px' }}>
                  <button type="button" className="ac-btn-ghost" onClick={() => go('analyst')}>
                    <Search size={13} /> Analyst Board
                  </button>
                  <button type="button" className="ac-shimmer-btn" onClick={() => go('customer')}>
                    <Users size={13} /> Customer Board
                  </button>
                </div>
              </div>
              <div style={{ background: '#131316', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '1rem', padding: '1.25rem', fontSize: '0.85rem', color: '#CBD5E1', lineHeight: 1.6 }}>
                The analyst reads the explanation and records a verdict; the cardholder confirms or denies the
                payment on their own channel. Each verdict is recorded under the credential that posted it, never
                a name in the request, and nothing is overwritten. Chargebacks and investigator findings follow
                through the label feed, and the next retrain learns from all of them.
              </div>
            </div>
          )}
        </div>
      </section>

      {/* ------------------------------------------------------------------
          3. Core capabilities
          ------------------------------------------------------------------ */}
      <section className="ac-bento-section" id="capabilities">
        <div className="ac-section-header">
          <div className="ac-section-eyebrow">Engine Core</div>
          <h2 className="ac-section-title">Built for the Authorisation Path</h2>
          <p className="ac-section-desc">
            Every model figure comes from a file the pipeline wrote; the live figures come from the audit log.
          </p>
        </div>

        <ul className="grid grid-cols-1 grid-rows-none gap-4 md:grid-cols-12 md:grid-rows-3 lg:gap-4 xl:max-h-[34rem] xl:grid-rows-2">
          <GridItem
            area="md:[grid-area:1/1/2/7] xl:[grid-area:1/1/2/5]"
            icon={<Zap className="h-4 w-4 text-sky-400 dark:text-neutral-400" />}
            badge="p99 budget"
            title="Latency Judged at p99"
            description="The budget is 100 ms at the 99th percentile, not the mean. The champion answers first; the challengers and the explanation follow the answer."
            highlights={[
              `Service p99 over recent payments: ${serviceP99}`,
              'The latency benchmark sends one request at a time; behaviour under load is not yet measured',
            ]}
          />

          <GridItem
            area="md:[grid-area:1/7/2/13] xl:[grid-area:2/1/3/7]"
            icon={<Layers className="h-4 w-4 text-cyan-400 dark:text-neutral-400" />}
            badge="Two tracks"
            title="One Pipeline, Two Tracks"
            description="An Indian card track from the bundled generator and the real ULB benchmark go through the same training, tuning and serving code."
            highlights={[
              `This service: ${activeTrack}`,
              'Each track keeps its own models, thresholds and metrics',
            ]}
          />

          <GridItem
            area="md:[grid-area:2/1/3/7] xl:[grid-area:1/5/2/9]"
            icon={<Shield className="h-4 w-4 text-indigo-400 dark:text-neutral-400" />}
            badge="Compared fairly"
            title="Three Detectors, One Comparison"
            description="XGBoost, a deep autoencoder and an isolation forest are trained and judged under the same imbalanced conditions. The champion is the best validation PR-AUC."
            highlights={[
              primary ? `Champion: ${primary}${primaryPrAuc ? `, test PR-AUC ${primaryPrAuc}` : ''}` : 'Champion: shown once the service answers',
              'The unsupervised models need no fraud labels to score',
            ]}
          />

          <GridItem
            area="md:[grid-area:2/7/3/13] xl:[grid-area:1/9/2/13]"
            icon={<BarChart3 className="h-4 w-4 text-purple-400 dark:text-neutral-400" />}
            badge="Explained"
            title="Alerts Explained"
            description="After the answer, an alert gets SHAP attributions, reason codes and a plain-language account built from measured facts about the payment."
            highlights={[
              'Explanations are stored with the alert in the audit log',
              'Anonymised components are never named as a reason',
            ]}
          />

          <GridItem
            area="md:[grid-area:3/1/4/13] xl:[grid-area:2/7/3/13]"
            icon={<Lock className="h-4 w-4 text-amber-400 dark:text-neutral-400" />}
            badge="Audit log"
            title="An Audit Log You Can Learn From"
            description="A payment's row is written before its answer leaves the service: its inputs, the champion's score and the model bundle that scored it. The other models' scores and the explanation are added after the answer. Retraining reads from it."
            highlights={[
              'A retry with the same id returns the stored answer',
              'Verdicts and labels are appended, never overwritten',
            ]}
          />
        </ul>
      </section>

      {/* ------------------------------------------------------------------
          4. More features
          ------------------------------------------------------------------ */}
      <section className="raze-countless-section">
        <div className="ac-section-header">
          <div className="ac-section-eyebrow">Also in the Box</div>
          <h2 className="ac-section-title">More of What Prism Does</h2>
          <p className="ac-section-desc">
            The parts around the model that a fraud desk depends on.
          </p>
        </div>

        <div className="raze-countless-grid">
          {MORE_FEATURES.map((feat, idx) => (
            <div key={idx} className="raze-feat-tile">
              <div className="raze-feat-icon-box">
                {feat.icon}
              </div>
              <div className="raze-feat-info">
                <div className="raze-feat-title">{feat.title}</div>
                <p className="raze-feat-desc">{feat.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ------------------------------------------------------------------
          5. Pipeline
          ------------------------------------------------------------------ */}
      <section className="ac-pipeline-section" id="architecture">
        <div className="ac-section-header">
          <div className="ac-section-eyebrow">How a Payment Is Scored</div>
          <h2 className="ac-section-title">From Request to Explained Verdict</h2>
          <p className="ac-section-desc">
            What happens between the authorisation request and the answer, in order.
          </p>
        </div>

        <div className="ac-flow-steps">
          <div className="ac-flow-step">
            <span className="ac-step-num">STAGE 01</span>
            <div className="ac-step-title">Request Checked</div>
            <p className="ac-step-desc">
              The request is validated (on the Indian track, against the data contract); a repeated transaction id is answered from the log.
            </p>
          </div>

          <div className="ac-flow-step">
            <span className="ac-step-num">STAGE 02</span>
            <div className="ac-step-title">Card History</div>
            <p className="ac-step-desc">
              The card's earlier payments are read from the audit log to compute the velocity features.
            </p>
          </div>

          <div className="ac-flow-step">
            <span className="ac-step-num">STAGE 03</span>
            <div className="ac-step-title">Champion Scores</div>
            <p className="ac-step-desc">
              The champion model scores the payment, the row is written, and the answer goes back.
            </p>
          </div>

          <div className="ac-flow-step">
            <span className="ac-step-num">STAGE 04</span>
            <div className="ac-step-title">Explanation Follows</div>
            <p className="ac-step-desc">
              The challengers' scores and, for an alert, the SHAP explanation are added to the row after the answer.
            </p>
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------------
          6. The rules every number rests on
          ------------------------------------------------------------------ */}
      <section className="raze-drift-section" id="principles">
        <div className="ac-section-header">
          <div className="ac-section-eyebrow">Ground Rules</div>
          <h2 className="ac-section-title">The Rules Every Number Rests On.</h2>
          <p className="ac-section-desc">
            Break one silently and every reported number is wrong, so each is written down and enforced.
          </p>
        </div>

        <div className="drift-wall-marquee">
          <div className="drift-wall-track">
            {PRINCIPLES.concat(PRINCIPLES).map((item, idx) => (
              <div key={idx} className="drift-card">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', marginBottom: '12px' }}>
                    <span style={{ fontSize: '0.7rem', padding: '2px 8px', borderRadius: '999px', background: 'rgba(56,189,248,0.1)', color: '#38BDF8', border: '1px solid rgba(56,189,248,0.2)' }}>
                      {item.tag}
                    </span>
                  </div>
                  <p className="drift-card-quote">{item.quote}</p>
                </div>
                <div className="drift-card-author">
                  <div className="drift-card-avatar">
                    {item.author.charAt(0)}
                  </div>
                  <div>
                    <div className="drift-card-name">{item.author}</div>
                    <div className="drift-card-role">{item.role}</div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------------
          7. Call to action
          ------------------------------------------------------------------ */}
      <section className="ac-cta-banner-section" id="benchmarks">
        <div className="ac-cta-banner-card">
          <h2 className="ac-cta-title">See it on a live stream.</h2>
          <p className="ac-cta-sub">
            Replay held-out payments with the simulator, triage alerts on the Analyst board, and answer as the
            cardholder on the Customer board.
          </p>
          <button
            type="button"
            className="ac-hero-btn-primary"
            onClick={() => handleLaunchSimulator()}
          >
            <span>Open the Live Board</span>
            <ArrowRight size={16} />
          </button>
        </div>
      </section>

      {/* ------------------------------------------------------------------
          8. Footer
          ------------------------------------------------------------------ */}
      <footer className="ac-footer" role="contentinfo">
        <div className="raze-footer-container">
          <div className="raze-footer-top">
            <div className="raze-footer-brand-col">
              <div className="raze-footer-brand-title">
                <span style={{ color: '#38BDF8' }}>◈</span> Prism
              </div>
              <p className="raze-footer-tagline">
                Explainable real-time card fraud detection, with its own synthetic transaction generator.
              </p>
            </div>

            <div className="raze-footer-col">
              <h4 className="raze-footer-col-title">BOARDS</h4>
              <ul className="raze-footer-link-list">
                <li>
                  <button type="button" onClick={() => go('overall')}>
                    Overall
                  </button>
                </li>
                <li>
                  <button type="button" onClick={() => go('analyst')}>
                    Analyst
                  </button>
                </li>
                <li>
                  <button type="button" onClick={() => go('customer')}>
                    Customer
                  </button>
                </li>
              </ul>
            </div>

            <div className="raze-footer-col">
              <h4 className="raze-footer-col-title">ON THIS PAGE</h4>
              <ul className="raze-footer-link-list">
                <li>
                  <button type="button" onClick={() => { const el = document.getElementById('capabilities'); el?.scrollIntoView({ behavior: 'smooth' }); }}>
                    Engine Core
                  </button>
                </li>
                <li>
                  <button type="button" onClick={() => { const el = document.getElementById('architecture'); el?.scrollIntoView({ behavior: 'smooth' }); }}>
                    How a Payment Is Scored
                  </button>
                </li>
                <li>
                  <button type="button" onClick={() => { const el = document.getElementById('principles'); el?.scrollIntoView({ behavior: 'smooth' }); }}>
                    Ground Rules
                  </button>
                </li>
              </ul>
            </div>

            <div className="raze-footer-col">
              <h4 className="raze-footer-col-title">RESOURCES</h4>
              <ul className="raze-footer-link-list">
                <li><a href={SOURCE_URL} target="_blank" rel="noreferrer">Source code</a></li>
                <li><a href={`${SOURCE_URL}#readme`} target="_blank" rel="noreferrer">README and results</a></li>
                <li><a href={`${SOURCE_URL}/blob/main/LICENSE`} target="_blank" rel="noreferrer">License</a></li>
              </ul>
            </div>
          </div>

          <div className="raze-footer-bottom">
            <div className="raze-footer-bottom-copy">
              © 2026 Lennox. Open source under the Apache License 2.0.
            </div>
            <div style={{ display: 'flex', gap: '1rem', color: '#64748B' }}>
              <span>{activeTrack}</span>
              <span>•</span>
              <span>{modelsOnline}</span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  )
}
