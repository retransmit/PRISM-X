import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import type { Health, Metrics, Stats } from '../api/types'
import { HomePage } from './HomePage'

const health: Health = {
  status: 'ready',
  track: 'india',
  models: ['xgboost', 'isolation_forest', 'autoencoder'],
  primary_model: 'xgboost',
  explainer: true,
}

const metrics: Metrics = {
  processed: 1250,
  flagged: 15,
  mean_latency_ms: 12.3,
  models: ['xgboost'],
  thresholds: { xgboost: 0.71 },
  benchmark: [
    {
      model: 'xgboost', threshold: 0.71, pr_auc: 0.5355, roc_auc: 0.97, precision: 0.8, recall: 0.4, f1: 0.53,
      true_negatives: 100, false_positives: 1, false_negatives: 6, true_positives: 4, alerts_per_true_fraud: 1.25,
    },
  ],
  pr_curves: null,
}

const stats: Stats = {
  processed: 1250, flagged: 15, flag_rate: 0.012, per_minute: 40,
  latency_ms: { p50: 9, p95: 20, p99: 42.7 },
  decided: 3, confirmed_fraud: 2, marked_legitimate: 1, customer_responses: 1,
  first_received_at: null, last_received_at: null, cards: [],
}

const page = (props: Partial<Parameters<typeof HomePage>[0]> = {}) =>
  render(
    <HomePage onNavigateToSimulator={() => {}} onNavigateToBoard={() => {}} {...props} />,
  )

describe('HomePage', () => {
  it('shows the track, the models and the p99 the service reports', () => {
    page({ health, metrics, stats })

    expect(screen.getByRole('heading', { name: /Real-Time Fraud Detection/i })).toBeInTheDocument()
    expect(screen.getAllByText('Indian card track').length).toBeGreaterThan(0)
    expect(screen.getAllByText('3 serving').length).toBeGreaterThan(0)
    expect(screen.getAllByText('42.7 ms').length).toBeGreaterThan(0)
    expect(screen.getByText('1,250 payments')).toBeInTheDocument()
  })

  it('says n/a rather than inventing a figure when the service has not answered', () => {
    page()

    expect(screen.getByText('Service not reached', { selector: 'strong' })).toBeInTheDocument()
    expect(screen.getAllByText('n/a').length).toBeGreaterThan(0)
    // Only the budget (a stated 100 ms) may appear; no measured figure.
    expect(document.body.textContent).not.toMatch(/\d+\.\d+ ?ms/)
  })

  it('labels the example payments as illustrative and switches between them', async () => {
    page({ health, metrics, stats })

    expect(screen.getByText(/Illustrative, not scored/i)).toBeInTheDocument()
    const burst = screen.getByRole('tab', { name: /Burst of payments on one card/i })
    await userEvent.click(burst)
    expect(burst).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByText(/transactions on this card in the last hour/i)).toBeInTheDocument()
  })

  it('quotes each detector\'s test PR-AUC from the service', async () => {
    page({ health, metrics, stats })

    await userEvent.click(screen.getByRole('button', { name: /Three Detectors/i }))
    expect(screen.getByText('0.5355')).toBeInTheDocument()
    expect(screen.getAllByText('n/a').length).toBe(2)
  })

  it('opens the live board from the hero', async () => {
    const onNavigateToSimulator = vi.fn()
    page({ onNavigateToSimulator, health })

    await userEvent.click(screen.getAllByRole('button', { name: /Open the Live Board/i })[0])
    expect(onNavigateToSimulator).toHaveBeenCalled()
  })

  it('quotes the open figures before sign-in and n/a for the rest', () => {
    // Before sign-in only /health answers; metrics and stats need the viewer role.
    page({ health })

    expect(screen.getAllByText('Indian card track').length).toBeGreaterThan(0)
    expect(screen.getAllByText('3 serving').length).toBeGreaterThan(0)
    expect(screen.getAllByText('n/a').length).toBeGreaterThan(0)
    expect(document.body.textContent).not.toMatch(/\d+\.\d+ ?ms/)
  })

  it('makes no claim the project cannot back', () => {
    page({ health, metrics, stats })

    expect(document.body.textContent).not.toMatch(/SLA|SOC ?2|certified|uptime|SWIFT|SEPA|UPI|OFAC|thousands of/i)
    expect(document.body.textContent).not.toMatch(
      /regulator|inside the authorisation time budget|every alert with|learns from labels as the bank|bank's own feed|calibrated against published/i,
    )
  })
})
