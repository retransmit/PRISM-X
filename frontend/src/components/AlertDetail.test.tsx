import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import type { TransactionRecord } from '../api/types'
import { AlertDetail } from './AlertDetail'

const row = (extra: Partial<TransactionRecord>): TransactionRecord => ({
  transaction_id: 'txn-1',
  received_at: '2026-11-30T06:00:00+00:00',
  amount: 120,
  risk_score: 0.97,
  flagged: true,
  primary_model: 'xgboost',
  latency_ms: 12,
  scores: [{ model_name: 'xgboost', risk_score: 0.97, threshold: 0.5, flagged: true }],
  explanation: null,
  ...extra,
})

describe('AlertDetail without an explanation', () => {
  it('says the explanation is pending while the worker has not finished the row', () => {
    render(<AlertDetail transaction={row({ completion: 'pending' })} />)
    expect(screen.getByText(/Explanation pending/i)).toBeInTheDocument()
  })

  it('names the reason when the row failed', () => {
    render(<AlertDetail transaction={row({ completion: 'failed', completion_error: 'Bundle b7 is not on disk' })} />)
    expect(screen.getByText('No explanation: Bundle b7 is not on disk')).toBeInTheDocument()
  })

  it('keeps the note about unflagged rows once the work is done', () => {
    render(<AlertDetail transaction={row({ flagged: false, completion: 'done' })} />)
    expect(screen.getByText(/explains only flagged transactions/i)).toBeInTheDocument()
  })
})
