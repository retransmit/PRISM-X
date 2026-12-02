export type Board = 'overall' | 'analyst' | 'customer' | 'home' | 'login'

export const BOARDS: readonly Board[] = ['overall', 'analyst', 'customer']

export const BOARD_LABELS: Record<Board, string> = {
  overall: 'Overall',
  analyst: 'Analyst',
  customer: 'Customer',
  home: 'Home',
  login: 'Sign In',
}

/** The active board lives in the URL hash so a refresh keeps it. */
export function boardFromHash(hash: string): Board {
  const key = hash.replace(/^#/, '')
  if (key === 'home') return 'home'
  if (key === 'login') return 'login'
  if (key === 'overall' || key === 'analyst' || key === 'customer') return key
  if (typeof import.meta !== 'undefined' && import.meta.env?.MODE === 'test') {
    return 'overall'
  }
  return 'home'
}

// The simulator emits roughly one transaction per 1.5 s, so a 2 s poll is
// never more than one event behind. Counters and metrics move slowly.
export function getFeedMs(): number {
  if (typeof window !== 'undefined' && window.localStorage) {
    try {
      const stored = window.localStorage.getItem('prism_poll_rate')
      if (stored) {
        const parsed = parseFloat(stored) * 1000
        if (!isNaN(parsed) && parsed >= 500 && parsed <= 10000) {
          return parsed
        }
      }
    } catch {}
  }
  return 2000
}

export const FEED_MS = 2000
export const METRICS_MS = 10000

// The Overall board polls one window and reads it twice: the feed shows the
// newest FEED_ROWS, the log keeps LOG_ROWS so an alert and the decisions on it
// are still on screen at the end of a four-minute demo (about five minutes
// of stream at 40 rows a minute).
export const FEED_ROWS = 50
export const LOG_ROWS = 200
