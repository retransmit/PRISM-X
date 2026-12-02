import { bearerFor } from '../lib/credentials'
import type {
  AuthConfig,
  Decision,
  DecisionIn,
  DriftReport,
  Health,
  LiveState,
  Me,
  Metrics,
  Stats,
  TransactionRecord,
} from './types'

const BASE = import.meta.env.VITE_API_BASE ?? 'http://127.0.0.1:8000'

/** Carries the HTTP status so the UI can tell "not trained yet" (503) from a
 *  genuine failure, and the service's own `detail` so the UI can quote the
 *  explanation rather than keep its own copy of it.
 *
 *  status and detail are declared and assigned rather than written as
 *  constructor parameter properties, because tsconfig sets erasableSyntaxOnly.
 */
export class ApiError extends Error {
  readonly status: number
  readonly detail: string | null

  constructor(message: string, status: number, detail: string | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

/** FastAPI reports failures as `{"detail": ...}`.
 *
 *  Reading it must never throw. A gateway returning HTML would otherwise turn
 *  a useful 502 into a parse crash, and a 422 sends `detail` as a list of
 *  validation objects rather than a string. Both degrade to null so the
 *  status, which the UI branches on, always survives.
 */
async function readDetail(response: Response): Promise<string | null> {
  try {
    const body: unknown = await response.json()
    const detail = (body as { detail?: unknown })?.detail
    return typeof detail === 'string' ? detail : null
  } catch {
    return null
  }
}

/** Told when the service refuses a credential (401), so the app can send the person to
 *  sign in again with the service's own reason. */
let onUnauthorized: ((detail: string | null) => void) | null = null

export function setUnauthorizedHandler(handler: ((detail: string | null) => void) | null): void {
  onUnauthorized = handler
}

async function failure(path: string, response: Response): Promise<ApiError> {
  const detail = await readDetail(response)
  if (response.status === 401) onUnauthorized?.(detail)
  return new ApiError(`${path} returned ${response.status}`, response.status, detail)
}

/** A GET; the boards' reads carry the reading credential unless ``open`` (the health
 *  check and the sign-in settings, which anyone may ask for). */
async function get<T>(path: string, open = false): Promise<T> {
  const token = open ? null : bearerFor('read')
  let response: Response
  try {
    response = await fetch(`${BASE}${path}`, token ? { headers: { Authorization: `Bearer ${token}` } } : undefined)
  } catch {
    throw new ApiError(`Cannot reach the service at ${BASE}.`, 0)
  }
  if (!response.ok) throw await failure(path, response)
  return (await response.json()) as T
}

async function post<T>(path: string, body: unknown, headers: Record<string, string> = {}): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${BASE}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...headers },
      body: JSON.stringify(body),
    })
  } catch {
    throw new ApiError(`Cannot reach the service at ${BASE}.`, 0)
  }
  if (!response.ok) throw await failure(path, response)
  return (await response.json()) as T
}

export interface TransactionFilter {
  flagged?: boolean
  cardId?: string
}

export const getTransactions = (limit = 50, filter: TransactionFilter = {}) => {
  const params = new URLSearchParams({ limit: String(limit) })
  if (filter.flagged !== undefined) params.set('flagged', String(filter.flagged))
  if (filter.cardId) params.set('card_id', filter.cardId)
  return get<TransactionRecord[]>(`/api/v1/transactions?${params.toString()}`)
}

export const getStats = () => get<Stats>('/api/v1/stats')

/** A verdict travels with the role's bearer token; the service records the
 *  role the token names. */
export const postDecision = (body: DecisionIn, token: string) =>
  post<Decision>('/api/v1/decisions', body, { Authorization: `Bearer ${token}` })

/** A demo persona's verdict credentials; a 404 says this service has no demo login. */
export const postDemoSession = (role: 'analyst' | 'admin' | 'customer' | 'guest') =>
  post<{ role: string; credentials: Record<string, string> }>('/api/v1/demo/session', { role })

export const getMetrics = () => get<Metrics>('/api/v1/metrics')

export const getHealth = () => get<Health>('/api/v1/health', true)

/** How this service signs people in; open, asked before anyone has signed in. */
export const getAuthConfig = () => get<AuthConfig>('/api/v1/auth/config', true)

/** The signed-in caller and its roles. */
export const getMe = () => get<Me>('/api/v1/auth/me')

/** The live loop (Indian track); a 404 says the track has none. */
export const getLive = () => get<LiveState>('/api/v1/live')

/** Drift of the serving bundle; a 409 carries why it cannot be measured yet. */
export const getDrift = () => get<DriftReport>('/api/v1/drift')
