import React from 'react'
import { ArrowRight, User } from 'lucide-react'
import type { Board } from '../boards/board'
import type { Health } from '../api/types'
import type { AuthUser } from '../lib/auth'

export interface NavbarProps {
  activeBoard?: Board
  onSelectBoard: (board: Board) => void
  health?: Health | null
  user?: AuthUser | null
  onOpenUserProfile?: () => void
  onOpenSettings?: () => void
}

export const Navbar: React.FC<NavbarProps> = ({
  onSelectBoard,
  health,
  user,
  onOpenUserProfile,
}) => {
  const isHealthy = health?.status === 'ready'
  const modelCount = health?.models?.length ?? 3

  const handleScrollTo = (sectionId: string) => {
    const el = document.getElementById(sectionId)
    if (el) {
      el.scrollIntoView({ behavior: 'smooth' })
    } else {
      window.scrollTo({ top: 0, behavior: 'smooth' })
    }
  }

  return (
    <header className="ac-navbar-wrapper" role="banner">
      <nav className="ac-navbar" aria-label="Main Navigation">
        {/* Brand Logo & Glyph */}
        <button
          type="button"
          className="ac-brand"
          onClick={() => {
            window.location.hash = 'home'
            onSelectBoard('home')
            window.scrollTo({ top: 0, behavior: 'smooth' })
          }}
          title="PRISM-X Home"
        >
          <div className="ac-brand-logo-glyph">
            {/* Prismatic Refraction Emblem */}
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
              aria-hidden="true"
            >
              <polygon
                points="12 2, 22 20, 2 20"
                stroke="url(#prismGrad)"
                strokeWidth="2.2"
                strokeLinejoin="round"
              />
              <line
                x1="12"
                y1="2"
                x2="12"
                y2="20"
                stroke="#38BDF8"
                strokeWidth="1.5"
                strokeOpacity="0.8"
              />
              <line
                x1="12"
                y1="11"
                x2="22"
                y2="20"
                stroke="#818CF8"
                strokeWidth="1.2"
                strokeOpacity="0.7"
              />
              <line
                x1="12"
                y1="11"
                x2="2"
                y2="20"
                stroke="#C084FC"
                strokeWidth="1.2"
                strokeOpacity="0.7"
              />
              <defs>
                <linearGradient id="prismGrad" x1="2" y1="2" x2="22" y2="20" gradientUnits="userSpaceOnUse">
                  <stop stopColor="#38BDF8" />
                  <stop offset="0.5" stopColor="#818CF8" />
                  <stop offset="1" stopColor="#C084FC" />
                </linearGradient>
              </defs>
            </svg>
          </div>
          <span className="ac-brand-text">
            PRISM<span style={{ color: '#38BDF8' }}>X</span>
          </span>
          <span className="ac-brand-badge">Open source</span>
        </button>

        {/* Center Nav Links */}
        <ul className="ac-nav-links">
          <li>
            <button
              type="button"
              className="ac-nav-link"
              onClick={() => handleScrollTo('overview')}
            >
              Overview
            </button>
          </li>
          <li>
            <button
              type="button"
              className="ac-nav-link"
              onClick={() => handleScrollTo('architecture')}
            >
              Architecture
            </button>
          </li>
          <li>
            <button
              type="button"
              className="ac-nav-link"
              onClick={() => handleScrollTo('capabilities')}
            >
              Detection Core
            </button>
          </li>
          <li>
            <button
              type="button"
              className="ac-nav-link"
              onClick={() => handleScrollTo('benchmarks')}
            >
              Benchmarks
            </button>
          </li>
          <li>
            <button
              type="button"
              className="ac-nav-link"
              onClick={() => {
                window.location.hash = 'analyst'
                onSelectBoard('analyst')
              }}
            >
              Analyst Desk
            </button>
          </li>
        </ul>

        {/* Right Nav Action Controls */}
        <div className="ac-nav-actions">
          {/* Telemetry Heartbeat Indicator */}
          <div
            className="ac-telemetry-badge"
            title={isHealthy ? `Engine Online: ${modelCount} models loaded` : 'Connecting to inference cluster'}
          >
            <span className={`ac-pulse-dot ${isHealthy ? '' : 'warning'}`} />
            <span className="ac-telemetry-full">{isHealthy ? `${modelCount} models serving` : 'Standby'}</span>
            <span className="ac-telemetry-short">{isHealthy ? `${modelCount} Online` : 'Standby'}</span>
          </div>

          {/* User Profile or Sign-in button */}
          {user ? (
            <button
              type="button"
              className="ac-btn-ghost"
              onClick={onOpenUserProfile}
              title={`Logged in as ${user.name}`}
            >
              <User size={14} style={{ color: '#38BDF8' }} />
              <span>{user.name.split(' ')[0]}</span>
            </button>
          ) : (
            <button
              type="button"
              className="ac-btn-ghost"
              onClick={() => {
                window.location.hash = 'login'
                onSelectBoard('login')
              }}
            >
              Sign In
            </button>
          )}

          {/* Aceternity Shimmer Action Button */}
          <button
            type="button"
            className="ac-shimmer-btn"
            onClick={() => {
              window.location.hash = 'overall'
              onSelectBoard('overall')
            }}
          >
            <span>Launch Simulator</span>
            <ArrowRight size={14} />
          </button>
        </div>
      </nav>
    </header>
  )
}
