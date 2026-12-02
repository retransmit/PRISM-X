import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { GlowingEffect } from './glowing-effect'

describe('GlowingEffect', () => {
  it('renders without crashing with default props', () => {
    const { container } = render(
      <div style={{ position: 'relative', width: 200, height: 100 }}>
        <GlowingEffect />
      </div>
    )
    const glowEl = container.querySelector('.glowing-effect-container')
    expect(glowEl).toBeInTheDocument()
  })

  it('renders ambient glow layers when glow is true', () => {
    const { container } = render(
      <div style={{ position: 'relative', width: 200, height: 100 }}>
        <GlowingEffect glow={true} spread={40} proximity={64} />
      </div>
    )
    expect(container.querySelector('.glowing-effect-ambient')).toBeInTheDocument()
    expect(container.querySelector('.glowing-effect-halo')).toBeInTheDocument()
    expect(container.querySelector('.glowing-effect-border')).toBeInTheDocument()
  })

  it('respects the disabled prop', () => {
    const { container } = render(
      <div style={{ position: 'relative', width: 200, height: 100 }}>
        <GlowingEffect disabled={true} />
      </div>
    )
    const glowEl = container.querySelector('.glowing-effect-container')
    expect(glowEl).toHaveClass('!hidden')
  })

  it('renders with white variant without error', () => {
    const { container } = render(
      <div style={{ position: 'relative', width: 200, height: 100 }}>
        <GlowingEffect variant="white" glow={true} />
      </div>
    )
    expect(container.querySelector('.glowing-effect-container')).toBeInTheDocument()
  })
})
