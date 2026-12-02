import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { Boxes } from './background-boxes'

describe('BackgroundBoxes', () => {
  it('renders without crashing with default props', () => {
    const { container } = render(
      <div style={{ position: 'relative', width: 400, height: 300 }}>
        <Boxes />
      </div>
    )
    expect(container.firstChild).toBeInTheDocument()
    expect(container.querySelector('.ac-boxes-container')).toBeInTheDocument()
  })

  it('renders custom className when provided', () => {
    const { container } = render(
      <div style={{ position: 'relative', width: 400, height: 300 }}>
        <Boxes className="custom-boxes-class" />
      </div>
    )
    const el = container.querySelector('.custom-boxes-class')
    expect(el).toBeInTheDocument()
  })

  it('renders configured rows, columns and plus icons', () => {
    const { container } = render(
      <div style={{ position: 'relative', width: 400, height: 300 }}>
        <Boxes rows={4} cols={4} />
      </div>
    )
    const rows = container.querySelectorAll('.ac-box-row')
    expect(rows).toHaveLength(4)
    const cells = container.querySelectorAll('.ac-box-cell')
    expect(cells).toHaveLength(16)
    const crosses = container.querySelectorAll('.ac-box-cross')
    expect(crosses.length).toBeGreaterThan(0)
  })
})
