"use client";

import React, { memo, useCallback, useEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";

export interface GlowingEffectProps {
  /** Blur radius for the ambient halo in pixels (default: 0) */
  blur?: number;
  /** Radius multiplier for the central dead zone (default: 0.7) */
  inactiveZone?: number;
  /** Distance in pixels beyond bounds where effect activates (default: 64) */
  proximity?: number;
  /** Angular / spatial spread multiplier (default: 40) */
  spread?: number;
  /** Color palette variant: "default" (neon cyber-blue) or "white" */
  variant?: "default" | "white";
  /** Always keep ambient glow visible (default: true) */
  glow?: boolean;
  /** Additional CSS class names */
  className?: string;
  /** Disable interactive tracking */
  disabled?: boolean;
  /** Movement interpolation duration (seconds) */
  movementDuration?: number;
  /** Stroke thickness of glowing border in pixels (default: 1.5) */
  borderWidth?: number;
}

export const GlowingEffect = memo(
  ({
    blur = 0,
    inactiveZone = 0.01,
    proximity = 64,
    spread = 40,
    variant = "default",
    glow = true,
    className,
    disabled = false,
    movementDuration = 2,
    borderWidth = 1.5,
  }: GlowingEffectProps) => {
    const containerRef = useRef<HTMLDivElement>(null);
    const [isNear, setIsNear] = useState(false);
    const isNearRef = useRef(false);
    const animationFrameRef = useRef<number | null>(null);

    const handlePointerMove = useCallback(
      (e: PointerEvent | MouseEvent) => {
        if (disabled || !containerRef.current) return;

        if (animationFrameRef.current !== null) {
          cancelAnimationFrame(animationFrameRef.current);
        }

        animationFrameRef.current = requestAnimationFrame(() => {
          const el = containerRef.current;
          if (!el) return;

          const rect = el.getBoundingClientRect();
          if (rect.width === 0 || rect.height === 0) return;

          const clientX = e.clientX;
          const clientY = e.clientY;

          // Distance from the card bounding box
          const dx = Math.max(rect.left - clientX, 0, clientX - rect.right);
          const dy = Math.max(rect.top - clientY, 0, clientY - rect.bottom);
          const distance = Math.hypot(dx, dy);

          const maxDist = proximity > 0 ? proximity : 48;
          const near = distance <= maxDist;

          if (near !== isNearRef.current) {
            isNearRef.current = near;
            setIsNear(near);
          }

          if (near) {
            const rawX = clientX - rect.left;
            const rawY = clientY - rect.top;

            // Smooth proximity falloff & inactive center zone calculation
            const baseFactor = distance === 0 ? 1 : Math.max(0, 1 - distance / maxDist);
            const centerX = rect.left + rect.width / 2;
            const centerY = rect.top + rect.height / 2;
            const distFromCenter = Math.hypot(clientX - centerX, clientY - centerY);
            const maxRadius = Math.hypot(rect.width / 2, rect.height / 2);
            const inactiveThreshold = maxRadius * Math.max(0, Math.min(1, inactiveZone));
            const zoneFactor =
              inactiveThreshold > 0 && distFromCenter < inactiveThreshold
                ? Math.max(0.2, distFromCenter / inactiveThreshold)
                : 1;

            const activeOp = (0.45 + baseFactor * 0.75) * zoneFactor;

            el.style.setProperty("--x", `${rawX}px`);
            el.style.setProperty("--y", `${rawY}px`);
            el.style.setProperty("--active", `${activeOp.toFixed(2)}`);
            el.style.setProperty("--halo-op", `${(activeOp * 0.85).toFixed(2)}`);
            el.style.setProperty("--border-op", `${Math.min(1.2, activeOp * 1.1).toFixed(2)}`);
            el.style.setProperty("--sheen-op", "0.08");
          } else {
            el.style.setProperty("--active", glow ? "0.4" : "0");
            el.style.setProperty("--halo-op", glow ? "0.35" : "0");
            el.style.setProperty("--border-op", glow ? "0.55" : "0");
            el.style.setProperty("--sheen-op", "0");
          }
        });
      },
      [disabled, proximity, glow, inactiveZone]
    );

    useEffect(() => {
      if (disabled) return;
      window.addEventListener("pointermove", handlePointerMove, { passive: true });
      return () => {
        window.removeEventListener("pointermove", handlePointerMove);
        if (animationFrameRef.current !== null) {
          cancelAnimationFrame(animationFrameRef.current);
        }
      };
    }, [handlePointerMove, disabled]);

    // Color definitions
    const gradient =
      variant === "white"
        ? `radial-gradient(${spread * 4}px circle at var(--x, 50%) var(--y, 50%), rgba(255, 255, 255, 0.95) 0%, rgba(255, 255, 255, 0.5) 25%, rgba(148, 163, 184, 0.25) 50%, transparent 100%)`
        : `radial-gradient(${spread * 4.5}px circle at var(--x, 50%) var(--y, 50%), #38bdf8 0%, #818cf8 28%, #c084fc 52%, #f43f5e 78%, transparent 100%)`;

    const ambientGradient =
      variant === "white"
        ? `conic-gradient(from 180deg at 50% 50%, rgba(255,255,255,0.05) 0deg, rgba(255,255,255,0.35) 90deg, rgba(255,255,255,0.05) 180deg, rgba(255,255,255,0.35) 270deg, rgba(255,255,255,0.05) 360deg)`
        : `conic-gradient(from 0deg at 50% 50%, rgba(56,189,248,0.18) 0deg, rgba(129,140,248,0.3) 90deg, rgba(192,132,252,0.22) 180deg, rgba(244,63,94,0.28) 270deg, rgba(56,189,248,0.18) 360deg)`;

    const effectiveBlur = blur > 0 ? blur : 14;

    return (
      <div
        ref={containerRef}
        style={
          {
            "--spread": spread,
            "--border-width": `${borderWidth}px`,
            "--blur": `${effectiveBlur}px`,
            "--x": "50%",
            "--y": "50%",
            "--halo-op": glow ? 0.35 : 0,
            "--border-op": glow ? 0.55 : 0,
            "--sheen-op": 0,
          } as React.CSSProperties
        }
        className={cn(
          "glowing-effect-container pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]",
          disabled && "!hidden",
          className
        )}
      >
        {/* Ambient background shimmer (active continuously when glow is true) */}
        {glow && (
          <div
            className="glowing-effect-ambient pointer-events-none absolute inset-0 rounded-[inherit] opacity-40 transition-opacity duration-700"
            style={{
              padding: `${borderWidth}px`,
              WebkitMask: "linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0)",
              WebkitMaskComposite: "xor",
              maskComposite: "exclude",
              background: ambientGradient,
            }}
          />
        )}

        {/* Ambient blurred neon bloom halo */}
        <div
          className="glowing-effect-halo pointer-events-none absolute -inset-[2px] rounded-[inherit] will-change-[opacity,transform]"
          style={{
            filter: `blur(${effectiveBlur}px)`,
            opacity: isNear ? ("var(--halo-op, 0.85)" as unknown as number) : glow ? 0.35 : 0,
            background: isNear ? gradient : ambientGradient,
            transition: `opacity ${movementDuration ? movementDuration * 0.15 : 0.25}s ease-out`,
          }}
        />

        {/* Crisp border stroke punch-out */}
        <div
          className="glowing-effect-border pointer-events-none absolute inset-0 rounded-[inherit] will-change-[opacity]"
          style={{
            padding: `${borderWidth}px`,
            WebkitMask: "linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0)",
            WebkitMaskComposite: "xor",
            maskComposite: "exclude",
            background: isNear ? gradient : ambientGradient,
            opacity: isNear ? ("var(--border-op, 1)" as unknown as number) : glow ? 0.55 : 0,
            transition: `opacity ${movementDuration ? movementDuration * 0.15 : 0.25}s ease-out`,
          }}
        />

        {/* Inner subtle specular glass sheen */}
        <div
          className="glowing-effect-sheen pointer-events-none absolute inset-0 rounded-[inherit] transition-opacity duration-300"
          style={{
            opacity: isNear ? ("var(--sheen-op, 0.08)" as unknown as number) : 0,
            background: `radial-gradient(${spread * 4}px circle at var(--x, 50%) var(--y, 50%), rgba(56, 189, 248, 0.25), transparent 70%)`,
          }}
        />
      </div>
    );
  }
);

GlowingEffect.displayName = "GlowingEffect";
