// Copyright (c) 2026 Kenneth Stott
// Canary: 48237ed6-7082-41fc-a604-d49595387603
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

import { useReducedMotion } from "@mantine/hooks";
import { forwardRef, type ComponentPropsWithoutRef } from "react";
import "./ProvisaLoader.css";

/**
 * REQ-1430 (amended 2026-12-26, A PROVISA SPINNER): the loading spinner drawn from the Provisa
 * mark (public/icon.svg): the stem and centre dot stand still while an arc runs round the bowl.
 * The theme registers it as Mantine's Loader type, so Mantine hands it the Loader root class,
 * which carries --loader-size (xs-xl or any length) and --loader-color (the primary colour, or a
 * button's text colour inside a loading button). Under prefers-reduced-motion it pulses instead.
 */
export const ProvisaLoader = forwardRef<HTMLSpanElement, ComponentPropsWithoutRef<"span">>(
  ({ className, ...others }, ref) => {
    const still = useReducedMotion();
    return (
      <span
        {...others}
        ref={ref}
        className={className ? `provisa-loader ${className}` : "provisa-loader"}
        data-provisa-loader=""
        data-motion={still ? "pulse" : "spin"}
      >
        {/* The mark's geometry, in its own units, centred in a square box. */}
        <svg viewBox="17 12.5 70 70" width="100%" height="100%" aria-hidden="true" focusable="false">
          <rect className="pl-stem" x="30" y="18" width="15" height="64" rx="7" />
          <circle className="pl-track" cx="52" cy="35" r="16.25" />
          <circle className="pl-arc" cx="52" cy="35" r="16.25" pathLength="100" />
          <circle className="pl-dot" cx="52" cy="35" r="4.5" />
        </svg>
      </span>
    );
  },
);
ProvisaLoader.displayName = "ProvisaLoader";
