// Copyright (c) 2026 Kenneth Stott
// Canary: b71c9e04-5a3d-4c62-9f18-2de06a84f7c1
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

import React, { useRef } from "react";
import { Sigma, X } from "lucide-react";
import { ActionIcon, Checkbox, Text } from "@mantine/core";
import { useTranslation } from "react-i18next";
import { CARD_W, CARD_HEADER_H } from "../../components/canvas/geometry";
import type { CanvasMetric } from "./types";
import type { Metric } from "../../types/admin";
import { dimensionLabel } from "../metrics/metricQueries";

// REQ-1322: metric card on the canvas. Distinct accent styling; checkboxes pick
// the dimensions the semantic query groups by. The UI never generates joins or
// aggregation for metrics — the server compiler is the single generator (REQ-1321) —
// and never works out a metric's dimensions: it lists the server's (REQ-1319).
export function MetricCanvasCard({
  cm,
  metric,
  onMove,
  onRemove,
  selectedDims,
  onToggleDim,
}: {
  cm: CanvasMetric;
  metric: Metric;
  onMove: (x: number, y: number) => void;
  onRemove: () => void;
  selectedDims: Set<string>;
  onToggleDim: (dim: string) => void;
}) {
  const { t } = useTranslation();
  const dragRef = useRef<{ mx: number; my: number; cx: number; cy: number } | null>(null);
  const handleHeaderMouseDown = (e: React.MouseEvent) => {
    e.preventDefault();
    dragRef.current = { mx: e.clientX, my: e.clientY, cx: cm.x, cy: cm.y };
    const onMove_ = (ev: MouseEvent) => {
      if (!dragRef.current) return;
      onMove(
        dragRef.current.cx + ev.clientX - dragRef.current.mx,
        dragRef.current.cy + ev.clientY - dragRef.current.my,
      );
    };
    const onUp = () => {
      dragRef.current = null;
      document.removeEventListener("mousemove", onMove_);
      document.removeEventListener("mouseup", onUp);
    };
    document.addEventListener("mousemove", onMove_);
    document.addEventListener("mouseup", onUp);
  };
  return (
    <div
      data-testid={`canvas-metric-card-${metric.name}`}
      style={{
        position: "absolute",
        left: cm.x,
        top: cm.y,
        width: CARD_W + 40,
        background: "var(--surface)",
        border: "2px solid var(--accent)",
        borderRadius: "6px",
        boxShadow: "0 2px 8px rgba(0,0,0,0.18)",
        zIndex: 10,
        userSelect: "none",
      }}
    >
      <div
        onMouseDown={handleHeaderMouseDown}
        style={{
          height: CARD_HEADER_H,
          background: "var(--accent)",
          color: "#fff",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "0.3rem",
          padding: "0 8px",
          borderRadius: "3px 3px 0 0",
          cursor: "grab",
        }}
      >
        <Sigma size={12} aria-hidden style={{ flexShrink: 0 }} />
        <Text
          span
          c="inherit"
          fz="0.78rem"
          fw={600}
          style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1 }}
        >
          {metric.name}
        </Text>
        <ActionIcon
          type="button"
          variant="transparent"
          size="xs"
          c="rgba(255,255,255,0.7)"
          aria-label={t("sqlJoinCanvas.removeMetric", { metricName: metric.name })}
          data-testid="canvas-metric-card-remove"
          onMouseDown={(e) => e.stopPropagation()}
          onClick={onRemove}
        >
          <X size={11} />
        </ActionIcon>
      </div>
      <div style={{ maxHeight: 240, overflowY: "auto", padding: "0.3rem 0.5rem" }}>
        <Text component="div" fz="0.62rem" c="var(--text-muted)" mb={4}>
          {t("sqlJoinCanvas.dimensionsHeading")}
        </Text>
        {metric.dimensions.length === 0 && (
          <Text component="div" fz="0.68rem" c="var(--text-muted)" style={{ opacity: 0.6 }}>
            {t("sqlJoinCanvas.noDimensions")}
          </Text>
        )}
        {metric.dimensions.map((dim) => (
          <Checkbox
            key={dim}
            size="xs"
            label={dimensionLabel(dim)}
            checked={selectedDims.has(dim)}
            onChange={() => onToggleDim(dim)}
            data-testid={`canvas-metric-dim-${metric.name}-${dim}`}
            styles={{ label: { fontSize: "0.68rem", fontFamily: "monospace" } }}
            mb={2}
          />
        ))}
      </div>
    </div>
  );
}
