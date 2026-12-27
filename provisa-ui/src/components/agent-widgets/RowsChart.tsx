// Copyright (c) 2026 Kenneth Stott
// Canary: 1f7c3a9e-6b24-4d81-a5e0-3c92b8d74f16
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

// REQ-2465 (ONE CHART WIDGET, TWO SOURCES): rows as a chart or a table, the same for a part of the
// agent's answer and for a source a data widget reads itself.

import { useState } from "react";
import { Group, SegmentedControl, Stack, Text } from "@mantine/core";
import { useTranslation } from "react-i18next";
import type { AgentResultValue } from "../../hooks/useMcpChat";
import { AnswerChart } from "../../pages/nl/AnswerChart";
import { ChartPickers } from "../../pages/nl/ChartPickers";
import { ResultTable } from "../../pages/nl/ResultTable";
import { chartColumns, chartShape, opensAsChart, type ChartShape } from "../../pages/nl/answer";
import { TOP_LIMIT } from "../../pages/nl/bars";
import "../../pages/nl/nl.css";

export type RowsResult = Extract<AgentResultValue, { type: "rows" }>;

export function PartOfRows({ result }: { result: AgentResultValue }) {
  const { t } = useTranslation();
  if (!result.made_by?.truncated) return null;
  return (
    <Text size="xs" c="dimmed" mt={4} data-testid="agent-rows-part">
      {t("agents.partOfRows", {
        shown: (result as RowsResult).value.length,
        total: result.made_by.total_rows,
      })}
    </Text>
  );
}

/** Rows as a chart. `tableSwitch`: the reader has a table of them too, which is what rows a chart
 *  does not suit open as; without it they are a chart wherever one can be drawn. */
export function RowsChart({ result, tableSwitch }: { result: RowsResult; tableSwitch: boolean }) {
  const { t } = useTranslation();
  const [chosen, setChosen] = useState<ChartShape | null>(null);
  // The reader's choice is of these columns: other ones open as they suit.
  const [view, setView] = useState<{ of: string; as: "chart" | "table" } | null>(null);
  const rows = { columns: result.columns, rows: result.value };
  const columns = chartColumns(rows);
  const of = result.columns.join("\n");
  const suits = columns !== null && (!tableSwitch || opensAsChart(rows, columns));
  const as =
    columns === null
      ? "table"
      : view !== null && view.of === of
        ? view.as
        : suits
          ? "chart"
          : "table";
  // The reader's choice stands while an update still has its columns.
  const holds =
    chosen !== null &&
    columns !== null &&
    columns.measures.includes(chosen.measure) &&
    columns.categories.includes(chosen.category);
  const shape = columns === null ? null : holds ? chosen : chartShape(columns);
  const switched = tableSwitch && rows.rows.length > 0;
  return (
    <Stack gap="sm">
      {(switched || columns === null) && (
        <Group gap="xs" justify="flex-end">
          {columns === null && rows.rows.length > 0 && (
            <Text size="xs" c="dimmed" data-testid="agent-no-chart">
              {t("nlPage.chartNeeds")}
            </Text>
          )}
          {switched && (
            <SegmentedControl
              size="xs"
              aria-label={t("nlPage.answerView")}
              value={as}
              onChange={(v) => setView({ of, as: v as "chart" | "table" })}
              data={[
                { value: "chart", label: t("nlPage.chart"), disabled: columns === null },
                { value: "table", label: t("nlPage.table") },
              ]}
              data-testid="agent-answer-view"
            />
          )}
        </Group>
      )}
      {as === "chart" && columns !== null && shape !== null ? (
        <>
          <ChartPickers columns={columns} shape={shape} onChange={setChosen} />
          <AnswerChart rows={rows.rows} type="bar" {...shape} limit={TOP_LIMIT} />
        </>
      ) : (
        <ResultTable result={rows} />
      )}
      <PartOfRows result={result} />
    </Stack>
  );
}
