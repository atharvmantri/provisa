// Copyright (c) 2026 Kenneth Stott
// Canary: 84411f38-7e14-4234-aa7f-d75c21f82700
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Alert, Button, Group, Stack, Table, Text } from "@mantine/core";
import {
  decideFoundNames,
  fetchFoundNames,
  type FoundName,
  type FoundNames,
} from "../../api/entityText";
import { FilterInput } from "../../components/admin/FilterInput";
import { CountStrip } from "../../components/list/CountStrip";
import { EmptyState } from "../../components/list/EmptyState";
import { undoNarrowingAction } from "../../components/list/emptyStateAction";
import { FilterLine } from "../../components/list/FilterLine";
import { filterNarrowing } from "../../components/list/leftOut";
import { statusNarrowing, useStatusFilter } from "../../components/list/statusFilter";
import { useUrlFilter } from "../../components/list/useUrlFilter";
import { ListRow } from "../../components/list/ListTable";
import { PanelSection } from "../../components/list/PanelBody";
import { SortGroupTable } from "../../components/list/SortGroupTable";
import { useListSelection } from "../../components/list/listSelection";
import { matchesQuery } from "../../lib/searchItems";
import { notifySuccess } from "../../lib/notifySuccess";

const STATES = ["waiting", "added", "rejected"] as const;

const stateOf = (n: FoundName): (typeof STATES)[number] =>
  n.approved ? "added" : n.rejected ? "rejected" : "waiting";

/** A found name's identity: one normalized name of one text entity. */
const keyOf = (n: FoundName) => JSON.stringify([n.entity, n.norm_value]);

/** The type a built-in text entity gathers (text_person: person). */
const typeOf = (n: FoundName) => n.entity.replace(/^text_/, "");

const percentOf = (n: FoundName) => `${Math.round(n.confidence * 100)}%`;

/**
 * REQ-2282: the Entities page's Found names tab. Each name the statistical model found in scanned
 * text, those a type set to Review sent here to wait first. A steward approves the rows selected,
 * making each a row of its text entity, or rejects them; a name added at once can be rejected too.
 */
export function FoundNamesReview({ onSettings }: { onSettings: () => void }) {
  const { t } = useTranslation();
  const [found, setFound] = useState<FoundNames | null>(null);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);

  const load = () =>
    fetchFoundNames()
      .then(setFound)
      .catch((e) => setProblem(String(e)));
  useEffect(() => {
    void load();
  }, []);

  const items = useMemo(() => found?.values ?? [], [found]);
  const position = useMemo(() => new Map(items.map((n, i) => [keyOf(n), i])), [items]);
  /** Every text a name's row shows: the filter finds a row by any of them. */
  const textsOf = (n: FoundName) => [
    n.display_value,
    t(`entityTextScan.type.${typeOf(n)}`),
    t(`entitiesPage.foundNames.state.${stateOf(n)}`),
    percentOf(n),
    n.mentions.toLocaleString(),
    ...n.examples,
  ];
  const [search, setSearch] = useUrlFilter("foundName");
  const [status, setStatus] = useStatusFilter("foundStatus");
  const searched = filterNarrowing<FoundName>(
    t,
    search.trim() !== "",
    t("entitiesPage.foundNames.columnName"),
    (n) => matchesQuery(textsOf(n), search),
    () => setSearch(""),
  );
  const narrowed = statusNarrowing<FoundName>(t, status, stateOf, () => setStatus(""));
  // The strip counts the names the search leaves; the list shows those of the status chosen too.
  const counted = items.filter((n) => !searched?.hides(n));
  const shown = counted.filter((n) => !narrowed?.hides(n));
  const undo =
    items.length > 0 && shown.length === 0
      ? undoNarrowingAction(t, items, [searched, narrowed])
      : null;
  const keys = shown.map(keyOf);
  const selection = useListSelection(keys);
  const selected = shown.filter((n) => selection.selected.has(keyOf(n)));

  const decide = async (approve: boolean) => {
    setBusy(true);
    setProblem("");
    try {
      await decideFoundNames(
        selected.map(({ entity, norm_value }) => ({ entity, norm_value })),
        approve,
      );
      notifySuccess(
        t(`entitiesPage.foundNames.${approve ? "approved" : "rejected"}`, {
          count: selected.length,
        }),
      );
      selection.clear();
      await load();
    } catch (e) {
      setProblem(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const alert = problem && (
    <Alert color="red" data-testid="found-names-problem">
      {problem}
    </Alert>
  );
  if (found === null) return alert || <Text>{t("entitiesPage.loading")}</Text>;

  return (
    <Stack gap="md" mt="md" className="page-aux" data-testid="found-names">
      {alert}
      <PanelSection
        title={t("entitiesPage.foundNames.title")}
        help={{ text: t("entitiesPage.foundNames.help"), docs: "ontology/#text-scanning" }}
      >
        {!found.can_decide ? (
          <Text fz="sm" data-testid="found-names-readonly">
            {t("entitiesPage.foundNames.stewardsOnly")}
          </Text>
        ) : (
          <>
            {selected.length > 0 && (
              <Group gap="sm" role="toolbar" data-testid="found-names-bulk">
                <Text fz="sm" fw={600}>
                  {t("list.selectedCount", { count: selected.length })}
                </Text>
                <Button
                  size="xs"
                  disabled={busy}
                  data-testid="found-names-approve"
                  onClick={() => void decide(true)}
                >
                  {t("entitiesPage.foundNames.approve", { count: selected.length })}
                </Button>
                <Button
                  size="xs"
                  variant="light"
                  color="red"
                  disabled={busy}
                  data-testid="found-names-reject"
                  onClick={() => void decide(false)}
                >
                  {t("entitiesPage.foundNames.reject", { count: selected.length })}
                </Button>
              </Group>
            )}
            <FilterLine
              filter={
                <FilterInput
                  testId="found-names-filter"
                  value={search}
                  onChange={setSearch}
                  placeholder={t("entitiesPage.foundNames.filterPlaceholder")}
                />
              }
              counts={
                <CountStrip
                  items={counted}
                  status={{
                    of: stateOf,
                    values: STATES.map((value) => ({
                      value,
                      label: t(`entitiesPage.foundNames.state.${value}`),
                    })),
                    active: status,
                    onSelect: setStatus,
                  }}
                  testId="found-names-counts"
                />
              }
            />
            <SortGroupTable
              testPrefix="found-names"
              testId="found-names-table"
              rows={shown}
              selection={selection}
              initialSortCol="state"
              columns={[
                {
                  key: "name",
                  label: t("entitiesPage.foundNames.columnName"),
                  sortValue: (n) => n.display_value,
                },
                {
                  key: "type",
                  label: t("entitiesPage.foundNames.columnType"),
                  sortValue: (n) => t(`entityTextScan.type.${typeOf(n)}`),
                },
                {
                  key: "state",
                  label: t("entitiesPage.foundNames.columnState"),
                  sortValue: (n) => STATES.indexOf(stateOf(n)),
                  groupValue: (n) => t(`entitiesPage.foundNames.state.${stateOf(n)}`),
                },
                {
                  key: "confidence",
                  label: t("entitiesPage.foundNames.columnConfidence"),
                  sortValue: (n) => -n.confidence,
                },
                {
                  key: "mentions",
                  label: t("entitiesPage.foundNames.columnMentions"),
                  sortValue: (n) => -n.mentions,
                },
                {
                  key: "examples",
                  label: t("entitiesPage.foundNames.columnExamples"),
                  sortValue: (n) => n.examples.join(", "),
                },
              ]}
              headers={[
                { col: "name" },
                { col: "type" },
                { col: "state" },
                { col: "confidence" },
                { col: "mentions" },
                { col: "examples" },
              ]}
              colSpan={6}
              rowKey={keyOf}
              empty={
                <EmptyState
                  message={
                    undo === null
                      ? t("entitiesPage.foundNames.empty")
                      : t("entitiesPage.foundNames.noMatch")
                  }
                  action={
                    undo === null
                      ? { label: t("entitiesPage.tab.settings"), onClick: onSettings }
                      : undo
                  }
                  testId="found-names-empty"
                />
              }
              emptyTestId="found-names-empty-row"
              render={(n) => {
                const key = keyOf(n);
                const at = position.get(key);
                return (
                  <ListRow key={key} itemKey={key} testId={`found-names-item-${at}`}>
                    <Table.Td>{n.display_value}</Table.Td>
                    <Table.Td>{t(`entityTextScan.type.${typeOf(n)}`)}</Table.Td>
                    <Table.Td data-testid={`found-names-state-${at}`}>
                      {t(`entitiesPage.foundNames.state.${stateOf(n)}`)}
                    </Table.Td>
                    <Table.Td>{percentOf(n)}</Table.Td>
                    <Table.Td>{n.mentions.toLocaleString()}</Table.Td>
                    <Table.Td>{n.examples.join(", ")}</Table.Td>
                  </ListRow>
                );
              }}
            />
            {found.hidden_count > 0 && (
              <Text fz="xs" c="dimmed" data-testid="found-names-hidden">
                {t("entitiesPage.foundNames.hidden", { count: found.hidden_count })}
              </Text>
            )}
          </>
        )}
      </PanelSection>
    </Stack>
  );
}
