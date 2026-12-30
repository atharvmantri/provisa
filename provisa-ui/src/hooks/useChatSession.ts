// Copyright (c) 2026 Kenneth Stott
// Canary: 1c80f3fd-e2bd-4ae1-a61b-de865dfec357
//
// This source code is licensed under the Business Source License 1.1
// found in the LICENSE file in the root directory of this source tree.
//
// NOTICE: Use of this software for training artificial intelligence or
// machine learning models is strictly prohibited without explicit written
// permission from the copyright holder.

// One chat with its person's side of it (REQ-1795): the conversation (useMcpChat), what it asks them
// (a confirmation, a choice, a file), the prompts waiting and the one being typed. Polly's panel and
// the page of every agent (REQ-2465) hold one each; ChatConversation and ChatRequests draw it.

import { useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { gql } from "@apollo/client";
import { useApolloClient } from "@apollo/client/react";
import { forgetTables } from "../apolloClient";
import { useAuth } from "../context/AuthContext";
import { useQueue } from "../../packages/agent-react/src/index";
import type { ClientToolResult, CredentialsAnswer, CredentialsForm } from "../mcp/clientTools";
import { adminRequestSent, serverToolRan } from "../mcp/pollyWrites";
import { refreshMvCommand } from "../mcp/refreshMvCommand";
import { lastAskedIndex, useMcpChat, type ChatAgent, type ChatMsg } from "./useMcpChat";
import { usePromptHistory } from "./usePromptHistory";

/** Every chat a page draws with ChatConversation. */
export type ChatSession = ReturnType<typeof useChatSession>;

/** `agent`: the agent the chat is with; none, it is Polly's. `begun`: the conversation it goes on
 *  from. `typed`: what its prompt box opens with. */
export function useChatSession(agent?: ChatAgent, begun?: ChatMsg[], typed = "") {
  const { t } = useTranslation();
  const { role, selectedRoles } = useAuth();
  // REQ-1812: local-dev/demo (unsecured) auth reconstructs request.state.assignments purely from
  // this header, splitting it on commas (see provisa/auth/middleware.py) — sending only role?.id
  // (the single collapsed "acting" role) meant the "Role: All" case never actually carried the
  // rest of the user's held roles to the server, so a capability held only via a second role (e.g.
  // org_admin's source_registration) never triggered REQ-1799's confirm_required shortcut and
  // Polly always queued a pending request instead of asking permission to act directly. In the
  // real authenticated path this is harmless: the server ignores extra ids there and re-derives
  // the true assignment set from the DB/claims regardless of what the header says.
  const roleId = selectedRoles.map((r) => r.id).join(",") || (role?.id ?? "");
  const navigate = useNavigate();
  const location = useLocation();
  const [draft, setDraft] = useState(typed);
  // REQ-2434: the answer whose follow-up chips the reader hid (its last message), kept with the
  // session so the row stays hidden through closing and opening the panel, until the next answer.
  const [followUpsHiddenFor, setFollowUpsHiddenFor] = useState<ChatMsg | null>(null);
  // REQ-1795: the prompts sent, stepped through with Up and Down.
  const promptHistory = usePromptHistory(draft, setDraft);

  // REQ-1795: the ONLY place clientTools.ts's `refresh_mv` dispatch makes its change. REQ-1008:
  // it runs the system command provisa.refresh_mv as the acting role, as every surface does.
  const runMutation = async (
    name: string,
    variables: Record<string, unknown>,
  ): Promise<ClientToolResult> => {
    if (name === "refresh_mv") return refreshMvCommand(String(variables.mvId), roleId);
    return { success: false, message: `no mutation wired for client tool ${name}` };
  };

  // REQ-1820: create_source_now/register_table_now run entirely server-side — no Apollo mutation
  // is ever issued from the browser for them, so nothing tells an already-open admin page (e.g.
  // Sources) that its list is now stale. Refetch every ACTIVE query on the page whenever one of
  // these tools completes, success or failure, so the UI reconciles with whatever the server
  // actually did rather than staying frozen at pre-chat state.
  const apolloClient = useApolloClient();
  // REQ-1845: the glossary admin page is REST-backed (`/admin/glossary/*`, never GraphQL), so
  // Apollo's refetchQueries above does nothing for it — reported live: editing terms through
  // Polly left an already-open Glossary page showing stale data until manually refreshed. A
  // plain window CustomEvent (not another Apollo/context wiring) lets any REST-backed admin page
  // opt in the same way GlossaryTab does below, without ChatPanel needing to know which page, if
  // any, is currently mounted.
  const readAgain = () => {
    // REQ-2252: the change may be to a table, so its query links are read again too.
    forgetTables(apolloClient);
    void apolloClient.refetchQueries({ include: "active" });
  };
  // REQ-2114: any admin mutation Polly proposes, sent once the user confirmed it, by the user's own
  // Apollo session -- the UI's own path, so every capability check the UI meets applies. Every
  // active query is refetched afterwards, so an open admin page shows what the change did.
  const runAdminMutation = async (
    mutation: string,
    variables: Record<string, unknown>,
  ): Promise<ClientToolResult> => {
    try {
      const result = await apolloClient.mutate({ mutation: gql(mutation), variables });
      return { success: true, message: JSON.stringify(result.data ?? null) };
    } catch (e) {
      return { success: false, message: String(e) };
    } finally {
      readAgain();
    }
  };
  // REQ-2114: the file a route that uploads one is sent, chosen by the user in the chat.
  const pendingFileResolveRef = useRef<((file: File | null) => void) | null>(null);
  const [filePrompt, setFilePrompt] = useState<string | null>(null);
  const chooseFile = (prompt: string): Promise<File | null> =>
    new Promise((resolve) => {
      pendingFileResolveRef.current = resolve;
      setFilePrompt(prompt);
    });
  const resolveFile = (file: File | null) => {
    setFilePrompt(null);
    pendingFileResolveRef.current?.(file);
    pendingFileResolveRef.current = null;
  };

  // REQ-2457: the form for a source's credentials. Its values stay in it: this holds what the
  // server drew up and what comes back, the references. The conversation records the names alone.
  const pendingCredentialsRef = useRef<((answer: CredentialsAnswer) => void) | null>(null);
  // Each call's form is a form of its own: `call` keys it, so nothing of the one before is in it.
  const credentialsCall = useRef(0);
  const [credentials, setCredentials] = useState<{ call: number; form: CredentialsForm } | null>(
    null,
  );
  const requestCredentials = (form: CredentialsForm): Promise<CredentialsAnswer> =>
    new Promise((resolve) => {
      pendingCredentialsRef.current = resolve;
      credentialsCall.current += 1;
      setCredentials({ call: credentialsCall.current, form });
    });
  const resolveCredentials = (answer: CredentialsAnswer) => {
    setCredentials(null);
    const names = Object.values(answer.references).join(", ");
    const entered = names
      ? t("chatCredentials.savedNote", { names })
      : t("chatCredentials.signedIn");
    pushMessage({ role: "user", text: answer.cancelled ? t("chatPanel.cancelled") : entered });
    pendingCredentialsRef.current?.(answer);
    pendingCredentialsRef.current = null;
  };

  const onServerToolResult = (name: string) => serverToolRan(name);
  // A change sent through admin_request refreshes what it changed, as runAdminMutation's does.
  const changed = (path: string) => adminRequestSent(path, readAgain);

  // REQ-2436: the inline asks that change nothing on the screen until the reader chooses (one from
  // an editor or an error). A turn asked from one may not navigate: that tool fills editors and
  // presses buttons on the page it opens. Her answer is offered in the box instead.
  const heldAsks = useRef(new Set<number>());
  const refuse = (name: string, ask: number | undefined): string | null =>
    ask !== undefined && heldAsks.current.has(ask) && name === "navigate"
      ? "navigate is not available for this question: the reader asked from the editor, and " +
        "nothing on the screen changes until they choose. Answer in text, with any changed " +
        "statement in one fenced code block."
      : null;

  const chat = useMcpChat(
    roleId,
    {
      navigate,
      runMutation,
      runAdminMutation,
      chooseFile,
      changed,
      requestCredentials,
      refuse,
    },
    // The route with its query: a page's open object is in it (the Ontology page's ?term=<id>).
    `${location.pathname}${location.search}`,
    onServerToolResult,
    agent,
    begun,
  );
  const { busy, send, messages, pushMessage } = chat;
  const queued = useQueue(chat, promptHistory.record);
  const { stop, stops, queue, editing, setEditing, saveEdit, sendQueued, unqueue, enqueue } =
    queued;

  // REQ-2433, EDIT AND RESEND: the person's last question, put back in the prompt box; sending it
  // replaces that exchange. It holds only while that is still their last question and the box is
  // not emptied (endEdit): a turn since, or Clear, ends it.
  const lastAsked = lastAskedIndex(messages);
  const [replacing, setReplacing] = useState<ChatMsg | null>(null);
  const replacement = replacing !== null && messages[lastAsked] === replacing ? replacing : null;
  /** REQ-2433, EDIT AND RESEND: put the person's last question back in the prompt box. */
  const editLast = () => {
    if (busy || lastAsked === -1) return;
    setDraft(messages[lastAsked].text);
    setReplacing(messages[lastAsked]);
  };
  /** REQ-2433, RETRY: ask the person's last question again. */
  const retry = () => {
    if (busy || lastAsked === -1) return;
    const last = messages[lastAsked];
    void send(last.text, { ask: last.ask });
  };

  /** Say `raw` in the chat, or queue it (useQueue). REQ-2433: text put back by Edit and resend
   *  replaces that question's exchange when it is sent at once. */
  const say = (raw: string) => {
    const text = raw.trim();
    if (!text) return;
    setReplacing(null);
    if (busy || replacement === null) {
      queued.say(text);
      return;
    }
    promptHistory.record(text);
    void send(text, { replacing: replacement });
  };

  /** REQ-2436: ask from an inline box, as `say` does, the question tagged with the box's `ask`.
   *  `holdScreen`: the ask changes nothing on the screen until the reader chooses. */
  const askInline = (raw: string, ask: number, holdScreen: boolean) => {
    const text = raw.trim();
    if (!text) return;
    if (holdScreen) heldAsks.current.add(ask);
    if (busy) enqueue(text, ask);
    else void send(text, { ask });
  };

  return {
    ...chat,
    draft,
    setDraft,
    followUpsHiddenFor,
    setFollowUpsHiddenFor,
    promptHistory,
    say,
    askInline,
    stop,
    stops,
    queue,
    editing,
    setEditing,
    saveEdit,
    sendQueued,
    unqueue,
    filePrompt,
    resolveFile,
    credentials,
    resolveCredentials,
    /** The index of the person's last question; -1 when there is none. */
    lastAsked,
    /** The question the prompt box's text will replace when sent (Edit and resend); null if none. */
    replacing: replacement,
    editLast,
    /** The prompt box was emptied: its text no longer replaces the question put back in it. */
    endEdit: () => setReplacing(null),
    retry,
  };
}
