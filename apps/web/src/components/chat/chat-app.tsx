"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { ApiError, api } from "@/lib/api";
import type { ApproximationToolArgs } from "@/lib/approximation-types";
import type { PlotToolArgs } from "@/lib/plot-types";
import { chatApi, sendMessage } from "@/lib/chat-api";
import { buildDebugReport, buildTurnReport, type LastError } from "@/lib/debug-report";
import { useDebugMode } from "@/lib/debug-mode";
import { splitMath } from "@/lib/inline-math";
import type { OdeAnalyzeInput, OdeInput, OdeNumericInput, OdeSolveInput } from "@/lib/ode-types";
import type { StatAnswers, StatToolArgs } from "@/lib/statmech-types";
import type { DistributionAnswer, GeometryRequest } from "@/lib/types";
import type { VariationRequest } from "@/lib/variation-types";
import type {
  AnswerRating,
  AssistantContent,
  Block,
  ChatStatus,
  ConversationSummary,
  PageCursor,
  MotionRequest,
  PerturbationRequest,
  StoredMessage,
  StreamEvent,
} from "@/lib/chat-types";
import { modelSettings, providerChoice } from "@/lib/model-settings";
import { Composer } from "./composer";
import { ContextMeter } from "./context-meter";
import { ModelPicker } from "./model-picker";
import { ModelSettingsPanel } from "./model-settings-panel";
import { CopyButton } from "./debug-panel";
import { conversationPath } from "@/lib/next-path";
import { retryLabel, untilLastUser, withUserDetails } from "@/lib/retry";
import { InsertReferenceProvider } from "./equation-number";
import { FormulaActionsProvider } from "./formula-actions";
import { ParamsPanel } from "./params-panel";
import type { Overrides } from "@/lib/model-params";
import { ConversationList } from "./conversation-list";
import { ExampleCards } from "./example-cards";
import { MessageView } from "./message-view";
import { PendingView, type Pending } from "./pending-view";
import { MotionRunnerProvider } from "./motion-runner";

/** How often a page that cannot see a reply arrive asks whether it is finished. */
const ASK_EVERY_MS = 3000;

export function ChatApp({
  initialId,
  initialDraft,
}: {
  initialId?: string;
  /** Text to put in the message box (an "Explore in Minerva" prompt). It is never sent without the user. */
  initialDraft?: string;
} = {}) {
  const router = useRouter();
  const [status, setStatus] = useState<ChatStatus | null>(null);
  const [accountId, setAccountId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [search, setSearch] = useState("");
  const latestSearch = useRef("");
  const [before, setBefore] = useState<PageCursor | null>(null);
  const [searching, setSearching] = useState(false);
  const [loadedTitle, setLoadedTitle] = useState("");
  const [visibleCount, setVisibleCount] = useState(40);
  const listRequest = useRef<AbortController | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<StoredMessage[]>([]);
  // The server's equation-number high-water mark when the conversation was opened, for the debug report.
  const [equationCounter, setEquationCounter] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [pending, setPending] = useState<Pending | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [listOpen, setListOpen] = useState(false);
  const [sidebarHidden, setSidebarHidden] = useState(false);

  useEffect(() => {
    try {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- read browser preferences after hydration
      setSidebarHidden(localStorage.getItem("minerva.sidebarHidden") === "1");
    } catch {
      // Storage is optional.
    }
  }, []);

  function hideSidebar(hidden: boolean) {
    setSidebarHidden(hidden);
    try {
      if (hidden) localStorage.setItem("minerva.sidebarHidden", "1");
      else localStorage.removeItem("minerva.sidebarHidden");
    } catch {
      // Keep the preference for this page when storage is blocked.
    }
  }

  const [debugOn, setDebugOn, debugReady] = useDebugMode();
  const [paramOverrides, setParamOverrides] = useState<Overrides>({});
  const [referenceRequest, setReferenceRequest] = useState<{ id: number; text: string } | null>(
    null,
  );
  // "Edit in chat" on a formula in a reply puts it in the message box (a formula, not a reference).
  const [insertRequest, setInsertRequest] = useState<{ id: number; latex: string } | null>(null);
  const requestCounter = useRef(0); // ids for requests to the composer (insert, replace)
  const formulaActions = useMemo(
    () => ({
      editInChat: (latex: string) => setInsertRequest({ id: ++requestCounter.current, latex }),
      openInWorkbench: (cardId: string) => {
        if (activeId)
          router.push(
            `/workbench?conversation=${encodeURIComponent(activeId)}&card=${encodeURIComponent(cardId)}`,
          );
      },
    }),
    [activeId, router],
  );
  const [replaceRequest, setReplaceRequest] = useState<{ id: number; text: string } | null>(null);
  const [editing, setEditing] = useState(false); // the box holds the last message, being changed
  const [lastError, setLastError] = useState<LastError | null>(null);
  const [modelOpen, setModelOpen] = useState(false);
  const cloudConfirmed = useRef<Set<string>>(new Set());
  const loadRef = useRef<AbortController | null>(null);
  // Reading the reply that is arriving. Aborting it stops the reading only: the server finishes the reply, so
  // opening another conversation or leaving the page loses nothing. `stop` is what ends a reply.
  const abortRef = useRef<AbortController | null>(null);
  const acceptedRef = useRef<Promise<void>>(Promise.resolve()); // the server has the message, or refused it
  const stoppingRef = useRef<Promise<unknown>>(Promise.resolve()); // a Stop the server is still carrying out
  const stoppedByUser = useRef(false); // the last reply was stopped here: a missing one is no surprise
  // Each navigation owns its asynchronous work. A late response may finish, but cannot paint
  // into a different conversation.
  const viewGeneration = useRef(0);
  const activeIdRef = useRef<string | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const logRef = useRef<HTMLDivElement | null>(null);
  const pendingRef = useRef<Pending | null>(null);
  const stickRef = useRef(true); // the reader is at the end, so new text scrolls into view
  const [atEnd, setAtEnd] = useState(true);

  const fail = useCallback(
    (e: unknown) => {
      if (e instanceof ApiError && e.status === 401) {
        // Log in again and come back to this conversation.
        const here = window.location.pathname + window.location.search;
        return router.push(here === "/" ? "/login" : `/login?next=${encodeURIComponent(here)}`);
      }
      setError(e instanceof ApiError ? e.message : "Something went wrong. Try again.");
    },
    [router],
  );

  const refreshList = useCallback(
    async (cursor: PageCursor | null = null) => {
      listRequest.current?.abort();
      const controller = new AbortController();
      listRequest.current = controller;
      setSearching(true);
      try {
        const page = await chatApi.list(latestSearch.current, cursor, controller.signal);
        if (controller.signal.aborted) return;
        setBefore(page.before);
        setConversations((current) =>
          cursor
            ? [...current, ...page.items.filter((item) => !current.some((c) => c.id === item.id))]
            : page.items,
        );
      } catch (e) {
        if (!controller.signal.aborted) fail(e);
      } finally {
        if (!controller.signal.aborted) setSearching(false);
      }
    },
    [fail],
  );

  useEffect(() => {
    const timer = setTimeout(() => void refreshList(), search ? 200 : 0);
    return () => {
      clearTimeout(timer);
      listRequest.current?.abort();
    };
  }, [search, refreshList]);

  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "k") return;
      event.preventDefault();
      if (window.innerWidth < 768) setListOpen(true);
      else hideSidebar(false);
      requestAnimationFrame(() =>
        Array.from(
          document.querySelectorAll<HTMLInputElement>(
            'nav[aria-label="Conversations"] input[type="search"]',
          ),
        )
          .find((el) => el.getClientRects().length)
          ?.focus(),
      );
    }
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, []);

  useEffect(() => {
    chatApi.status().then(setStatus).catch(fail);
    // Keep the host lights current while the page is visible.
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible")
        chatApi
          .status()
          .then(setStatus)
          .catch(() => {});
    }, 30_000);
    api
      .me()
      .then((user) => setAccountId(user.id))
      .catch(fail);
    return () => window.clearInterval(timer);
  }, [fail]);

  useEffect(() => {
    // Restore the remembered host once the server lists it (a host that is gone is not applied).
    const hosts = status?.providers?.ollama.hosts;
    const saved = modelSettings.savedHost();
    if (!hosts || hosts.length < 2 || !saved || modelSettings.get().touched) return;
    if (saved === "auto" || hosts.some((h) => h.label === saved && !h.default)) {
      modelSettings.useHost(saved);
    }
  }, [status]);

  useEffect(() => {
    // Only follow the reply while the reader is at the end: scrolling up to read must not be undone.
    if ((messages.length > 0 || pending) && stickRef.current) {
      bottomRef.current?.scrollIntoView({ block: "end" });
    }
  }, [messages, pending]);

  function onLogScroll() {
    const el = logRef.current;
    if (!el) return;
    const near = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    stickRef.current = near;
    setAtEnd(near);
  }

  function jumpToEnd() {
    stickRef.current = true;
    setAtEnd(true);
    bottomRef.current?.scrollIntoView({ block: "end" });
  }

  // The address names the open conversation, so a reload or a new login comes back to it. replaceState:
  // no history entry per conversation, and no navigation (the page is not rebuilt).
  // An exploration keeps its own address (`/explore/<id>`) until its conversation starts, so a reload brings the
  // prompt back instead of an empty chat.
  const keepExploreAddress = useRef(Boolean(initialDraft));
  useEffect(() => {
    if (activeId) keepExploreAddress.current = false;
    else if (keepExploreAddress.current) return;
    const target = activeId ? conversationPath(activeId) : "/";
    if (window.location.pathname !== target) window.history.replaceState(null, "", target);
  }, [activeId]);

  useEffect(
    () => () => {
      ++viewGeneration.current;
      loadRef.current?.abort();
      loadRef.current = null;
      abortRef.current?.abort();
    },
    [],
  );

  function clearComposerRequests() {
    setInsertRequest(null);
    setReferenceRequest(null);
    setReplaceRequest(null);
    setEditing(false);
  }

  async function rename(id: string, title: string) {
    try {
      const updated = await chatApi.rename(id, title);
      if (activeIdRef.current === id) setLoadedTitle(updated.title);
      await refreshList();
    } catch (error) {
      fail(error);
    }
  }

  async function open(id: string, options: { keepError?: boolean; full?: boolean } = {}) {
    const generation = ++viewGeneration.current;
    if (!options.keepError) clearComposerRequests();
    loadRef.current?.abort();
    abortRef.current?.abort();
    abortRef.current = null;
    const controller = new AbortController();
    loadRef.current = controller;
    setLoading(true);
    activeIdRef.current = id;
    setActiveId(id);
    if (!options.full) {
      setMessages([]);
      setEquationCounter(null);
    }
    pendingRef.current = null;
    setPending(null);
    if (!options.keepError) {
      setError(null);
      setLastError(null);
    }
    setListOpen(false);
    try {
      const detail = await chatApi.get(id, controller.signal, !(options.full ?? debugOn));
      if (viewGeneration.current !== generation) return;
      setLoadedTitle(detail.title);
      if (!options.full) setVisibleCount(40);
      setMessages(detail.messages);
      setEquationCounter(detail.equation_counter ?? null);
      if (detail.answering_seconds != null) waitForReply(detail.answering_seconds * 1000);
    } catch (e) {
      if (viewGeneration.current !== generation) return;
      if (options.full) setDebugOn(false);
      if (e instanceof ApiError && e.status === 404) {
        // An address for a conversation that is gone (deleted, or someone else's): start fresh.
        setActiveId(null);
        activeIdRef.current = null;
        setMessages([]);
        setError("That conversation was not found.");
        return;
      }
      fail(e);
    } finally {
      if (loadRef.current === controller) {
        loadRef.current = null;
        setLoading(false);
      }
    }
  }

  useEffect(() => {
    if (!initialDraft) return;
    const timer = setTimeout(
      () => setReplaceRequest({ id: ++requestCounter.current, text: initialDraft }),
      0,
    );
    return () => clearTimeout(timer);
  }, [initialDraft]);

  // Debug preferences are read after hydration. The timer must use the current setting.
  const openInitial = useEffectEvent((id: string) => void open(id));
  useEffect(() => {
    if (!initialId || !debugReady) return;
    const timer = setTimeout(() => openInitial(initialId), 0);
    return () => clearTimeout(timer);
  }, [initialId, debugReady]);

  function startNew() {
    clearComposerRequests();
    pendingRef.current = null;
    ++viewGeneration.current;
    loadRef.current?.abort();
    loadRef.current = null;
    setLoading(false);
    abortRef.current?.abort();
    abortRef.current = null;
    activeIdRef.current = null;
    setActiveId(null);
    setLoadedTitle("");
    setVisibleCount(40);
    setMessages([]);
    setEquationCounter(null);
    setPending(null);
    setError(null);
    setLastError(null);
    setListOpen(false);
  }

  async function remove(id: string) {
    if (!window.confirm("Delete this conversation? This cannot be undone.")) return;
    try {
      await chatApi.remove(id);
      if (id === activeIdRef.current) startNew();
      if (accountId) {
        try {
          sessionStorage.removeItem(`minerva:draft:${accountId}:${id}`);
          sessionStorage.removeItem(`minerva:draft:${accountId}:${id}:formula`);
        } catch {
          // Storage availability does not affect deletion.
        }
      }
      await refreshList();
    } catch (e) {
      fail(e);
    }
  }

  /** Moving a conversation that already has turns to the cloud needs one explicit yes. */
  function confirmCloud(): boolean {
    const choice = providerChoice(modelSettings.get());
    if (choice?.kind !== "openrouter" || !activeId || messages.length === 0) return true;
    if (cloudConfirmed.current.has(activeId)) return true;
    const ok = window.confirm(
      "Send this conversation to OpenRouter? Its earlier messages and Minerva's tool results " +
        "will be transmitted to OpenRouter and the model's provider. Your local model keeps nothing of it.",
    );
    if (ok) cloudConfirmed.current.add(activeId);
    return ok;
  }

  /** Shows that a reply is being written which this page cannot see arrive; the effect below asks for it. */
  function waitForReply(elapsedMs: number) {
    const before = pendingRef.current;
    // A reply that goes on is not the one a failed Stop left on the screen.
    setMessages((m) => m.filter((message) => !message.id.startsWith(STOPPED_ID)));
    pendingRef.current = {
      items: before?.items ?? [],
      tools: before?.tools ?? [],
      cards: before?.cards ?? 0,
      startedAt: before?.startedAt ?? Date.now() - elapsedMs,
      resumed: true,
    };
    setPending(pendingRef.current);
  }

  /** Asks whether the reply is finished. True when there is nothing left to wait for. */
  async function askForReply(id: string, signal: AbortSignal): Promise<boolean> {
    const generation = viewGeneration.current;
    // Another conversation is open, or a new question is being sent: this answer no longer belongs on the screen.
    const moved = () =>
      signal.aborted ||
      generation !== viewGeneration.current ||
      activeIdRef.current !== id ||
      abortRef.current !== null;
    try {
      const { seconds } = await chatApi.answering(id, signal);
      if (moved()) return true;
      if (seconds !== null) return false;
      const detail = await chatApi.get(id, signal, !debugOn);
      if (moved()) return true;
      if (detail.answering_seconds != null) return false;
      setMessages(detail.messages);
      setEquationCounter(detail.equation_counter ?? null);
      if (detail.messages.at(-1)?.role !== "assistant" && !stoppedByUser.current)
        setError("The reply was not completed. Your message was kept.");
    } catch (e) {
      if (moved()) return true;
      // Offline, or the server is being replaced: ask again. Logged out or deleted: say so.
      if (!(e instanceof ApiError) || e.status >= 500 || e.status === 429) return false;
      fail(e);
    }
    pendingRef.current = null;
    setPending(null);
    void refreshList();
    return true;
  }
  const askAgain = useEffectEvent(askForReply);
  const waiting = pending?.resumed ? activeId : null;
  useEffect(() => {
    if (!waiting) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const ask = async () => {
      if (!(await askAgain(waiting, controller.signal)) && !controller.signal.aborted)
        timer = setTimeout(() => void ask(), ASK_EVERY_MS);
    };
    timer = setTimeout(() => void ask(), ASK_EVERY_MS);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [waiting]);

  /** The Stop button: ends the reply on the server, which stores what had arrived. */
  async function stop() {
    const generation = viewGeneration.current;
    const reading = abortRef.current;
    await acceptedRef.current; // a message the server does not have yet cannot be stopped there
    const id = activeIdRef.current;
    if (generation !== viewGeneration.current || !id) return reading?.abort();
    stoppedByUser.current = true;
    const stopped = chatApi.stop(id);
    stoppingRef.current = stopped.catch(() => undefined);
    reading?.abort();
    // The user may have gone on while the server was stopping the reply.
    const here = () => generation === viewGeneration.current && abortRef.current === null;
    try {
      await stopped;
    } catch (e) {
      stoppedByUser.current = false; // it was not stopped: the reply goes on
      if (here()) fail(e);
    }
    // The server says what it kept. It may also still be writing: the Stop failed, or takes long to arrive.
    if (here() && !(await askForReply(id, new AbortController().signal)) && here()) waitForReply(0);
  }

  /** Shows one reply as it arrives; the ref lets Stop keep what had arrived. */
  function patchPending(change: (p: Pending) => Pending) {
    const next = pendingRef.current ? change(pendingRef.current) : null;
    pendingRef.current = next;
    setPending(next);
  }

  /**
   * Sends a message. Returns false only when nothing was sent (the request failed before the reply began):
   * the composer then gives the text back, and the message is not left in the conversation.
   */
  async function send(text: string, mode: SendMode = "new"): Promise<boolean> {
    const generation = viewGeneration.current;
    if (loadRef.current || abortRef.current || pendingRef.current) return false;
    // The model and key of the moment Send was pressed: the settings may change before the request leaves.
    const provider = providerChoice(modelSettings.get());
    const asked = messages.filter((m) => m.role === "user").length;
    stoppedByUser.current = false;
    // A prefilled prompt is used once: it must not come back when the composer is rebuilt for the new conversation.
    setReplaceRequest(null);
    pendingRef.current = { items: [], tools: [], cards: 0, startedAt: Date.now() };
    setPending(pendingRef.current);
    setError(null);
    setLastError(null);
    const controller = new AbortController();
    abortRef.current = controller;
    let accepted = () => {};
    acceptedRef.current = new Promise((resolve) => (accepted = resolve));
    let id = activeIdRef.current;
    let bubble = false; // the message was added to the screen
    let started = false; // the server answered and the reply began
    let finished = false; // only the final message confirms a saved reply
    let streamError = false;
    try {
      if (!id) {
        const created = await chatApi.create();
        if (generation !== viewGeneration.current || controller.signal.aborted) {
          void refreshList();
          return false;
        }
        id = created.id;
        activeIdRef.current = id;
        setActiveId(id);
      }
      if (mode === "new") {
        setMessages((m) => [
          ...m,
          {
            id: `local-${m.length}`,
            role: "user",
            content: { text },
            created_at: new Date().toISOString(),
          },
        ]);
        bubble = true;
      } else {
        // The reply is replaced; an edited message changes its text. The server keeps the same message.
        setMessages((m) => untilLastUser(m, mode === "edit" ? text : undefined));
      }
      stickRef.current = true; // sending jumps to the end
      await stoppingRef.current;
      await sendMessage(
        id,
        text,
        (event: StreamEvent) => {
          if (generation !== viewGeneration.current || activeIdRef.current !== id) return;
          started = true;
          if (event.event === "text") {
            patchPending((p) => appendText(p, event.data.delta));
          } else if (event.event === "tool_call") {
            patchPending((p) => ({ ...p, tools: [...p.tools, event.data] }));
          } else if (event.event === "user") {
            // What the server found in the message: equation numbers and what a reference was taken to be.
            setMessages((m) => withUserDetails(m, event.data));
          } else if (event.event === "phase") {
            patchPending((p) => ({ ...p, phase: event.data.phase }));
          } else if (event.event === "card") {
            patchPending((p) => ({
              ...p,
              items: [...p.items, { kind: "card", card: event.data }],
              cards: p.cards + 1,
            }));
          } else if (event.event === "message") {
            const content: AssistantContent = event.data;
            finished = true;
            setMessages((m) => [
              ...m,
              {
                id: content.message_id ?? `reply-${m.length}`,
                role: "assistant",
                content,
                created_at: new Date().toISOString(),
              },
            ]);
            pendingRef.current = null;
            setPending(null);
          } else if (event.event === "error") {
            streamError = true;
            setError(event.data.message);
            setLastError(event.data);
            pendingRef.current = null;
            setPending(null);
          }
        },
        controller.signal,
        provider,
        debugOn && Object.keys(paramOverrides).length > 0 ? paramOverrides : undefined,
        mode === "new" ? undefined : mode,
        () => {
          started = true;
          accepted();
        },
      );
      if (generation !== viewGeneration.current) return true;
      if (!finished && !streamError) {
        // The stream ended without a reply (a dropped connection): the server goes on writing it.
        abortRef.current = null;
        waitForReply(0);
        return true;
      }
      if (!finished && id) await open(id, { keepError: true }); // the turn failed: show what was kept
      await refreshList();
      return true;
    } catch (e) {
      if (generation !== viewGeneration.current) return true;
      if (e instanceof DOMException && e.name === "AbortError") {
        const partial = pendingRef.current;
        if (partial && partial.items.length > 0) {
          setMessages((m) => [...m, stoppedMessage(partial, m.length)]);
        }
        return true;
      }
      const unsure = !(e instanceof ApiError) || e.status >= 500;
      if (!started && unsure && bubble && id) {
        // No answer to the request says nothing about the message: the server may have it and be answering.
        // Giving the text back then would ask the question twice.
        const detail = await chatApi.get(id, controller.signal, !debugOn).catch(() => null);
        if (generation !== viewGeneration.current) return true;
        if (detail && detail.messages.filter((m) => m.role === "user").length > asked) {
          setMessages(detail.messages);
          setEquationCounter(detail.equation_counter ?? null);
          abortRef.current = null;
          pendingRef.current = null;
          setPending(null);
          if (detail.answering_seconds != null) waitForReply(detail.answering_seconds * 1000);
          else if (detail.messages.at(-1)?.role !== "assistant")
            setError("The reply was not completed. Your message was kept.");
          return true;
        }
      }
      if (!started) {
        // Nothing was sent: take the message off the screen and give the text back to the composer.
        if (bubble) setMessages((m) => m.slice(0, -1));
        fail(e);
        // What the server still has, or the reply it is already writing (another tab, a request sent twice).
        const answering = e instanceof ApiError && e.status === 409;
        if ((mode !== "new" || answering) && id) await open(id, { keepError: true });
        if (mode === "new" && id && activeIdRef.current === id) {
          // Creating the conversation remounted the composer. Restore into the new one.
          setReplaceRequest({ id: ++requestCounter.current, text });
          return true;
        }
        return false;
      }
      // The connection was lost while the reply arrived: the server goes on writing it.
      abortRef.current = null;
      waitForReply(0);
      return true;
    } finally {
      accepted(); // also when the server refused the message: nothing is left to wait for
      if (generation === viewGeneration.current && abortRef.current === controller) {
        abortRef.current = null;
        pendingRef.current = null;
        setPending(null);
      }
    }
  }

  /** The Lagrangian card's form: runs the numerical solution with the user's own numbers. */
  const runMotion = useCallback(
    async (request: MotionRequest) => {
      if (!activeId) throw new ApiError(400, "Open a conversation first.");
      const generation = viewGeneration.current;
      try {
        const message = await chatApi.integrateMotion(activeId, request);
        if (generation === viewGeneration.current && activeIdRef.current === activeId)
          setMessages((m) => [...m, message]);
        await refreshList();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) router.push("/login");
        throw e;
      }
    },
    [activeId, refreshList, router],
  );

  /** The perturbation card's form: solves again with the user's own comparison numbers. */
  const runPerturbation = useCallback(
    async (request: PerturbationRequest) => {
      if (!activeId) throw new ApiError(400, "Open a conversation first.");
      const generation = viewGeneration.current;
      try {
        const message = await chatApi.perturbationSolve(activeId, request);
        if (generation === viewGeneration.current && activeIdRef.current === activeId)
          setMessages((m) => [...m, message]);
        await refreshList();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) router.push("/login");
        throw e;
      }
    },
    [activeId, refreshList, router],
  );

  /** The delta card's question: runs the call again with the user's answer, without the model. */
  const runDistribution = useCallback(
    async (request: DistributionAnswer) => {
      if (!activeId) throw new ApiError(400, "Open a conversation first.");
      const generation = viewGeneration.current;
      try {
        const message = await chatApi.distribution(activeId, request);
        if (generation === viewGeneration.current && activeIdRef.current === activeId)
          setMessages((m) => [...m, message]);
        await refreshList();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) router.push("/login");
        throw e;
      }
    },
    [activeId, refreshList, router],
  );

  /** The statistical-mechanics card's question: runs the call again with the user's choice. */
  const runStatMech = useCallback(
    async (request: StatToolArgs & StatAnswers) => {
      if (!activeId) throw new ApiError(400, "Open a conversation first.");
      const generation = viewGeneration.current;
      try {
        const message = await chatApi.statmech(activeId, request);
        if (generation === viewGeneration.current && activeIdRef.current === activeId)
          setMessages((m) => [...m, message]);
        await refreshList();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) router.push("/login");
        throw e;
      }
    },
    [activeId, refreshList, router],
  );

  /** The geometry card's buttons: more quantities for the same metric, without the model. */
  const runGeometry = useCallback(
    async (request: GeometryRequest) => {
      if (!activeId) throw new ApiError(400, "Open a conversation first.");
      const generation = viewGeneration.current;
      try {
        const message = await chatApi.geometry(activeId, request);
        if (generation === viewGeneration.current && activeIdRef.current === activeId)
          setMessages((m) => [...m, message]);
        await refreshList();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) router.push("/login");
        throw e;
      }
    },
    [activeId, refreshList, router],
  );

  /** An analysis card's forms: a closed form or a numerical solution with the user's own numbers. */
  const runOde = useMemo(
    () => ({
      symbolic: async (request: OdeInput | OdeSolveInput) => {
        if (!activeId) throw new ApiError(400, "Open a conversation first.");
        const generation = viewGeneration.current;
        try {
          const message = await chatApi.odeSolveSymbolic(activeId, request);
          if (generation === viewGeneration.current && activeIdRef.current === activeId)
            setMessages((m) => [...m, message]);
          await refreshList();
        } catch (e) {
          if (e instanceof ApiError && e.status === 401) router.push("/login");
          throw e;
        }
      },
      qualitative: async (request: OdeAnalyzeInput) => {
        if (!activeId) throw new ApiError(400, "Open a conversation first.");
        const generation = viewGeneration.current;
        try {
          const message = await chatApi.odeQualitative(activeId, request);
          if (generation === viewGeneration.current && activeIdRef.current === activeId)
            setMessages((m) => [...m, message]);
          await refreshList();
        } catch (e) {
          if (e instanceof ApiError && e.status === 401) router.push("/login");
          throw e;
        }
      },
      numeric: async (request: OdeNumericInput) => {
        if (!activeId) throw new ApiError(400, "Open a conversation first.");
        const generation = viewGeneration.current;
        try {
          const message = await chatApi.odeSolveNumerical(activeId, request);
          if (generation === viewGeneration.current && activeIdRef.current === activeId)
            setMessages((m) => [...m, message]);
          await refreshList();
        } catch (e) {
          if (e instanceof ApiError && e.status === 401) router.push("/login");
          throw e;
        }
      },
    }),
    [activeId, refreshList, router],
  );

  /** The variation card's form: the user's own numbers, run without the model. */
  const runVariation = useCallback(
    async (request: VariationRequest) => {
      if (!activeId) throw new ApiError(400, "Open a conversation first.");
      const generation = viewGeneration.current;
      try {
        const message = await chatApi.variationDirectly(activeId, request);
        if (generation === viewGeneration.current && activeIdRef.current === activeId)
          setMessages((m) => [...m, message]);
        await refreshList();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) router.push("/login");
        throw e;
      }
    },
    [activeId, refreshList, router],
  );

  /** The approximation card's form: the user's own numbers, run without the model. */
  const runApproximation = useCallback(
    async (request: ApproximationToolArgs) => {
      if (!activeId) throw new ApiError(400, "Open a conversation first.");
      const generation = viewGeneration.current;
      try {
        const message = await chatApi.approximationDirectly(activeId, request);
        if (generation === viewGeneration.current && activeIdRef.current === activeId)
          setMessages((m) => [...m, message]);
        await refreshList();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) router.push("/login");
        throw e;
      }
    },
    [activeId, refreshList, router],
  );

  /** The plot card's window form and the statistics card's Plot button: run without the model. */
  const runPlot = useCallback(
    async (request: PlotToolArgs) => {
      if (!activeId) throw new ApiError(400, "Open a conversation first.");
      const generation = viewGeneration.current;
      try {
        const message = await chatApi.plotDirectly(activeId, request);
        if (generation === viewGeneration.current && activeIdRef.current === activeId)
          setMessages((m) => [...m, message]);
        await refreshList();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) router.push("/login");
        throw e;
      }
    },
    [activeId, refreshList, router],
  );

  const busy = pending !== null;
  const lastUserIndex = messages.map((m) => m.role).lastIndexOf("user");

  /** Answer the last message again; the reply after it is replaced. */
  async function retryLast() {
    const text = messages[lastUserIndex]?.content.text;
    if (text) await send(text, "retry");
  }

  function startEdit(text: string) {
    setEditing(true);
    setReplaceRequest({ id: ++requestCounter.current, text });
  }

  function cancelEdit() {
    setEditing(false);
    setReplaceRequest({ id: ++requestCounter.current, text: "" });
  }

  async function submit(text: string): Promise<boolean> {
    const mode: SendMode = editing ? "edit" : "new";
    const ok = await send(text, mode);
    if (ok) setEditing(false);
    return ok;
  }
  const title = conversations.find((c) => c.id === activeId)?.title ?? loadedTitle;

  function feedbackHandler(message: StoredMessage) {
    if (
      !activeId ||
      message.role !== "assistant" ||
      message.id.startsWith("stopped-") ||
      message.id.startsWith("reply-")
    )
      return;
    const id = activeId;
    return async (rating: AnswerRating | null) => {
      await chatApi.feedback(id, message.id, rating);
      if (activeIdRef.current !== id) return;
      setMessages((current) =>
        current.map((item) =>
          item.id === message.id
            ? { ...item, content: { ...item.content, feedback: rating } }
            : item,
        ),
      );
    };
  }

  const listProps = {
    items: conversations,
    query: search,
    searching,
    onQuery: (query: string) => {
      listRequest.current?.abort();
      setSearching(true);
      setBefore(null);
      setConversations([]);
      latestSearch.current = query;
      setSearch(query);
    },
    onMore: before ? () => void refreshList(before) : undefined,
  };
  const hidden = Math.max(0, messages.length - visibleCount);
  if (status && !status.enabled) {
    return (
      <div className="mx-auto mt-24 max-w-lg text-center">
        <h1 className="font-serif text-3xl">Chat is not set up on this server</h1>
        <p className="mt-3 text-muted">
          The assistant needs a language model host. Everything else works without one: the
          workbench computes and verifies directly, and the handbook is browsable.
        </p>
        <div className="mt-6 flex justify-center gap-3">
          <Link
            href="/workbench"
            className="rounded bg-accent px-4 py-2 font-medium text-accent-ink"
          >
            Open the workbench
          </Link>
          <Link href="/reference" className="rounded border border-rule px-4 py-2 font-medium">
            Browse the handbook
          </Link>
        </div>
      </div>
    );
  }

  return (
    <InsertReferenceProvider
      value={(n) => setReferenceRequest({ id: ++requestCounter.current, text: `(${n})` })}
    >
      <MotionRunnerProvider
        value={{
          run: runMotion,
          perturb: runPerturbation,
          geometry: runGeometry,
          distribution: runDistribution,
          ode: runOde,
          variation: runVariation,
          approximation: runApproximation,
          plot: runPlot,
          statmech: runStatMech,
        }}
      >
        <FormulaActionsProvider value={formulaActions}>
          <div className="flex h-[calc(100dvh-3.5rem-1px)] gap-6">
            <aside
              id="conversation-sidebar"
              className={sidebarHidden ? "hidden" : "hidden w-60 shrink-0 py-4 md:block"}
            >
              <ConversationList
                {...listProps}
                activeId={activeId}
                onOpen={open}
                onNew={startNew}
                onDelete={remove}
                onRename={rename}
              />
            </aside>

            <section className="flex min-w-0 flex-1 flex-col" aria-label="Conversation">
              <div className="hidden items-center justify-between pt-2 md:flex">
                <button
                  type="button"
                  aria-controls="conversation-sidebar"
                  aria-expanded={!sidebarHidden}
                  onClick={() => hideSidebar(!sidebarHidden)}
                  className="flex items-center gap-2 rounded-md px-2 py-1.5 text-sm text-muted hover:bg-sunk hover:text-ink"
                >
                  <svg
                    aria-hidden="true"
                    width="17"
                    height="17"
                    viewBox="0 0 20 20"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.5"
                  >
                    <rect x="2" y="3" width="16" height="14" rx="2" />
                    <path d="M7 3v14" />
                  </svg>
                  {sidebarHidden ? "Show sidebar" : "Hide sidebar"}
                </button>
                {sidebarHidden && (
                  <button
                    type="button"
                    onClick={startNew}
                    className="rounded-md px-2 py-1.5 text-sm text-accent hover:bg-sunk"
                  >
                    + New conversation
                  </button>
                )}
              </div>
              <div className="flex items-center justify-between py-2 md:hidden">
                <button
                  type="button"
                  onClick={() => setListOpen((o) => !o)}
                  aria-expanded={listOpen}
                  className="rounded border border-rule px-2.5 py-1 text-sm"
                >
                  Conversations
                </button>
                <button type="button" onClick={startNew} className="text-sm text-accent">
                  New
                </button>
              </div>
              {listOpen && (
                <div className="mb-2 max-h-64 overflow-y-auto rounded-lg border border-rule bg-raised p-3 md:hidden">
                  <ConversationList
                    {...listProps}
                    activeId={activeId}
                    onOpen={open}
                    onNew={startNew}
                    onDelete={remove}
                    onRename={rename}
                  />
                </div>
              )}

              {status?.context_ok === false && (
                <p
                  role="alert"
                  className="mb-2 rounded bg-warn-soft px-3 py-2 text-sm text-warn"
                  data-testid="context-warning"
                >
                  The model&apos;s context window is smaller than Minerva&apos;s instructions, so it
                  will lose the conversation and most of its tools. The operator can raise it
                  (MINERVA_LLM_NUM_CTX) or send fewer tools (MINERVA_LLM_TOOLSET=core).
                </p>
              )}
              <div
                ref={logRef}
                onScroll={onLogScroll}
                className="relative flex-1 overflow-y-auto py-4 pr-1"
                role="log"
                aria-live="off"
              >
                {messages.length === 0 && !pending ? (
                  <EmptyState onPick={(t) => void send(t)} disabled={busy || loading || !status} />
                ) : (
                  <div className="mx-auto max-w-3xl space-y-6">
                    {hidden > 0 && (
                      <button
                        type="button"
                        className="text-sm text-accent hover:underline"
                        onClick={() => setVisibleCount((n) => n + 40)}
                      >
                        Show earlier messages ({hidden})
                      </button>
                    )}
                    {messages.slice(hidden).map((m, index) => {
                      const i = index + hidden;
                      return (
                        <MessageView
                          key={m.id}
                          message={m}
                          onRate={feedbackHandler(m)}
                          onRetry={
                            !busy &&
                            ((m.role === "assistant" && i === messages.length - 1) ||
                              (m.role === "user" && i === messages.length - 1))
                              ? () => void retryLast()
                              : undefined
                          }
                          retryLabel={retryLabel(m.content.stop_reason)}
                          onEdit={
                            !busy && m.role === "user" && i === lastUserIndex
                              ? () => startEdit(m.content.text)
                              : undefined
                          }
                          getReport={
                            debugOn && !loading && m.role === "assistant"
                              ? () =>
                                  buildTurnReport({ title, status, equationCounter }, messages, i)
                              : undefined
                          }
                        />
                      );
                    })}
                    {pending && <PendingView pending={pending} />}
                    {error && (
                      <p role="alert" className="rounded bg-bad-soft px-3 py-2 text-sm text-bad">
                        {error}
                      </p>
                    )}
                  </div>
                )}
                <div ref={bottomRef} />
                {!atEnd && messages.length > 0 && (
                  <div className="pointer-events-none sticky bottom-2 flex justify-center">
                    <button
                      type="button"
                      onClick={jumpToEnd}
                      className="pointer-events-auto rounded-full border border-rule bg-raised px-3 py-1 text-xs shadow"
                    >
                      Jump to latest
                    </button>
                  </div>
                )}
                <p className="sr-only" role="status">
                  {pending
                    ? "Minerva is replying."
                    : messages.at(-1)?.role === "assistant"
                      ? "Reply ready."
                      : ""}
                </p>
              </div>

              <div className="mx-auto w-full max-w-3xl">
                {error && messages.length === 0 && (
                  <p role="alert" className="mb-2 rounded bg-bad-soft px-3 py-2 text-sm text-bad">
                    {error}
                  </p>
                )}
                {editing && (
                  <p className="mb-1 flex items-center gap-3 text-xs text-muted" role="status">
                    Editing your last message: sending replaces it and its reply.
                    <button
                      type="button"
                      onClick={cancelEdit}
                      className="text-accent hover:underline"
                    >
                      Cancel
                    </button>
                  </p>
                )}
                {!pending && <ContextMeter messages={messages} />}
                <Composer
                  key={`${accountId ?? "loading"}:${activeId ?? "new"}`}
                  draftKey={
                    accountId ? `minerva:draft:${accountId}:${activeId ?? "new"}` : undefined
                  }
                  disabled={loading || !status}
                  imagesEnabled={status?.images === true}
                  beforeSend={confirmCloud}
                  toolbar={
                    status?.providers ? (
                      <ModelPicker
                        status={status}
                        open={modelOpen}
                        onToggle={() => setModelOpen((o) => !o)}
                      />
                    ) : null
                  }
                  panel={
                    modelOpen && status ? (
                      <ModelSettingsPanel status={status} onClose={() => setModelOpen(false)} />
                    ) : null
                  }
                  busy={busy}
                  insertRequest={insertRequest}
                  referenceRequest={referenceRequest}
                  replaceRequest={replaceRequest}
                  onSend={submit}
                  onStop={() => void stop()}
                />
                <div className="flex items-center gap-4 py-1 text-xs text-muted">
                  <label className="flex items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={debugOn}
                      disabled={busy || loading}
                      onChange={(e) => {
                        setDebugOn(e.target.checked);
                        if (e.target.checked && activeId && messages.some((m) => m.content.usage))
                          void open(activeId, { keepError: true, full: true });
                      }}
                    />
                    Debug mode
                  </label>
                  {debugOn && !loading && (
                    <CopyButton
                      label="Copy debug report"
                      getText={() =>
                        buildDebugReport({
                          title,
                          messages,
                          status,
                          lastError,
                          replying: busy,
                          equationCounter,
                        })
                      }
                    />
                  )}
                </div>
                {debugOn && status?.params && status.params.editable.length > 0 && (
                  // Folded by default: on a phone the panel would otherwise fill the screen.
                  <details className="mt-1" data-testid="params-details">
                    <summary className="cursor-pointer text-xs text-muted">
                      Model parameters for the next turn
                      {Object.keys(paramOverrides).length > 0
                        ? ` (${Object.keys(paramOverrides).length} changed)`
                        : ""}
                    </summary>
                    <div className="mt-1">
                      <ParamsPanel
                        info={status.params}
                        value={paramOverrides}
                        onChange={setParamOverrides}
                      />
                    </div>
                  </details>
                )}
              </div>
            </section>
          </div>
        </FormulaActionsProvider>
      </MotionRunnerProvider>
    </InsertReferenceProvider>
  );
}

function appendText(p: Pending, delta: string): Pending {
  const last = p.items[p.items.length - 1];
  const items =
    last?.kind === "text"
      ? [...p.items.slice(0, -1), { kind: "text" as const, text: last.text + delta }]
      : [...p.items, { kind: "text" as const, text: delta }];
  return { ...p, items };
}

type SendMode = "new" | "retry" | "edit";

/** What had arrived when the user pressed Stop, kept on screen and marked as stopped. */
const STOPPED_ID = "stopped-";

function stoppedMessage(p: Pending, index: number): StoredMessage {
  const blocks: Block[] = p.items.map((item) =>
    item.kind === "card"
      ? { kind: "card", segments: [], card: item.card }
      : { kind: "text", segments: splitMath(item.text), card: null },
  );
  const text = p.items.flatMap((i) => (i.kind === "text" ? [i.text] : [])).join("\n\n");
  return {
    id: `${STOPPED_ID}${index}`,
    role: "assistant",
    created_at: new Date().toISOString(),
    content: { text, blocks, truncated: true, stop_reason: "stopped" },
  };
}

function EmptyState({ onPick, disabled }: { onPick: (t: string) => void; disabled: boolean }) {
  return (
    <div className="mx-auto mt-10 max-w-2xl text-center sm:mt-20">
      <h1 className="font-serif text-4xl tracking-tight">What are we working on?</h1>
      <p className="mx-auto mt-3 max-w-xl text-muted">
        Describe a problem. Minerva works through it with verified computation and a handbook of
        known formulas, and says plainly when it cannot verify something.
      </p>
      <ExampleCards onPick={onPick} disabled={disabled} />
    </div>
  );
}
