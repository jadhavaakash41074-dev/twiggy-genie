import { useCallback, useEffect, useRef, useState } from "react";
import { streamAgentChat } from "../api/client.js";

const SESSION_KEY = "twiggy_session_id";
const MESSAGES_KEY = "twiggy_messages";
const ORDER_KEY = "twiggy_latest_order";

function parseOrderFromToolCalls(toolCalls) {
  if (!Array.isArray(toolCalls)) return null;
  for (let i = toolCalls.length - 1; i >= 0; i -= 1) {
    const tc = toolCalls[i];
    if (!["place_order", "track_order", "cancel_order"].includes(tc.tool)) {
      continue;
    }
    const summary = String(tc.result_summary || "");
    const match = summary.match(
      /Order\s+(TG-[A-Z0-9]+|#?\d+)\s+status=([A-Z_]+)(?:,\s*total=Rs\s*(\d+))?/
    );
    if (match) {
      const code = match[1].startsWith("TG-") ? match[1] : null;
      return {
        order_code: code || match[1],
        status: match[2],
        total: match[3] ? Number(match[3]) : null,
      };
    }
  }
  return null;
}

function loadJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

export function useChat({ token, onTurnComplete, onCartUpdate, onAuthError }) {
  const [sessionId, setSessionId] = useState(
    () => localStorage.getItem(SESSION_KEY) || ""
  );
  const [messages, setMessages] = useState(() => loadJson(MESSAGES_KEY, []));
  const [latestOrder, setLatestOrder] = useState(() => loadJson(ORDER_KEY, null));
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState("");
  const lastPromptRef = useRef("");
  const abortRef = useRef(null);
  const streamingRef = useRef(false);

  useEffect(() => {
    if (sessionId) {
      localStorage.setItem(SESSION_KEY, sessionId);
    } else {
      localStorage.removeItem(SESSION_KEY);
    }
  }, [sessionId]);

  useEffect(() => {
    const persisted = messages.map((m) => ({
      ...m,
      streaming: false,
    }));
    localStorage.setItem(MESSAGES_KEY, JSON.stringify(persisted));
  }, [messages]);

  useEffect(() => {
    if (latestOrder) {
      localStorage.setItem(ORDER_KEY, JSON.stringify(latestOrder));
    } else {
      localStorage.removeItem(ORDER_KEY);
    }
  }, [latestOrder]);

  const resetChat = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setSessionId("");
    setMessages([]);
    setLatestOrder(null);
    setError("");
    streamingRef.current = false;
    setStreaming(false);
    localStorage.removeItem(SESSION_KEY);
    localStorage.removeItem(MESSAGES_KEY);
    localStorage.removeItem(ORDER_KEY);
  }, []);

  const sendMessage = useCallback(
    async (text, { viaVoice = false } = {}) => {
      if (!token || !text.trim() || streamingRef.current) return;
      const trimmed = text.trim();
      lastPromptRef.current = trimmed;
      setError("");
      streamingRef.current = true;
      setStreaming(true);

      const userMsg = {
        id: `u-${Date.now()}`,
        role: "user",
        content: trimmed,
      };
      const assistantId = `a-${Date.now() + 1}`;
      const assistantMsg = {
        id: assistantId,
        role: "assistant",
        content: "",
        toolSteps: [],
        streaming: true,
      };

      setMessages((prev) => [...prev, userMsg, assistantMsg]);

      const controller = new AbortController();
      abortRef.current = controller;
      let sawTerminalEvent = false;

      try {
        await streamAgentChat({
          token,
          message: trimmed,
          sessionId: sessionId || undefined,
          viaVoice,
          signal: controller.signal,
          onEvent: (event) => {
            if (event.type === "tool_start") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? {
                        ...m,
                        toolSteps: [
                          ...(m.toolSteps || []),
                          {
                            tool: event.tool,
                            args: event.args,
                            status: "running",
                            summary: "",
                          },
                        ],
                      }
                    : m
                )
              );
            } else if (event.type === "tool_result") {
              if (
                onCartUpdate &&
                ["add_to_cart", "view_cart", "set_cart_quantity", "clear_cart"].includes(
                  event.tool
                ) &&
                event.data &&
                typeof event.data === "object" &&
                Array.isArray(event.data.items) &&
                typeof event.data.total === "number"
              ) {
                onCartUpdate(event.data);
              }
              setMessages((prev) =>
                prev.map((m) => {
                  if (m.id !== assistantId) return m;
                  const steps = [...(m.toolSteps || [])];
                  for (let i = steps.length - 1; i >= 0; i -= 1) {
                    if (steps[i].tool === event.tool && steps[i].status === "running") {
                      steps[i] = {
                        ...steps[i],
                        status: "done",
                        summary: event.summary || "",
                        data: event.data ?? steps[i].data ?? null,
                        hasMore:
                          typeof event.has_more === "boolean"
                            ? event.has_more
                            : steps[i].hasMore ?? false,
                      };
                      break;
                    }
                  }
                  return { ...m, toolSteps: steps };
                })
              );
            } else if (event.type === "token") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? { ...m, content: `${m.content}${event.text || ""}` }
                    : m
                )
              );
            } else if (event.type === "done") {
              sawTerminalEvent = true;
              if (event.session_id) {
                setSessionId(event.session_id);
              }
              const parsedOrder = parseOrderFromToolCalls(event.tool_calls);
              if (parsedOrder) {
                setLatestOrder(parsedOrder);
              }
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? {
                        ...m,
                        content: event.reply ?? m.content,
                        spoken: event.spoken || "",
                        streaming: false,
                      }
                    : m
                )
              );
            } else if (event.type === "error") {
              sawTerminalEvent = true;
              setError(event.message || "Something went wrong. Please try again.");
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, streaming: false } : m
                )
              );
            }
          },
        });
        if (!sawTerminalEvent) {
          // Stream closed unexpectedly (EOF before done/error): keep partial text & reconcile in finally.
          setError("Connection interrupted. Checking your latest cart and order...");
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        if (err.status === 401 && onAuthError) {
          onAuthError();
          return;
        }
        setError(
          err.message ||
            "Connection dropped. Refreshing your cart and latest order..."
        );
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, streaming: false } : m
          )
        );
      } finally {
        abortRef.current = null;
        streamingRef.current = false;
        setStreaming(false);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId && m.streaming ? { ...m, streaming: false } : m
          )
        );
        if (onTurnComplete) {
          onTurnComplete();
        }
      }
    },
    [token, sessionId, onTurnComplete, onCartUpdate, onAuthError]
  );

  const retryLast = useCallback(() => {
    if (lastPromptRef.current && !streaming) {
      sendMessage(lastPromptRef.current);
    }
  }, [sendMessage, streaming]);

  const markPreviewDecision = useCallback((msgId, stepIdx, decision) => {
    setMessages((prev) =>
      prev.map((m) => {
        if (m.id !== msgId) return m;
        const steps = [...(m.toolSteps || [])];
        if (steps[stepIdx]) {
          steps[stepIdx] = { ...steps[stepIdx], decision };
        }
        return { ...m, toolSteps: steps };
      })
    );
  }, []);

  const pushGenieNotice = useCallback((content) => {
    if (!content) return;
    setMessages((prev) => [
      ...prev,
      {
        id: `n-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        role: "assistant",
        content,
        toolSteps: [],
        streaming: false,
      },
    ]);
  }, []);

  return {
    sessionId,
    messages,
    latestOrder,
    streaming,
    error,
    sendMessage,
    retryLast,
    resetChat,
    markPreviewDecision,
    pushGenieNotice,
  };
}
