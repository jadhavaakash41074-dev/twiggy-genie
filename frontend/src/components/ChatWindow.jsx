import React, { useEffect, useRef, useState } from "react";
import ResultCards from "./ResultCards.jsx";
import ToolTrace from "./ToolTrace.jsx";

const SUGGESTIONS = [
  "Spicy kuch",
  "South Indian",
  "Biryani",
  "Halka khana",
];

const BUDGET_CHIPS = [
  { label: "₹300", value: "300" },
  { label: "₹500", value: "500" },
  { label: "₹1000", value: "1000" },
  { label: "Koi limit nahi", value: "Koi limit nahi" },
];

function extractLastCraving(messages) {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const m = messages[i];
    if (m.role !== "user") continue;
    const text = String(m.content || "").trim();
    const lower = text.toLowerCase();
    if (!text) continue;
    if (
      lower.includes("menu dikhao") ||
      lower.includes("poora menu") ||
      lower.includes("aur dishes") ||
      lower.includes("haan confirm") ||
      lower.includes("ruko") ||
      /^\d+$/.test(text) ||
      lower === "koi limit nahi"
    ) {
      continue;
    }
    return text;
  }
  return "";
}

function renderInline(text) {
  const parts = String(text).split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code key={idx} className="md-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    return part;
  });
}

function SimpleMarkdown({ text }) {
  if (!text) return null;
  const lines = String(text).split("\n");
  const blocks = [];
  let listItems = [];
  let listOrdered = false;

  const flushList = () => {
    if (listItems.length === 0) return;
    const ListTag = listOrdered ? "ol" : "ul";
    blocks.push(
      <ListTag key={`list-${blocks.length}`} className="md-list">
        {listItems.map((item, i) => (
          <li key={i}>{renderInline(item)}</li>
        ))}
      </ListTag>
    );
    listItems = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    const bulletMatch = line.match(/^[-*•]\s+(.*)$/);
    const numMatch = line.match(/^\d+\.\s+(.*)$/);

    if (bulletMatch) {
      if (listItems.length > 0 && listOrdered) flushList();
      listOrdered = false;
      listItems.push(bulletMatch[1]);
    } else if (numMatch) {
      if (listItems.length > 0 && !listOrdered) flushList();
      listOrdered = true;
      listItems.push(numMatch[1]);
    } else {
      flushList();
      if (line) {
        blocks.push(
          <p key={`p-${blocks.length}`} className="md-p">
            {renderInline(line)}
          </p>
        );
      }
    }
  }
  flushList();

  return <>{blocks}</>;
}

export default function ChatWindow({
  user,
  messages,
  streaming,
  error,
  onSend,
  onRetry,
  onAddDish,
  onPreviewDecision,
}) {
  const [input, setInput] = useState("");
  const scrollRef = useRef(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages, streaming]);

  function submitMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || streaming) return;
    setInput("");
    onSend(trimmed);
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitMessage(input);
    }
  }

  const restaurantMap = {};
  for (const m of messages) {
    for (const s of m.toolSteps || []) {
      if (s.tool === "search_restaurants" && Array.isArray(s.data)) {
        for (const r of s.data) {
          if (r?.id) restaurantMap[r.id] = r;
        }
      }
    }
  }
  const lastCraving = extractLastCraving(messages);
  const lastMsg = messages[messages.length - 1];
  const askingBudget =
    !streaming &&
    !user?.budget &&
    lastMsg?.role === "assistant" &&
    /kitne ke andar|budget/i.test(String(lastMsg.content || ""));

  return (
    <section className="chat-panel">
      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="msg-row assistant">
            <div className="avatar" aria-hidden="true">
              🪔
            </div>
            <div className="bubble greeting-bubble">
              <p className="md-p">
                <strong>Namaste {user?.name || "Foodie"}! 👋</strong>
              </p>
              <p className="md-p">
                Main Genie hoon —{" "}
                <strong>{user?.city || "aapki city"}</strong> mein{" "}
                <strong>{user?.diet || "tasty"}</strong> options ready hain.
                Aaj kya khane ka mann hai?
              </p>
            </div>
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} className={`msg-row ${msg.role}`}>
            {msg.role === "assistant" && (
              <div className="avatar" aria-hidden="true">
                🪔
              </div>
            )}
            <div style={{ minWidth: 0, maxWidth: "100%" }}>
              {msg.role === "assistant" && msg.toolSteps?.length > 0 && (
                <>
                  <ToolTrace steps={msg.toolSteps} />
                  <ResultCards
                    msgId={msg.id}
                    steps={msg.toolSteps}
                    restaurantMap={restaurantMap}
                    lastCraving={lastCraving}
                    streaming={streaming}
                    onSendMessage={onSend}
                    onAddDish={onAddDish}
                    onPreviewDecision={onPreviewDecision}
                  />
                </>
              )}
              {(msg.content || msg.streaming) && (
                <div className="bubble">
                  {msg.role === "assistant" ? (
                    <>
                      <SimpleMarkdown text={msg.content} />
                      {msg.streaming && <span className="typing-cursor" />}
                    </>
                  ) : (
                    msg.content
                  )}
                </div>
              )}
            </div>
          </div>
        ))}
      </div>

      {error && (
        <div className="chat-error-bar">
          <span>⚠️ {error}</span>
          {onRetry && (
            <button type="button" className="retry-btn" onClick={onRetry}>
              Retry
            </button>
          )}
        </div>
      )}

      {askingBudget && (
        <div className="suggestions">
          {BUDGET_CHIPS.map((b) => (
            <button
              key={b.value}
              type="button"
              className="suggestion-chip"
              disabled={streaming}
              onClick={() => submitMessage(b.value)}
            >
              {b.label}
            </button>
          ))}
        </div>
      )}

      {messages.length === 0 && (
        <div className="suggestions">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              type="button"
              className="suggestion-chip"
              disabled={streaming}
              onClick={() => submitMessage(s)}
            >
              {s}
            </button>
          ))}
        </div>
      )}

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          submitMessage(input);
        }}
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Message Genie... (e.g. Veg dosa dikhao)"
          disabled={streaming}
        />
        <button
          type="submit"
          className="send-btn"
          disabled={streaming || !input.trim()}
        >
          {streaming ? "..." : "Send"}
        </button>
      </form>
    </section>
  );
}
