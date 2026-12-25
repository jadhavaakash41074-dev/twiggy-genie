import React, { useEffect, useRef, useState } from "react";
import { fetchWeather } from "../api/client.js";
import { transliterateToRoman } from "../utils/transliterate.js";
import ResultCards from "./ResultCards.jsx";
import ToolTrace from "./ToolTrace.jsx";

const WEATHER_ICONS = {
  rain: "🌧️",
  thunderstorm: "⛈️",
  fog: "🌫️",
  cloudy: "☁️",
  clear: "☀️",
};

const SUGGESTIONS = [
  "Something spicy",
  "South Indian",
  "Biryani",
  "Light meal",
];

const BUDGET_CHIPS = [
  { label: "₹300", value: "300" },
  { label: "₹500", value: "500" },
  { label: "₹1000", value: "1000" },
  { label: "No limit", value: "No limit" },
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
      lower.includes("show menu") ||
      lower.includes("show the menu") ||
      lower.includes("poora menu") ||
      lower.includes("full menu") ||
      lower.includes("aur dishes") ||
      lower.includes("more dishes") ||
      lower.includes("haan confirm") ||
      lower.includes("yes, confirm") ||
      lower.includes("ruko") ||
      lower.includes("hold on") ||
      /^\d+$/.test(text) ||
      lower === "koi limit nahi" ||
      lower === "no limit"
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
  hasDeliveredOrder,
  streaming,
  error,
  onSend,
  onRetry,
  onAddDish,
  onPreviewDecision,
  onStartGroup,
  voice,
}) {
  const [input, setInput] = useState("");
  const [weather, setWeather] = useState(null);
  const scrollRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    if (!user?.city) {
      setWeather(null);
      return undefined;
    }
    fetchWeather(user.city).then((data) => {
      if (!cancelled) setWeather(data);
    });
    return () => {
      cancelled = true;
    };
  }, [user?.city]);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages, streaming]);

  // Wire live interim transcript from speech recognition into the input box (always Roman).
  useEffect(() => {
    if (voice && typeof voice.interimText === "string" && voice.listening) {
      setInput(transliterateToRoman(voice.interimText));
    }
  }, [voice?.interimText, voice?.listening]);

  function submitMessage(text) {
    const trimmed = transliterateToRoman(text.trim());
    if (!trimmed || streaming) return;
    voice?.stopSpeaking?.();
    voice?.stopListening?.();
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

  const lastAssistantId = (() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === "assistant") return messages[i].id;
    }
    return null;
  })();

  return (
    <section className="chat-panel">
      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 && (
          <>
            <div className="msg-row assistant">
              <div className="avatar" aria-hidden="true">
                🪔
              </div>
              <div className="bubble greeting-bubble">
                <p className="md-p">
                  <strong>Hi {user?.name || "there"}! 👋</strong>
                </p>
                <p className="md-p">
                  What are you craving today? I have{" "}
                  <strong>{user?.diet || "tasty"}</strong> options ready in{" "}
                  <strong>{user?.city || "your city"}</strong>.
                </p>
              </div>
            </div>
            {weather && (
              <div className="weather-strip">
                <span className="weather-chip">
                  {WEATHER_ICONS[weather.condition] || "🌤️"} {weather.city}{" "}
                  {weather.temperature}°C, {weather.condition}
                </span>
                <button
                  type="button"
                  className="suggestion-chip weather-suggest-btn"
                  disabled={streaming}
                  onClick={() =>
                    submitMessage(
                      `Suggest food based on the current weather in ${weather.city}`
                    )
                  }
                >
                  Suggest for this weather
                </button>
              </div>
            )}
          </>
        )}

        {messages.map((msg) => {
          const isSpeakingThis =
            voice?.speaking && msg.role === "assistant" && msg.id === lastAssistantId;
          return (
            <div key={msg.id} className={`msg-row ${msg.role}`}>
              {msg.role === "assistant" && (
                <div className={`avatar-wrap ${isSpeakingThis ? "speaking" : ""}`}>
                  <div className="avatar" aria-hidden="true">
                    🪔
                  </div>
                  {isSpeakingThis && (
                    <span className="voice-eq" aria-label="Genie is speaking">
                      <i />
                      <i />
                      <i />
                    </span>
                  )}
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
                    onStartGroup={onStartGroup}
                  />
                </>
              )}
              {(msg.content || msg.streaming) && (
                <div className="bubble">
                  {msg.role === "assistant" ? (
                    <>
                      <SimpleMarkdown text={transliterateToRoman(msg.content)} />
                      {msg.streaming && <span className="typing-cursor" />}
                    </>
                  ) : (
                    transliterateToRoman(msg.content)
                  )}
                </div>
              )}
            </div>
          </div>
          );
        })}
      </div>

      {(error || voice?.voiceError) && (
        <div className="chat-error-bar">
          <span>⚠️ {error || voice?.voiceError}</span>
          {error && onRetry ? (
            <button type="button" className="retry-btn" onClick={onRetry}>
              Retry
            </button>
          ) : voice?.voiceError ? (
            <button
              type="button"
              className="retry-btn"
              onClick={() => voice.setVoiceError("")}
            >
              OK
            </button>
          ) : null}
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
          <button
            type="button"
            className="suggestion-chip voice-chip"
            disabled={streaming}
            title={
              voice?.recognitionSupported
                ? "Click to order by voice"
                : "Voice works in Chrome"
            }
            onClick={() => voice?.startListening?.()}
          >
            🎤 Order by voice
          </button>
          {hasDeliveredOrder && (
            <button
              type="button"
              className="suggestion-chip usual-chip"
              disabled={streaming}
              onClick={() => submitMessage("Order my usual")}
            >
              ⭐ Order my usual
            </button>
          )}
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
          placeholder={
            voice?.listening
              ? "Listening... speak now!"
              : "Message Genie... (e.g. Show me veg dosa)"
          }
          disabled={streaming}
        />
        <button
          type="button"
          className={`mic-btn ${voice?.listening ? "listening" : ""}`}
          disabled={streaming}
          aria-label={voice?.listening ? "Stop listening" : "Start voice input"}
          aria-pressed={Boolean(voice?.listening)}
          title={
            !voice?.recognitionSupported
              ? "Voice works in Chrome"
              : voice?.listening
                ? "Listening... click to stop"
                : "Order by voice"
          }
          onClick={() => voice?.toggleListening?.()}
        >
          {voice?.listening ? "⏹" : "🎤"}
        </button>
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
