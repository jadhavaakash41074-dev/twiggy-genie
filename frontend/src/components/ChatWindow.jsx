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

const CRAVING_CHIPS = [
  { label: "🌶️ Spicy cravings", text: "Show me something spicy" },
  { label: "🧀 Cheesy", text: "I am craving something cheesy" },
  { label: "🥗 Light & healthy", text: "Light and healthy options" },
  { label: "🍰 Sweet tooth", text: "Show me desserts and sweets" },
  { label: "💰 Under Rs 300", text: "Budget meal under Rs 300" },
  { label: "✨ Surprise me", text: "Surprise me with something tasty" },
];

const FOLLOWUP_CHIPS = [
  { label: "💰 Cheaper options", text: "Show cheaper options" },
  { label: "🥬 Only veg", text: "Show only veg options" },
  { label: "🛒 Place my order", text: "Please preview my order so I can place it" },
];

const POPULAR_CATEGORIES = [
  { label: "🍚 Biryani", text: "Show me Biryani" },
  { label: "🥘 Dosa", text: "Show me Dosa" },
  { label: "🍕 Pizza", text: "Show me Pizza" },
  { label: "🍔 Burgers", text: "Show me Burgers" },
  { label: "🍛 Thali", text: "Show me Thali" },
  { label: "🍰 Desserts", text: "Show me Desserts" },
];

const SAFETY_GUARDS = [
  {
    icon: "🛡️",
    title: "Allergen guard",
    desc: "Blocks dishes containing your allergens in backend code.",
  },
  {
    icon: "💰",
    title: "Budget guard",
    desc: "Flags over-budget bills and asks before raising your limit.",
  },
  {
    icon: "✅",
    title: "Confirm before order",
    desc: "Always previews exact address, mobile, and total before placing.",
  },
];

function formatDisplayName(rawName) {
  const clean = String(rawName || "").trim();
  if (!clean || /^eval(\s+runner)?\s+user$/i.test(clean)) return "Guest";
  return clean;
}

function getTimeSuggestionLine() {
  const hour = new Date().getHours();
  if (hour >= 5 && hour < 11) {
    return "☀️ Good morning! Ready for warm idli, dosa, or a crisp breakfast?";
  }
  if (hour >= 11 && hour < 15) {
    return "🍛 Lunchtime! How about a hearty thali, biryani, or comforting bowl?";
  }
  if (hour >= 15 && hour < 18) {
    return "☕ Snack & chai time! Fancy crispy chaat, momos, or pav bhaji?";
  }
  if (hour >= 18 && hour < 23) {
    return "🍽️ Dinner time! Let Genie find something warm and delicious tonight.";
  }
  return "🌙 Late-night cravings? Let's find something light and comforting.";
}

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
    voice?.cancelAutoMic?.();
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
          <div className="welcome-hero" role="region" aria-label="Welcome to Twiggy Genie">
            <div className="floating-foods" aria-hidden="true">
              <span className="float-food f1">🍔</span>
              <span className="float-food f2">🍕</span>
              <span className="float-food f3">🍜</span>
              <span className="float-food f4">🌮</span>
              <span className="float-food f5">🍰</span>
            </div>
            <div className="welcome-hero-inner">
              <div className="welcome-eyebrow">
                🪔 Hi {formatDisplayName(user?.name)}!
                {user?.city ? ` • ${user.city}` : ""}
              </div>
              <h2 className="welcome-title">Hungry? Tell Genie your craving.</h2>
              <p className="welcome-time-line">{getTimeSuggestionLine()}</p>
              {weather && (
                <div className="weather-strip hero-weather">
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
              <div className="craving-grid">
                {CRAVING_CHIPS.map((c) => (
                  <button
                    key={c.label}
                    type="button"
                    className="craving-chip"
                    disabled={streaming}
                    onClick={() => submitMessage(c.text)}
                  >
                    {c.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="welcome-section">
            <div className="welcome-section-title">Popular categories</div>
            <div className="popular-cats-row">
              {POPULAR_CATEGORIES.map((cat) => (
                <button
                  key={cat.label}
                  type="button"
                  className="popular-cat-chip"
                  disabled={streaming}
                  onClick={() => submitMessage(cat.text)}
                >
                  {cat.label}
                </button>
              ))}
            </div>
          </div>

          <div className="welcome-section">
            <div className="welcome-section-title">How Genie keeps you safe</div>
            <div className="safety-cards-grid">
              {SAFETY_GUARDS.map((g) => (
                <div key={g.title} className="safety-mini-card">
                  <div className="safety-mini-icon" aria-hidden="true">{g.icon}</div>
                  <div className="safety-mini-title">{g.title}</div>
                  <div className="safety-mini-desc">{g.desc}</div>
                </div>
              ))}
            </div>
          </div>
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
                    user={user}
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
                    msg.streaming && !msg.content ? (
                      <span className="cooking-indicator">
                        <span className="cooking-pan" aria-hidden="true">🍳</span>{" "}
                        Cooking up options...
                      </span>
                    ) : (
                      <>
                        <SimpleMarkdown text={transliterateToRoman(msg.content)} />
                        {msg.streaming && <span className="typing-cursor" />}
                      </>
                    )
                  ) : (
                    transliterateToRoman(msg.content)
                  )}
                </div>
              )}
              {!streaming &&
                msg.role === "assistant" &&
                msg.id === lastAssistantId &&
                msg.toolSteps?.some((s) =>
                  ["search_restaurants", "search_dishes", "get_menu"].includes(s.tool) &&
                  Array.isArray(s.data) &&
                  s.data.length > 0
                ) && (
                  <div className="followup-chips">
                    {FOLLOWUP_CHIPS.map((c) => (
                      <button
                        key={c.label}
                        type="button"
                        className="suggestion-chip followup-chip"
                        onClick={() => submitMessage(c.text)}
                      >
                        {c.label}
                      </button>
                    ))}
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
        </div>
      )}

      {voice?.autoMicCountdown !== null && voice?.autoMicCountdown !== undefined && (
        <button
          type="button"
          className="auto-mic-countdown"
          onClick={() => voice?.cancelAutoMic?.()}
          aria-live="polite"
        >
          🎙️ Listening in {voice.autoMicCountdown}s… (tap to cancel)
        </button>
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
          onChange={(e) => {
            if (e.target.value) {
              voice?.pauseHandsFreeThisTurn?.();
            }
            setInput(e.target.value);
          }}
          onKeyDown={handleKeyDown}
          placeholder={
            voice?.processing
              ? "Understanding..."
              : voice?.listening
                ? "Listening... speak now!"
                : "Message Genie... (e.g. Show me veg dosa)"
          }
          disabled={streaming || Boolean(voice?.processing)}
        />
        <button
          type="button"
          className={`mic-btn ${voice?.listening ? "listening" : ""} ${voice?.processing ? "processing" : ""}`}
          disabled={streaming || Boolean(voice?.processing)}
          aria-label={
            voice?.processing
              ? "Understanding voice input"
              : voice?.listening
                ? "Stop listening"
                : "Start voice input"
          }
          aria-pressed={Boolean(voice?.listening)}
          title={
            voice?.processing
              ? "Understanding..."
              : !voice?.recognitionSupported
                ? "Voice works in Chrome"
                : voice?.listening
                  ? "Listening... click to stop"
                  : "Order by voice"
          }
          onClick={() => voice?.toggleListening?.()}
        >
          {voice?.processing ? "…" : voice?.listening ? "⏹" : "🎤"}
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
