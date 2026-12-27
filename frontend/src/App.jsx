import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  addToCartApi,
  cancelOrderApi,
  clearCartApi,
  createGroupApi,
  fetchCart,
  fetchMe,
  fetchOrderByRef,
  fetchOrders,
  joinGroupApi,
  setCartQuantityApi,
} from "./api/client.js";
import AuthScreen from "./components/AuthScreen.jsx";
import CartPanel from "./components/CartPanel.jsx";
import ChatWindow from "./components/ChatWindow.jsx";
import GroupPanel from "./components/GroupPanel.jsx";
import ProfileModal from "./components/ProfileModal.jsx";
import { useChat } from "./hooks/useChat.js";
import { useVoice } from "./hooks/useVoice.js";
import { transliterateToRoman } from "./utils/transliterate.js";
import { correctVoiceTranscript } from "./utils/voiceCorrect.js";
import { normalizeMobilesPlainDigits } from "./utils/voiceSelect.js";

const TOKEN_KEY = "twiggy_token";
const ANNOUNCED_KEY = "twiggy_announced_stages";
const TERMINAL_STATUSES = new Set(["DELIVERED", "CANCELLED"]);
const POLL_INTERVAL_MS = 5000;

const STAGE_CHAT_MESSAGES = {
  ACCEPTED: (code) => `✅ Your order has been accepted! (${code})`,
  PREPARING: (code) => `🍳 Your food is being prepared! (${code})`,
  OUT_FOR_DELIVERY: (code) => `🛵 Your order is on its way! (${code})`,
  DELIVERED: (code) => `🎉 Delivered. Enjoy your meal! (${code})`,
  CANCELLED: (code) => `✖️ Your order has been cancelled. (${code})`,
};

function loadAnnouncedMap() {
  try {
    const raw = localStorage.getItem(ANNOUNCED_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function saveAnnouncedMap(map) {
  try {
    localStorage.setItem(ANNOUNCED_KEY, JSON.stringify(map));
  } catch {
    // ignore storage errors
  }
}

function friendlyReorderError(message) {
  const raw = String(message || "Could not reorder.");
  const lower = raw.toLowerCase();
  if (lower.includes("closed")) {
    return "This restaurant is currently closed. Please try again later.";
  }
  if (lower.includes("allergen")) {
    return `This dish is no longer safe for you — ${raw}`;
  }
  if (lower.includes("diet")) {
    return `This dish does not match your diet — ${raw}`;
  }
  if (lower.includes("another restaurant")) {
    return "Your cart has items from another restaurant. Please clear your cart first.";
  }
  return `Could not reorder: ${raw}`;
}

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) || "");
  const [user, setUser] = useState(null);
  const [cart, setCart] = useState({ items: [], total: 0, restaurant_id: null });
  const [orders, setOrders] = useState([]);
  const [checkingAuth, setCheckingAuth] = useState(Boolean(localStorage.getItem(TOKEN_KEY)));
  const [bootError, setBootError] = useState("");
  const [bootAttempt, setBootAttempt] = useState(0);
  const pendingInitialMessageRef = useRef("");
  const [clearingCart, setClearingCart] = useState(false);
  const [mobileCartOpen, setMobileCartOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [interimText, setInterimText] = useState("");
  const [activeGroup, setActiveGroup] = useState(null);
  const [joinCode, setJoinCode] = useState(() => {
    try {
      const code = new URLSearchParams(window.location.search).get("group");
      return code ? code.trim().toUpperCase() : "";
    } catch {
      return "";
    }
  });
  const [joinName, setJoinName] = useState("");
  const [joinError, setJoinError] = useState("");
  const [joining, setJoining] = useState(false);

  // Restore saved guest session if landing directly on /?group=GRP-XXXX.
  useEffect(() => {
    if (!joinCode) return;
    try {
      const raw = localStorage.getItem(`twiggy_group_${joinCode}`);
      if (raw) {
        const saved = JSON.parse(raw);
        if (saved?.code) {
          setActiveGroup(saved);
          setJoinCode("");
        }
      }
    } catch {
      // ignore storage errors
    }
  }, [joinCode]);

  async function handleStartGroup(restaurantId) {
    if (!token) return;
    try {
      const res = await createGroupApi(token, restaurantId);
      const sess = {
        code: res.code,
        isHost: true,
        memberId: res.host_member_id,
        guestToken: "",
      };
      localStorage.setItem(`twiggy_group_${res.code}`, JSON.stringify(sess));
      setActiveGroup(sess);
    } catch (err) {
      window.alert(err.message || "Could not start group order.");
    }
  }

  async function handleJoinGroupSubmit(e) {
    e.preventDefault();
    if (!joinName.trim()) return;
    setJoinError("");
    setJoining(true);
    try {
      const res = await joinGroupApi(joinCode, joinName.trim());
      const sess = {
        code: res.group_code,
        isHost: false,
        memberId: res.member_id,
        guestToken: res.guest_token,
      };
      localStorage.setItem(`twiggy_group_${res.group_code}`, JSON.stringify(sess));
      setActiveGroup(sess);
      setJoinCode("");
    } catch (err) {
      setJoinError(err.message || "Could not join group order.");
    } finally {
      setJoining(false);
    }
  }

  const announcedRef = useRef(loadAnnouncedMap());
  const seenOrdersRef = useRef(false);
  const sendMessageRef = useRef(null);
  const wasStreamingRef = useRef(false);

  const voice = useVoice({
    token,
    onFinalTranscript: (heard) => {
      setInterimText("");
      const corrected = normalizeMobilesPlainDigits(
        correctVoiceTranscript(heard || "").trim()
      ).trim();
      if (corrected && sendMessageRef.current) {
        sendMessageRef.current(corrected, { viaVoice: true });
      }
    },
    onInterimTranscript: (text) => setInterimText(transliterateToRoman(text || "")),
  });

  const handleLogout = useCallback(() => {
    voice.stopListening();
    voice.stopSpeaking();
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem("twiggy_session_id");
    localStorage.removeItem("twiggy_messages");
    localStorage.removeItem("twiggy_latest_order");
    localStorage.removeItem(ANNOUNCED_KEY);
    announcedRef.current = {};
    seenOrdersRef.current = false;
    setToken("");
    setUser(null);
    setCart({ items: [], total: 0, restaurant_id: null });
    setOrders([]);
    setMobileCartOpen(false);
  }, [voice.stopListening, voice.stopSpeaking]);

  const refreshAllRef = useRef(null);

  const {
    messages,
    latestOrder,
    streaming,
    error,
    sendMessage,
    retryLast,
    resetChat,
    markPreviewDecision,
    pushGenieNotice,
  } = useChat({
    token,
    onTurnComplete: () => refreshAllRef.current && refreshAllRef.current(token),
    onCartUpdate: (cartData) => setCart(cartData),
    onAuthError: handleLogout,
  });

  sendMessageRef.current = sendMessage;

  // Speak Genie's short spoken summary only after a live streaming turn finishes.
  useEffect(() => {
    const justFinished = wasStreamingRef.current && !streaming;
    wasStreamingRef.current = streaming;
    if (!justFinished || !voice.voiceEnabled) return;
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === "assistant") {
        const spokenText =
          messages[i].spoken || String(messages[i].content || "").slice(0, 200);
        if (spokenText) {
          voice.speak(spokenText, {
            allowAutoMic: true,
            replyText: String(messages[i].content || ""),
          });
        }
        break;
      }
    }
  }, [streaming, messages, voice.voiceEnabled, voice.speak]);

  const voiceSpeakRef = useRef(voice.speak);
  voiceSpeakRef.current = voice.speak;

  const recordOrderStage = useCallback(
    (order, { announceIfNew = true } = {}) => {
      if (!order) return;
      const code = order.order_code || String(order.id);
      const status = order.status;
      if (!code || !status) return;

      const prevStatus = announcedRef.current[code];
      if (prevStatus === status) return;

      announcedRef.current[code] = status;
      saveAnnouncedMap(announcedRef.current);

      if (announceIfNew && prevStatus && STAGE_CHAT_MESSAGES[status]) {
        const notice = STAGE_CHAT_MESSAGES[status](code);
        pushGenieNotice(notice);
        if (voiceSpeakRef.current) {
          voiceSpeakRef.current(notice, { allowAutoMic: false });
        }
      }
    },
    [pushGenieNotice]
  );

  const refreshCart = useCallback(
    async (activeToken = token) => {
      if (!activeToken) return;
      try {
        const [cartData, meData, ordersData] = await Promise.all([
          fetchCart(activeToken),
          fetchMe(activeToken),
          fetchOrders(activeToken),
        ]);
        setCart(cartData);
        setUser(meData);
        const list = Array.isArray(ordersData) ? ordersData : [];
        const allowAnnounce = seenOrdersRef.current;
        for (const ord of list) {
          recordOrderStage(ord, { announceIfNew: allowAnnounce });
        }
        seenOrdersRef.current = true;
        setOrders(list);
      } catch {
        // Non-fatal; refreshes again on next turn or poll.
      }
    },
    [token, recordOrderStage]
  );

  refreshAllRef.current = refreshCart;

  useEffect(() => {
    if (!token) {
      setBootError("");
      setCheckingAuth(false);
      return undefined;
    }

    let cancelled = false;
    let retryTimer = null;
    const BACKOFF_MS = [2000, 5000, 10000];

    const sleepWithCancel = (ms) =>
      new Promise((resolve) => {
        retryTimer = setTimeout(resolve, ms);
      });

    const loadSession = async () => {
      setBootError("");
      setCheckingAuth(true);

      let meData = null;
      for (let attempt = 0; attempt <= BACKOFF_MS.length; attempt += 1) {
        try {
          meData = await fetchMe(token);
          break;
        } catch (err) {
          if (cancelled) return;
          // Logout ONLY on HTTP 401 from fetchMe.
          if (err?.status === 401) {
            handleLogout();
            setCheckingAuth(false);
            return;
          }
          if (attempt < BACKOFF_MS.length) {
            await sleepWithCancel(BACKOFF_MS[attempt]);
            if (cancelled) return;
            continue;
          }
          // Retries exhausted: keep token, show friendly retry UI (do NOT logout).
          setBootError("Twiggy Genie is taking a little longer to wake up. Please try again.");
          setCheckingAuth(false);
          return;
        }
      }

      if (cancelled || !meData) return;

      // fetchMe succeeded — cart/orders failures must NOT log the user out.
      const [cartRes, ordersRes] = await Promise.allSettled([
        fetchCart(token),
        fetchOrders(token),
      ]);
      if (cancelled) return;

      if (cartRes.status === "fulfilled" && cartRes.value) {
        setCart(cartRes.value);
      }
      if (ordersRes.status === "fulfilled") {
        const list = Array.isArray(ordersRes.value) ? ordersRes.value : [];
        for (const ord of list) {
          recordOrderStage(ord, { announceIfNew: false });
        }
        seenOrdersRef.current = true;
        setOrders(list);
      } else {
        seenOrdersRef.current = true;
      }
      setUser(meData);
      setCheckingAuth(false);
    };

    loadSession();
    return () => {
      cancelled = true;
      if (retryTimer) clearTimeout(retryTimer);
    };
  }, [token, bootAttempt, handleLogout, recordOrderStage]);

  const activeOrder = useMemo(() => {
    const live = orders.find((o) => !TERMINAL_STATUSES.has(o.status));
    if (live) return live;
    if (
      latestOrder &&
      latestOrder.order_code &&
      !TERMINAL_STATUSES.has(latestOrder.status)
    ) {
      const matched = orders.find((o) => o.order_code === latestOrder.order_code);
      if (matched) return TERMINAL_STATUSES.has(matched.status) ? null : matched;
    }
    return null;
  }, [orders, latestOrder]);

  const pastOrders = useMemo(() => {
    const activeCode = activeOrder?.order_code;
    return orders.filter((o) => o.order_code !== activeCode);
  }, [orders, activeOrder]);

  const hasDeliveredOrder = useMemo(
    () => orders.some((o) => o.status === "DELIVERED"),
    [orders]
  );

  // Poll active order every 5s when visible (30s when tab hidden) until terminal state.
  const activeOrderCode = activeOrder?.order_code || "";
  const activeOrderStatus = activeOrder?.status || "";
  useEffect(() => {
    if (!token || !activeOrderCode || TERMINAL_STATUSES.has(activeOrderStatus)) {
      return undefined;
    }

    let cancelled = false;
    let timer = null;
    const HIDDEN_POLL_INTERVAL_MS = 30000;

    const pollOnce = async () => {
      try {
        const updated = await fetchOrderByRef(token, activeOrderCode);
        if (cancelled || !updated) return;
        recordOrderStage(updated, { announceIfNew: true });
        setOrders((prev) => {
          const exists = prev.some((o) => o.order_code === updated.order_code);
          if (!exists) return [updated, ...prev];
          return prev.map((o) =>
            o.order_code === updated.order_code ? updated : o
          );
        });
      } catch (err) {
        if (err?.status === 401) {
          handleLogout();
        }
      }
    };

    const schedule = () => {
      if (cancelled) return;
      const delay = document.hidden ? HIDDEN_POLL_INTERVAL_MS : POLL_INTERVAL_MS;
      timer = setTimeout(async () => {
        if (cancelled) return;
        await pollOnce();
        schedule();
      }, delay);
    };

    const handleVisibility = () => {
      if (timer) clearTimeout(timer);
      if (!document.hidden && !cancelled) {
        pollOnce().finally(schedule);
      } else {
        schedule();
      }
    };

    schedule();
    document.addEventListener("visibilitychange", handleVisibility);

    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [token, activeOrderCode, activeOrderStatus, recordOrderStage, handleLogout]);

  async function handleAuthenticated(newToken, { resetSession, initialMessage = "" } = {}) {
    if (resetSession) {
      voice.stopListening();
      voice.stopSpeaking();
      resetChat();
      localStorage.removeItem(ANNOUNCED_KEY);
      announcedRef.current = {};
      seenOrdersRef.current = false;
      setUser(null);
      setCart({ items: [], total: 0, restaurant_id: null });
      setOrders([]);
      setBootError("");
    }
    pendingInitialMessageRef.current = initialMessage ? String(initialMessage).trim() : "";
    localStorage.setItem(TOKEN_KEY, newToken);
    setToken(newToken);
  }

  // Send craving clicked on login page once the fresh demo session finishes booting.
  useEffect(() => {
    if (!token || !user || checkingAuth || !pendingInitialMessageRef.current) return;
    if (messages.length > 0 || streaming) return;
    const firstMsg = pendingInitialMessageRef.current;
    pendingInitialMessageRef.current = "";
    if (sendMessageRef.current) {
      sendMessageRef.current(firstMsg);
    }
  }, [token, user, checkingAuth, messages.length, streaming]);

  async function handleAddDish(dishId) {
    if (!token) throw new Error("Please login again.");
    try {
      const updated = await addToCartApi(token, dishId, 1);
      setCart(updated);
    } catch (err) {
      if (err.status === 401) {
        handleLogout();
      }
      throw err;
    }
  }

  async function handleSetQuantity(dishId, quantity) {
    if (!token) return;
    try {
      const updated = await setCartQuantityApi(token, dishId, quantity);
      setCart(updated);
    } catch (err) {
      if (err.status === 401) {
        handleLogout();
      }
      throw err;
    }
  }

  async function handleClearCart() {
    if (!token) return;
    setClearingCart(true);
    try {
      await clearCartApi(token);
      setCart({ items: [], total: 0, restaurant_id: null });
    } finally {
      setClearingCart(false);
    }
  }

  async function handleCancelOrder(orderCode) {
    if (!token) return;
    try {
      const updated = await cancelOrderApi(token, orderCode);
      recordOrderStage(updated, { announceIfNew: true });
      setOrders((prev) =>
        prev.map((o) => (o.order_code === updated.order_code ? updated : o))
      );
    } catch (err) {
      if (err.status === 401) {
        handleLogout();
      }
      throw err;
    }
  }

  async function handleReorder(order) {
    if (!token) throw new Error("Please login again.");
    const items = order?.items || [];
    if (items.length === 0) {
      throw new Error("No items found in this order.");
    }
    let lastCart = null;
    for (const item of items) {
      try {
        lastCart = await addToCartApi(token, item.dish_id, item.quantity || 1);
      } catch (err) {
        if (err.status === 401) {
          handleLogout();
        }
        throw new Error(friendlyReorderError(err.message));
      }
    }
    if (lastCart) {
      setCart(lastCart);
    } else {
      await refreshCart(token);
    }
  }

  if (checkingAuth) {
    return (
      <div className="auth-shell">
        <div className="food-pill">🪔 Getting Twiggy Genie ready...</div>
      </div>
    );
  }

  if (token && !user && bootError) {
    return (
      <div className="auth-shell">
        <div className="auth-card" style={{ textAlign: "center" }}>
          <div className="food-pill">🪔 Twiggy Genie</div>
          <p style={{ margin: "1rem 0", color: "var(--text-muted, #5c4a3d)" }}>
            {bootError}
          </p>
          <button
            type="button"
            className="submit-btn"
            onClick={() => setBootAttempt((n) => n + 1)}
          >
            Try again
          </button>
          <button
            type="button"
            className="icon-btn"
            style={{ marginTop: "0.75rem" }}
            onClick={handleLogout}
          >
            Sign in with a different account
          </button>
        </div>
      </div>
    );
  }

  if (!token || !user) {
    return (
      <>
        <AuthScreen onAuthenticated={handleAuthenticated} />
        {joinCode && !activeGroup && (
          <div className="modal-backdrop">
            <div className="modal-card" role="dialog" aria-modal="true" aria-label="Join group order">
              <div className="modal-header">
                <h3>👥 Join Group Order {joinCode}</h3>
                <button type="button" className="icon-btn" onClick={() => setJoinCode("")}>
                  Close
                </button>
              </div>
              <form className="form-stack" onSubmit={handleJoinGroupSubmit}>
                <div className="field">
                  <label htmlFor="guest-name-input">Your name</label>
                  <input
                    id="guest-name-input"
                    type="text"
                    value={joinName}
                    onChange={(e) => setJoinName(e.target.value)}
                    placeholder="Enter your name"
                    required
                  />
                </div>
                {joinError && <div className="auth-error">{joinError}</div>}
                <button type="submit" className="submit-btn" disabled={joining}>
                  {joining ? "Joining..." : "Join group"}
                </button>
              </form>
            </div>
          </div>
        )}
        {activeGroup && (
          <GroupPanel
            code={activeGroup.code}
            token={token}
            user={user}
            onUserUpdated={(updated) => setUser(updated)}
            isHost={Boolean(activeGroup.isHost)}
            memberId={activeGroup.memberId}
            guestToken={activeGroup.guestToken || ""}
            onClose={() => setActiveGroup(null)}
          />
        )}
      </>
    );
  }

  const cartItemCount = (cart.items || []).reduce((sum, i) => sum + (i.quantity || 0), 0);
  const displayName =
    !user.name || /^eval(\s+runner)?\s+user$/i.test(String(user.name).trim())
      ? "Guest"
      : user.name;
  const userInitial = displayName.trim().charAt(0).toUpperCase();

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="header-brand">
          <div className="brand-mark">🪔</div>
          <div className="brand-name">Twiggy Genie</div>
        </div>

        <div className="profile-chips">
          <button
            type="button"
            className="profile-trigger"
            onClick={() => setProfileOpen(true)}
            title="Edit profile"
          >
            <span className="profile-avatar-initial">{userInitial}</span>
            <span className="profile-name">{displayName}</span>
          </button>
          {user.city ? (
            <span className="profile-chip">📍 {user.city}</span>
          ) : (
            <button
              type="button"
              className="profile-chip clickable-chip"
              onClick={() => setProfileOpen(true)}
            >
              📍 City not set
            </button>
          )}
          {user.diet && <span className="profile-chip diet">🥬 {user.diet}</span>}
          {user.allergens?.length > 0 && (
            <span className="profile-chip allergen">
              ⚠️ No {user.allergens.join(", ")}
            </span>
          )}
          {user.budget ? (
            <span className="profile-chip budget">💰 ₹{user.budget}</span>
          ) : (
            <button
              type="button"
              className="profile-chip budget clickable-chip"
              onClick={() => setProfileOpen(true)}
            >
              💰 Set budget
            </button>
          )}
        </div>

        <div className="header-actions">
          <button
            type="button"
            className={`icon-btn speaker-toggle ${voice.voiceEnabled ? "on" : ""}`}
            onClick={voice.toggleVoiceEnabled}
            aria-pressed={voice.voiceEnabled}
            title={
              voice.synthesisSupported
                ? `${voice.activeVoiceLabel} — toggle spoken replies`
                : "Voice output is not available in this browser"
            }
          >
            {voice.voiceEnabled ? "🔊 Voice on" : "🔇 Voice off"}
          </button>
          {voice.voiceEnabled && voice.recognitionSupported && (
            <button
              type="button"
              className={`icon-btn hands-free-toggle ${voice.handsFreeEnabled ? "on" : ""}`}
              onClick={voice.toggleHandsFreeEnabled}
              aria-pressed={voice.handsFreeEnabled}
              title="Automatically listen 5 seconds after Genie finishes a question"
            >
              {voice.handsFreeEnabled ? "🎙️ Hands-free on" : "🎙️ Hands-free off"}
            </button>
          )}
          <button
            type="button"
            className="icon-btn mobile-cart-toggle"
            onClick={() => setMobileCartOpen(true)}
          >
            🧺 Cart
            {cartItemCount > 0 && (
              <span className="cart-badge">{cartItemCount}</span>
            )}
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => {
              voice.stopSpeaking();
              voice.stopListening();
              resetChat();
            }}
          >
            New chat
          </button>
          <button type="button" className="icon-btn" onClick={handleLogout}>
            Logout
          </button>
        </div>
      </header>

      <main className="workspace">
        <ChatWindow
          user={user}
          messages={messages}
          hasDeliveredOrder={hasDeliveredOrder}
          streaming={streaming}
          error={error}
          onSend={sendMessage}
          onRetry={retryLast}
          onAddDish={handleAddDish}
          onPreviewDecision={markPreviewDecision}
          onStartGroup={handleStartGroup}
          voice={{ ...voice, interimText }}
        />
        <CartPanel
          cart={cart}
          userBudget={user.budget}
          activeOrder={activeOrder}
          pastOrders={pastOrders}
          orderCount={orders.length}
          onSetQuantity={handleSetQuantity}
          onClearCart={handleClearCart}
          onCancelOrder={handleCancelOrder}
          onReorder={handleReorder}
          clearing={clearingCart}
          mobileOpen={mobileCartOpen}
          onCloseMobile={() => setMobileCartOpen(false)}
        />
      </main>

      {cart.items?.length > 0 && !mobileCartOpen && (
        <button
          type="button"
          className="sticky-cart-bar"
          onClick={() => setMobileCartOpen(true)}
          aria-label="Open cart"
        >
          <span className="sticky-cart-info">
            🛒 {cart.item_count || cart.items.reduce((s, i) => s + (i.quantity || 1), 0)} item(s) •{" "}
            <strong>₹{cart.total}</strong>
          </span>
          {user.budget > 0 && (
            <span className="sticky-cart-budget">
              <span
                className={`sticky-cart-budget-fill ${cart.total > user.budget ? "over" : "under"}`}
                style={{ width: `${Math.min(100, Math.round((cart.total / user.budget) * 100))}%` }}
              />
            </span>
          )}
          <span className="sticky-cart-cta">View cart ▸</span>
        </button>
      )}

      {profileOpen && (
        <ProfileModal
          token={token}
          user={user}
          orders={orders}
          onReorder={handleReorder}
          onSaved={(updatedUser) => {
            setUser(updatedUser);
            refreshCart(token);
          }}
          onClose={() => setProfileOpen(false)}
        />
      )}

      {joinCode && !activeGroup && (
        <div className="modal-backdrop">
          <div className="modal-card" role="dialog" aria-modal="true" aria-label="Join group order">
            <div className="modal-header">
              <h3>👥 Join Group Order {joinCode}</h3>
              <button type="button" className="icon-btn" onClick={() => setJoinCode("")}>
                Close
              </button>
            </div>
            <form className="form-stack" onSubmit={handleJoinGroupSubmit}>
              <div className="field">
                <label htmlFor="guest-name-auth">Your name</label>
                <input
                  id="guest-name-auth"
                  type="text"
                  value={joinName}
                  onChange={(e) => setJoinName(e.target.value)}
                  placeholder="Enter your name"
                  required
                />
              </div>
              {joinError && <div className="auth-error">{joinError}</div>}
              <button type="submit" className="submit-btn" disabled={joining}>
                {joining ? "Joining..." : "Join group"}
              </button>
            </form>
          </div>
        </div>
      )}

      {activeGroup && (
        <GroupPanel
          code={activeGroup.code}
          token={token}
          user={user}
          onUserUpdated={(updated) => setUser(updated)}
          isHost={Boolean(activeGroup.isHost)}
          memberId={activeGroup.memberId}
          guestToken={activeGroup.guestToken || ""}
          onClose={() => setActiveGroup(null)}
        />
      )}
    </div>
  );
}
