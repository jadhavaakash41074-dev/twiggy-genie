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
    onFinalTranscript: (heard) => {
      setInterimText("");
      const roman = transliterateToRoman(heard || "").trim();
      if (roman && sendMessageRef.current) {
        sendMessageRef.current(roman);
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
          voice.speak(spokenText);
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
          voiceSpeakRef.current(notice);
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
      setCheckingAuth(false);
      return;
    }
    let cancelled = false;
    setCheckingAuth(true);
    Promise.all([fetchMe(token), fetchCart(token), fetchOrders(token)])
      .then(([meData, cartData, ordersData]) => {
        if (cancelled) return;
        const list = Array.isArray(ordersData) ? ordersData : [];
        for (const ord of list) {
          recordOrderStage(ord, { announceIfNew: false });
        }
        seenOrdersRef.current = true;
        setUser(meData);
        setCart(cartData);
        setOrders(list);
      })
      .catch(() => {
        if (!cancelled) {
          handleLogout();
        }
      })
      .finally(() => {
        if (!cancelled) setCheckingAuth(false);
      });
    return () => {
      cancelled = true;
    };
  }, [token, handleLogout, recordOrderStage]);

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

  // Poll active order every 5s until terminal state (DELIVERED / CANCELLED).
  const activeOrderCode = activeOrder?.order_code || "";
  const activeOrderStatus = activeOrder?.status || "";
  useEffect(() => {
    if (!token || !activeOrderCode || TERMINAL_STATUSES.has(activeOrderStatus)) {
      return undefined;
    }

    let cancelled = false;
    const timer = setInterval(async () => {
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
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [token, activeOrderCode, activeOrderStatus, recordOrderStage, handleLogout]);

  async function handleAuthenticated(newToken, { resetSession } = {}) {
    if (resetSession) {
      resetChat();
    }
    localStorage.setItem(TOKEN_KEY, newToken);
    setToken(newToken);
  }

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
  const userInitial = (user.name || "U").trim().charAt(0).toUpperCase();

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
            <span className="profile-name">{user.name || "Profile"}</span>
          </button>
          {user.city && <span className="profile-chip">📍 {user.city}</span>}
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
