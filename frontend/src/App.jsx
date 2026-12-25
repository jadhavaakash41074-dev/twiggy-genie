import React, { useCallback, useEffect, useState } from "react";
import {
  addToCartApi,
  clearCartApi,
  fetchCart,
  fetchMe,
  fetchOrders,
  setCartQuantityApi,
} from "./api/client.js";
import AuthScreen from "./components/AuthScreen.jsx";
import CartPanel from "./components/CartPanel.jsx";
import ChatWindow from "./components/ChatWindow.jsx";
import ProfileModal from "./components/ProfileModal.jsx";
import { useChat } from "./hooks/useChat.js";

const TOKEN_KEY = "twiggy_token";

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) || "");
  const [user, setUser] = useState(null);
  const [cart, setCart] = useState({ items: [], total: 0, restaurant_id: null });
  const [checkingAuth, setCheckingAuth] = useState(Boolean(localStorage.getItem(TOKEN_KEY)));
  const [clearingCart, setClearingCart] = useState(false);
  const [mobileCartOpen, setMobileCartOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [orderCount, setOrderCount] = useState(0);

  const refreshCart = useCallback(async (activeToken = token) => {
    if (!activeToken) return;
    try {
      const [cartData, meData, ordersData] = await Promise.all([
        fetchCart(activeToken),
        fetchMe(activeToken),
        fetchOrders(activeToken),
      ]);
      setCart(cartData);
      setUser(meData);
      setOrderCount(Array.isArray(ordersData) ? ordersData.length : 0);
    } catch {
      // Non-fatal; refreshes again on next turn.
    }
  }, [token]);

  const handleLogout = useCallback(() => {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem("twiggy_session_id");
    localStorage.removeItem("twiggy_messages");
    localStorage.removeItem("twiggy_latest_order");
    setToken("");
    setUser(null);
    setCart({ items: [], total: 0, restaurant_id: null });
    setMobileCartOpen(false);
  }, []);

  const {
    messages,
    latestOrder,
    streaming,
    error,
    sendMessage,
    retryLast,
    resetChat,
    markPreviewDecision,
  } = useChat({
    token,
    onTurnComplete: () => refreshCart(token),
    onAuthError: handleLogout,
  });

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
        setUser(meData);
        setCart(cartData);
        setOrderCount(Array.isArray(ordersData) ? ordersData.length : 0);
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
  }, [token, handleLogout]);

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

  if (checkingAuth) {
    return (
      <div className="auth-shell">
        <div className="food-pill">🪔 Twiggy Genie taiyaar ho raha hai...</div>
      </div>
    );
  }

  if (!token || !user) {
    return <AuthScreen onAuthenticated={handleAuthenticated} />;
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
              💰 Budget set karo
            </button>
          )}
        </div>

        <div className="header-actions">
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
          <button type="button" className="icon-btn" onClick={resetChat}>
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
          streaming={streaming}
          error={error}
          onSend={sendMessage}
          onRetry={retryLast}
          onAddDish={handleAddDish}
          onPreviewDecision={markPreviewDecision}
        />
        <CartPanel
          cart={cart}
          userBudget={user.budget}
          latestOrder={latestOrder}
          orderCount={orderCount}
          onSetQuantity={handleSetQuantity}
          onClearCart={handleClearCart}
          clearing={clearingCart}
          mobileOpen={mobileCartOpen}
          onCloseMobile={() => setMobileCartOpen(false)}
        />
      </main>

      {profileOpen && (
        <ProfileModal
          token={token}
          user={user}
          onSaved={(updatedUser) => {
            setUser(updatedUser);
            refreshCart(token);
          }}
          onClose={() => setProfileOpen(false)}
        />
      )}
    </div>
  );
}
