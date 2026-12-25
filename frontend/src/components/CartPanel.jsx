import React, { useState } from "react";

function formatOrdinal(n) {
  const num = Number(n);
  if (!num || num < 1) return `${n}`;
  const mod100 = num % 100;
  if (mod100 >= 11 && mod100 <= 13) return `${num}th`;
  switch (num % 10) {
    case 1:
      return `${num}st`;
    case 2:
      return `${num}nd`;
    case 3:
      return `${num}rd`;
    default:
      return `${num}th`;
  }
}

export default function CartPanel({
  cart,
  userBudget,
  latestOrder,
  orderCount,
  onSetQuantity,
  onClearCart,
  clearing,
  mobileOpen,
  onCloseMobile,
}) {
  const [busyDishId, setBusyDishId] = useState(null);
  const [cartError, setCartError] = useState("");

  const items = cart?.items || [];
  const total = cart?.total ?? 0;
  const hasBudget = typeof userBudget === "number" && userBudget > 0;
  const overBudget = hasBudget && total > userBudget;
  const budgetPct = hasBudget ? Math.min(100, Math.round((total / userBudget) * 100)) : 0;

  async function handleQty(dishId, nextQty) {
    setCartError("");
    setBusyDishId(dishId);
    try {
      await onSetQuantity(dishId, Math.max(0, nextQty));
    } catch (err) {
      setCartError(err.message || "Quantity update nahi ho payi.");
    } finally {
      setBusyDishId(null);
    }
  }

  return (
    <>
      <div
        className={`mobile-backdrop ${mobileOpen ? "open" : ""}`}
        onClick={onCloseMobile}
      />
      <aside className={`cart-panel ${mobileOpen ? "open" : ""}`}>
        <div className="cart-card">
          <div className="cart-header">
            <h3>🧺 Aapka Cart</h3>
            {mobileOpen && (
              <button
                type="button"
                className="icon-btn"
                onClick={onCloseMobile}
              >
                Close
              </button>
            )}
          </div>

          {items.length === 0 ? (
            <div className="cart-empty">
              <div className="cart-empty-emoji">🍽️</div>
              <p>
                Cart abhi khaali hai! Genie se kaho aur tasty khana add karwao.
              </p>
            </div>
          ) : (
            <>
              {(cart.restaurant_name || cart.restaurant_id) && (
                <span className="cart-rest-tag">
                  {cart.restaurant_name || cart.restaurant_id}
                </span>
              )}
              <div className="cart-items">
                {items.map((item) => {
                  const isBusy = busyDishId === item.dish_id || clearing;
                  return (
                    <div key={item.dish_id} className="cart-item">
                      <div className="cart-item-info">
                        <div className="cart-item-name">{item.name}</div>
                        <div className="cart-item-sub">₹{item.price} each</div>
                        <div className="qty-controls">
                          <button
                            type="button"
                            className="qty-btn"
                            disabled={isBusy}
                            aria-label={`Decrease ${item.name}`}
                            onClick={() => handleQty(item.dish_id, item.quantity - 1)}
                          >
                            −
                          </button>
                          <span className="qty-value">{item.quantity}</span>
                          <button
                            type="button"
                            className="qty-btn"
                            disabled={isBusy}
                            aria-label={`Increase ${item.name}`}
                            onClick={() => handleQty(item.dish_id, item.quantity + 1)}
                          >
                            +
                          </button>
                          <button
                            type="button"
                            className="qty-remove-btn"
                            disabled={isBusy}
                            title="Remove item"
                            aria-label={`Remove ${item.name}`}
                            onClick={() => handleQty(item.dish_id, 0)}
                          >
                            ×
                          </button>
                        </div>
                      </div>
                      <div className="cart-item-total">₹{item.line_total}</div>
                    </div>
                  );
                })}
              </div>

              <div className="cart-total-row">
                <span>Total</span>
                <span className={overBudget ? "over-budget-text" : ""}>
                  ₹{total}
                </span>
              </div>

              {hasBudget ? (
                <div className="budget-meter">
                  <div className="budget-label-row">
                    <span>Budget</span>
                    <span className={overBudget ? "over-budget-text" : "under-budget-text"}>
                      ₹{total} / ₹{userBudget}
                    </span>
                  </div>
                  <div className="budget-track">
                    <div
                      className={`budget-fill ${overBudget ? "over" : "under"}`}
                      style={{ width: `${budgetPct}%` }}
                    />
                  </div>
                  {overBudget && (
                    <div className="budget-warning">
                      Budget se ₹{total - userBudget} upar hai!
                    </div>
                  )}
                </div>
              ) : (
                <div className="budget-meter">
                  <div className="budget-label-row">
                    <span>Budget set nahi hai</span>
                  </div>
                </div>
              )}

              {cartError && <div className="card-error">{cartError}</div>}

              <button
                type="button"
                className="clear-cart-btn"
                onClick={onClearCart}
                disabled={clearing}
              >
                {clearing ? "Saaf kar raha hai..." : "Cart saaf karo"}
              </button>
            </>
          )}
        </div>

        {latestOrder && (
          <div className="order-status-card">
            <h4>🛵 Order {latestOrder.order_code || `#${latestOrder.id}`}</h4>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span
                className={`order-status-badge ${
                  latestOrder.status === "CANCELLED" ? "cancelled" : ""
                }`}
              >
                {latestOrder.status}
              </span>
              {orderCount > 0 && (
                <span className="order-nth-tag">
                  Tumhara {formatOrdinal(orderCount)} order
                </span>
              )}
            </div>
            <div className="order-status-meta">
              <span>Code: {latestOrder.order_code || `#${latestOrder.id}`}</span>
              {latestOrder.total && <strong>₹{latestOrder.total}</strong>}
            </div>
          </div>
        )}
      </aside>
    </>
  );
}
