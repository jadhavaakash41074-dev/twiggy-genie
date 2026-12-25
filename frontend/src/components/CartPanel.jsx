import React, { useState } from "react";
import OrderHistoryList from "./OrderHistoryList.jsx";
import OrderTrackingCard from "./OrderTrackingCard.jsx";

export default function CartPanel({
  cart,
  userBudget,
  activeOrder,
  pastOrders,
  orderCount,
  onSetQuantity,
  onClearCart,
  onCancelOrder,
  onReorder,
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
      setCartError(err.message || "Could not update quantity.");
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
        {activeOrder && (
          <OrderTrackingCard
            order={activeOrder}
            orderCount={orderCount}
            onCancelOrder={onCancelOrder}
          />
        )}

        <div className="cart-card">
          <div className="cart-header">
            <h3>🧺 Your Cart</h3>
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
                {activeOrder
                  ? "Your order is being tracked above. Ask Genie if you'd like to add more!"
                  : "Your cart is empty. Ask Genie for something tasty!"}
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
                      ₹{total - userBudget} over your budget!
                    </div>
                  )}
                </div>
              ) : (
                <div className="budget-meter">
                  <div className="budget-label-row">
                    <span>No budget set</span>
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
                {clearing ? "Clearing..." : "Clear cart"}
              </button>
            </>
          )}
        </div>

        {pastOrders && pastOrders.length > 0 && (
          <OrderHistoryList orders={pastOrders} onReorder={onReorder} />
        )}
      </aside>
    </>
  );
}
