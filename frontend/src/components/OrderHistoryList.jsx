import React, { useState } from "react";

function formatOrderDate(iso) {
  if (!iso) return "";
  try {
    const dt = new Date(iso);
    return dt.toLocaleString("en-IN", {
      day: "numeric",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

export default function OrderHistoryList({ orders, onReorder, title = "Past orders" }) {
  const [busyCode, setBusyCode] = useState("");
  const [doneCode, setDoneCode] = useState("");
  const [errByCode, setErrByCode] = useState({});

  if (!orders || orders.length === 0) return null;

  async function handleReorder(order) {
    const code = order.order_code || String(order.id);
    setBusyCode(code);
    setDoneCode("");
    setErrByCode((prev) => ({ ...prev, [code]: "" }));
    try {
      await onReorder(order);
      setDoneCode(code);
      setTimeout(() => setDoneCode((c) => (c === code ? "" : c)), 1800);
    } catch (err) {
      setErrByCode((prev) => ({
        ...prev,
        [code]: err.message || "Could not reorder.",
      }));
    } finally {
      setBusyCode("");
    }
  }

  return (
    <div className="history-card">
      <h4 className="history-title">🕘 {title}</h4>
      <div className="history-list">
        {orders.map((order) => {
          const code = order.order_code || `#${order.id}`;
          const items = order.items || [];
          const summary = items
            .map((i) => `${i.quantity}× ${i.dish_name}`)
            .join(", ");
          const isCancelled = order.status === "CANCELLED";
          const isBusy = busyCode === code;
          const isDone = doneCode === code;
          const rowErr = errByCode[code];

          return (
            <div key={code} className="history-item">
              <div className="history-item-top">
                <div>
                  <strong className="history-code">{code}</strong>
                  <div className="history-rest">{order.restaurant_name}</div>
                </div>
                <span
                  className={`order-status-badge small ${
                    isCancelled ? "cancelled" : ""
                  }`}
                >
                  {order.status}
                </span>
              </div>

              {summary && <div className="history-items">{summary}</div>}

              <div className="history-meta">
                <span>{formatOrderDate(order.placed_at)}</span>
                <strong>₹{order.total}</strong>
              </div>

              {items.length > 0 && (
                <button
                  type="button"
                  className={`reorder-btn ${isDone ? "added" : ""}`}
                  disabled={isBusy}
                  onClick={() => handleReorder(order)}
                >
                  {isBusy
                    ? "Adding..."
                    : isDone
                      ? "✓ Added to cart"
                      : "Reorder"}
                </button>
              )}

              {rowErr && <div className="card-error">{rowErr}</div>}
            </div>
          );
        })}
      </div>
    </div>
  );
}
