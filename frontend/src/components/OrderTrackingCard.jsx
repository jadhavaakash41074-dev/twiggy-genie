import React, { useState } from "react";

const STAGES = [
  { key: "PLACED", icon: "🧾", label: "Placed" },
  { key: "ACCEPTED", icon: "✅", label: "Accepted" },
  { key: "PREPARING", icon: "🍳", label: "Preparing" },
  { key: "OUT_FOR_DELIVERY", icon: "🛵", label: "On the way" },
  { key: "DELIVERED", icon: "🎉", label: "Delivered" },
];

const STAGE_INDEX = {
  PLACED: 0,
  ACCEPTED: 1,
  PREPARING: 2,
  OUT_FOR_DELIVERY: 3,
  DELIVERED: 4,
};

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

export default function OrderTrackingCard({ order, orderCount, onCancelOrder }) {
  const [confirming, setConfirming] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [cancelError, setCancelError] = useState("");

  if (!order) return null;

  const isCancelled = order.status === "CANCELLED";
  const isDelivered = order.status === "DELIVERED";
  const isOutForDelivery = order.status === "OUT_FOR_DELIVERY";
  const canCancel =
    order.status === "PLACED" ||
    order.status === "ACCEPTED" ||
    order.status === "PREPARING";
  const paymentMethod = String(order.payment_method || "cod").toLowerCase();
  const paymentLabel =
    paymentMethod === "upi" ? "📱 UPI (simulated)" : "💵 Cash on Delivery";
  const refundText =
    order.refund_message ||
    (paymentMethod === "upi"
      ? `Rs ${order.total} refund 2-3 din me aa jayega (simulated).`
      : "Koi payment nahi kata tha.");
  const activeIdx = STAGE_INDEX[order.status] ?? 0;
  const code = order.order_code || `#${order.id}`;
  const items = order.items || [];

  async function handleConfirmCancel() {
    setCancelError("");
    setCancelling(true);
    try {
      await onCancelOrder(code);
      setConfirming(false);
    } catch (err) {
      setCancelError(err.message || "Could not cancel order.");
      setConfirming(false);
    } finally {
      setCancelling(false);
    }
  }

  return (
    <div
      className={`tracking-card ${isCancelled ? "cancelled" : ""} ${
        isDelivered ? "delivered-celebrate" : order.status === "PLACED" ? "placed-celebrate" : ""
      }`}
    >
      {!isCancelled && (order.status === "PLACED" || isDelivered) && (
        <div className="confetti-strip" aria-hidden="true">
          <span>🎊</span>
          <span className="bounce-scooter">🛵</span>
          <span>🎉</span>
        </div>
      )}
      <div className="tracking-header">
        <div>
          <div className="tracking-eyebrow">
            {isCancelled
              ? "✖️ Order Cancelled"
              : isDelivered
                ? "🎉 Order Delivered"
                : "🛵 Live Order Tracking"}
          </div>
          <h4 className="tracking-code-big">Order {code}</h4>
          <div className="tracking-rest">
            {order.restaurant_name}
            {order.restaurant_city ? ` • ${order.restaurant_city}` : ""}
          </div>
        </div>
        {!isCancelled && !isDelivered && order.minutes_remaining > 0 && (
          <span className="tracking-eta">⏱ ~{order.minutes_remaining} min</span>
        )}
      </div>

      <div className="tracking-status-row">
        <span className={`order-status-badge ${isCancelled ? "cancelled" : ""}`}>
          {order.status}
        </span>
        <span className="tracking-payment-badge">{paymentLabel}</span>
        {orderCount > 0 && (
          <span className="order-nth-tag">
            Your {formatOrdinal(orderCount)} order
          </span>
        )}
      </div>

      {order.status_label && (
        <div className="tracking-status-label">{order.status_label}</div>
      )}

      {!isCancelled && (
        <div className="stage-stepper" role="list" aria-label="Order progress">
          {STAGES.map((stage, idx) => {
            const done = idx < activeIdx || (isDelivered && idx === activeIdx);
            const current = idx === activeIdx && !isDelivered;
            return (
              <div
                key={stage.key}
                role="listitem"
                className={`stage-node ${done ? "done" : ""} ${current ? "current" : ""}`}
              >
                <div className="stage-icon">{stage.icon}</div>
                <div className="stage-label">{stage.label}</div>
              </div>
            );
          })}
        </div>
      )}

      {items.length > 0 && (
        <div className="tracking-items">
          {items.map((item) => (
            <div key={`${item.dish_id}-${item.quantity}`} className="tracking-item-row">
              <span>
                {item.quantity} × {item.dish_name}
              </span>
              <strong>₹{item.line_total}</strong>
            </div>
          ))}
        </div>
      )}

      <div className="tracking-footer">
        <span>Total</span>
        <strong>₹{order.total}</strong>
      </div>

      {order.delivery_address && (
        <div className="tracking-address">
          <span>📍 </span>
          <span>{order.delivery_address}</span>
        </div>
      )}

      {isCancelled && (
        <div className="refund-note">💸 {refundText}</div>
      )}

      {!isCancelled && !isDelivered && order.eta_minutes > 0 && (
        <div className="tracking-eta-note">
          Estimated delivery: ~{order.eta_minutes} min (live demo simulation)
        </div>
      )}

      {canCancel && !confirming && (
        <button
          type="button"
          className="cancel-order-btn"
          onClick={() => {
            setCancelError("");
            setConfirming(true);
          }}
        >
          Cancel order
        </button>
      )}

      {canCancel && confirming && (
        <div className="cancel-confirm-box">
          <span>Pakka cancel karu?</span>
          <div className="cancel-confirm-actions">
            <button
              type="button"
              className="cancel-confirm-yes"
              disabled={cancelling}
              onClick={handleConfirmCancel}
            >
              {cancelling ? "Cancelling..." : "Yes, cancel"}
            </button>
            <button
              type="button"
              className="cancel-confirm-no"
              disabled={cancelling}
              onClick={() => setConfirming(false)}
            >
              Keep order
            </button>
          </div>
        </div>
      )}

      {!canCancel && !isCancelled && (
        <div
          className="cancel-disabled-note"
          title={
            isOutForDelivery
              ? "Order is out for delivery and cannot be cancelled."
              : "Order has already been delivered and cannot be cancelled."
          }
        >
          {isOutForDelivery
            ? "Cannot cancel — order is out for delivery."
            : "Cannot cancel — order has been delivered."}
        </div>
      )}

      {cancelError && <div className="card-error">{cancelError}</div>}
    </div>
  );
}
