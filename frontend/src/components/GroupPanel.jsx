import React, { useCallback, useEffect, useState } from "react";
import {
  addGroupItemApi,
  deleteGroupItemApi,
  fetchGroupApi,
  fetchPublicMenuApi,
  placeGroupOrderApi,
  updateMeApi,
} from "../api/client.js";
import OrderTrackingCard from "./OrderTrackingCard.jsx";

import { validateIndianMobile } from "../utils/mobile.js";
const TERMINAL_ORDER_STATUSES = new Set(["DELIVERED", "CANCELLED"]);
const CITIES = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"];
const POLL_MS = 5000;
const HIDDEN_POLL_MS = 30000;

function DietLabel({ vegType }) {
  const type = String(vegType || "veg").toLowerCase();
  if (type === "veg") {
    return <span className="group-diet-pill veg">veg</span>;
  }
  if (type === "egg") {
    return <span className="group-diet-pill egg">egg</span>;
  }
  return <span className="group-diet-pill nonveg">non-veg</span>;
}

export default function GroupPanel({
  code,
  token,
  user,
  onUserUpdated,
  isHost,
  memberId,
  guestToken,
  onClose,
}) {
  const [group, setGroup] = useState(null);
  const [menu, setMenu] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [busyDishId, setBusyDishId] = useState("");
  const [allergenNotice, setAllergenNotice] = useState("");
  const [preview, setPreview] = useState(null);
  const [highValueChecked, setHighValueChecked] = useState(false);
  const [paymentMethod, setPaymentMethod] = useState("cod");
  const [placing, setPlacing] = useState(false);
  const [showMenu, setShowMenu] = useState(true);

  // Host inline delivery details state
  const hostHasDelivery = Boolean(
    user?.address && user.address.trim() && user?.mobile && user.mobile.trim()
  );
  const [editingDelivery, setEditingDelivery] = useState(false);
  const [addrInput, setAddrInput] = useState(user?.address || "");
  const [cityInput, setCityInput] = useState(user?.city || "");
  const [mobileInput, setMobileInput] = useState(user?.mobile || "");
  const [savingDelivery, setSavingDelivery] = useState(false);
  const [deliveryError, setDeliveryError] = useState("");

  useEffect(() => {
    setAddrInput(user?.address || "");
    setCityInput(user?.city || "");
    setMobileInput(user?.mobile || "");
  }, [user?.address, user?.city, user?.mobile]);

  const loadGroup = useCallback(async () => {
    try {
      const data = await fetchGroupApi(code);
      setGroup(data);
      return data;
    } catch (err) {
      setError(err.message || "Could not load group order.");
      return null;
    } finally {
      setLoading(false);
    }
  }, [code]);

  useEffect(() => {
    loadGroup().then((data) => {
      if (data?.restaurant_id) {
        fetchPublicMenuApi(data.restaurant_id, isHost ? token : "")
          .then((dishes) => setMenu(Array.isArray(dishes) ? dishes : []))
          .catch(() => setMenu([]));
      }
    });
  }, [loadGroup, isHost, token]);

  useEffect(() => {
    const shouldPoll =
      !group ||
      group.status === "OPEN" ||
      (group.order && !TERMINAL_ORDER_STATUSES.has(group.order.status));
    if (!shouldPoll) return undefined;

    let cancelled = false;
    let timer = null;

    const schedule = () => {
      if (cancelled) return;
      const delay = document.hidden ? HIDDEN_POLL_MS : POLL_MS;
      timer = setTimeout(async () => {
        if (cancelled) return;
        await loadGroup();
        schedule();
      }, delay);
    };

    const handleVisibility = () => {
      if (timer) clearTimeout(timer);
      if (!document.hidden && !cancelled) {
        loadGroup().finally(schedule);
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
  }, [group, loadGroup]);

  const hostCity = isHost ? user?.city || "" : "";
  const restaurantCity = group?.restaurant_city || "";
  const cityMismatch = Boolean(
    isHost &&
      hostCity &&
      restaurantCity &&
      hostCity.trim().toLowerCase() !== restaurantCity.trim().toLowerCase()
  );

  async function handleSaveDelivery(e) {
    e.preventDefault();
    setDeliveryError("");
    if (!addrInput.trim() || !mobileInput.trim()) {
      setDeliveryError("Please enter both your delivery address and mobile number.");
      return;
    }
    const mobCheck = validateIndianMobile(mobileInput);
    if (!mobCheck.valid) {
      setDeliveryError(mobCheck.error);
      return;
    }
    setSavingDelivery(true);
    try {
      const updated = await updateMeApi(token, {
        address: addrInput.trim(),
        city: cityInput,
        mobile: mobCheck.value,
      });
      if (onUserUpdated) onUserUpdated(updated);
      setEditingDelivery(false);
      await loadGroup();
    } catch (err) {
      setDeliveryError(err.message || "Could not save delivery details.");
    } finally {
      setSavingDelivery(false);
    }
  }

  async function handleCopyLink() {
    if (!group) return;
    const url = `${window.location.origin}${group.join_path}`;
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setError(`Share this link: ${url}`);
    }
  }

  async function handleAddDish(dishId) {
    setError("");
    setAllergenNotice("");
    setBusyDishId(dishId);
    try {
      const res = await addGroupItemApi(code, dishId, 1, {
        token: isHost ? token : "",
        guestToken: isHost ? "" : guestToken,
      });
      setGroup(res.group);
      setPreview(null);
      if (res.allergens?.length > 0 && !isHost) {
        setAllergenNotice(
          `Added "${res.item.dish_name}" (contains: ${res.allergens.join(", ")}).`
        );
      }
    } catch (err) {
      setError(err.message || "Could not add dish.");
    } finally {
      setBusyDishId("");
    }
  }

  async function handleRemoveItem(itemId) {
    setError("");
    try {
      const updated = await deleteGroupItemApi(code, itemId, {
        token: isHost ? token : "",
        guestToken: isHost ? "" : guestToken,
      });
      setGroup(updated);
      setPreview(null);
    } catch (err) {
      setError(err.message || "Could not remove item.");
    }
  }

  async function handlePreviewPlace() {
    setError("");
    setHighValueChecked(false);
    setPlacing(true);
    try {
      const res = await placeGroupOrderApi(token, code, { paymentMethod });
      setPreview(res);
    } catch (err) {
      setError(err.message || "Could not prepare group bill preview.");
    } finally {
      setPlacing(false);
    }
  }

  async function handleConfirmPlace() {
    if (!preview) return;
    setError("");
    setPlacing(true);
    try {
      await placeGroupOrderApi(token, code, {
        confirmationId: preview.confirmation_id,
        confirmHighValue: preview.requires_high_value_confirmation
          ? highValueChecked
          : false,
        paymentMethod,
      });
      setPreview(null);
      await loadGroup();
    } catch (err) {
      setError(err.message || "Could not place group order.");
    } finally {
      setPlacing(false);
    }
  }

  const deliveryCityDisplay = group?.delivery_city || group?.restaurant_city || "your city";
  const showDeliveryForm = isHost && (!hostHasDelivery || editingDelivery);
  const canConfirmPreview =
    preview &&
    hostHasDelivery &&
    !cityMismatch &&
    (!preview.requires_high_value_confirmation || highValueChecked);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card group-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Group order"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <h3>👥 Group Order {code}</h3>
            {group && (
              <div className="group-sub">
                {group.restaurant_name}
                {group.restaurant_city ? ` • ${group.restaurant_city}` : ""}
              </div>
            )}
          </div>
          <button type="button" className="icon-btn" onClick={onClose}>
            Close
          </button>
        </div>

        {loading && <div className="group-muted">Loading group order...</div>}

        {group && (
          <>
            <div className="group-share-bar">
              <span className="group-code-pill">{group.code}</span>
              <span
                className={`order-status-badge small ${
                  group.status === "CANCELLED" ? "cancelled" : ""
                }`}
              >
                {group.status}
              </span>
              {group.status === "OPEN" && (
                <button
                  type="button"
                  className="card-action-btn secondary"
                  style={{ marginTop: 0 }}
                  onClick={handleCopyLink}
                >
                  {copied ? "✓ Link copied" : "Copy invite link"}
                </button>
              )}
            </div>

            {!isHost && (
              <div className="group-guest-banner">
                📍 You are joining <strong>{group.host_name}</strong>&apos;s group order.
                Delivery will go to the host&apos;s address in{" "}
                <strong>{deliveryCityDisplay}</strong>.
              </div>
            )}

            {error && <div className="auth-error">{error}</div>}
            {allergenNotice && (
              <div className="group-allergen-notice">⚠️ {allergenNotice}</div>
            )}

            {group.status === "PLACED" && group.order ? (
              <div className="group-tracking-wrap">
                {!isHost && (
                  <div className="group-delivered-note">
                    📍 Delivered to host&apos;s address in{" "}
                    <strong>{deliveryCityDisplay}</strong>
                  </div>
                )}
                <OrderTrackingCard
                  order={group.order}
                  orderCount={0}
                  onCancelOrder={async () => {
                    throw new Error(
                      "Ask the host to manage cancellations from their orders."
                    );
                  }}
                />
              </div>
            ) : (
              <>
                <div className="group-members-box">
                  <h4>Members ({group.members.length}/10)</h4>
                  {group.members.map((m) => (
                    <div key={m.id} className="group-member-card">
                      <div className="group-member-top">
                        <strong>
                          {m.display_name} {m.is_host ? "👑" : ""}
                        </strong>
                        <span>₹{m.subtotal}</span>
                      </div>
                      {m.items.length === 0 ? (
                        <div className="group-muted">No items added yet.</div>
                      ) : (
                        <div className="group-member-items">
                          {m.items.map((item) => {
                            const canDelete =
                              isHost || Number(memberId) === Number(m.id);
                            return (
                              <div key={item.id} className="group-item-row">
                                <span className="group-item-left">
                                  <span>
                                    {item.quantity} × {item.dish_name}
                                  </span>
                                  <span className="group-tag-row">
                                    <DietLabel vegType={item.veg_type} />
                                    {(item.allergens || []).map((a) => (
                                      <span key={a} className="group-alg-pill">
                                        {a === "peanut" ? "🥜 " : "⚠️ "}
                                        {a}
                                      </span>
                                    ))}
                                  </span>
                                </span>
                                <span className="group-item-right">
                                  <strong>₹{item.line_total}</strong>
                                  {canDelete && group.status === "OPEN" && (
                                    <button
                                      type="button"
                                      className="qty-remove-btn"
                                      aria-label={`Remove ${item.dish_name}`}
                                      onClick={() => handleRemoveItem(item.id)}
                                    >
                                      ×
                                    </button>
                                  )}
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                <div className="group-totals-box">
                  <div className="bill-item-row">
                    <span>Items subtotal</span>
                    <strong>₹{group.items_total}</strong>
                  </div>
                  <div className="bill-item-row">
                    <span>
                      Delivery fee (split ₹{group.delivery_fee_per_person}/person)
                    </span>
                    <strong>₹{group.delivery_fee}</strong>
                  </div>
                  <div className="bill-total-row">
                    <span>Grand total</span>
                    <span>₹{group.grand_total}</span>
                  </div>
                </div>

                {group.status === "OPEN" && (
                  <div className="group-menu-section">
                    <button
                      type="button"
                      className="icon-btn"
                      onClick={() => setShowMenu((v) => !v)}
                    >
                      {showMenu ? "Hide menu ▴" : "Add dishes from menu ▾"}
                    </button>
                    {showMenu && (
                      <div className="group-menu-list">
                        {menu.map((dish) => (
                          <div key={dish.id} className="group-menu-row">
                            <div>
                              <div className="group-menu-name">
                                {dish.name}{" "}
                                <span className="group-menu-price">
                                  ₹{dish.price}
                                </span>
                              </div>
                              <div className="group-tag-row">
                                <DietLabel vegType={dish.veg_type} />
                                {(dish.allergens || []).map((a) => (
                                  <span key={a} className="group-alg-pill">
                                    {a === "peanut" ? "🥜 " : "⚠️ "}
                                    {a}
                                  </span>
                                ))}
                              </div>
                            </div>
                            <button
                              type="button"
                              className="card-action-btn primary"
                              style={{ marginTop: 0, padding: "6px 12px" }}
                              disabled={busyDishId === dish.id}
                              onClick={() => handleAddDish(dish.id)}
                            >
                              {busyDishId === dish.id ? "..." : "Add +"}
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {isHost ? (
                  <>
                    <div className="group-delivery-card">
                      <div className="group-delivery-top">
                        <strong>📍 Host Delivery Details</strong>
                        {hostHasDelivery && !showDeliveryForm && (
                          <button
                            type="button"
                            className="icon-btn"
                            style={{ padding: "4px 9px", fontSize: 12 }}
                            onClick={() => setEditingDelivery(true)}
                          >
                            Edit
                          </button>
                        )}
                      </div>

                      {showDeliveryForm ? (
                        <form className="form-stack" onSubmit={handleSaveDelivery}>
                          <div className="field">
                            <label htmlFor="grp-host-addr">Delivery address</label>
                            <input
                              id="grp-host-addr"
                              type="text"
                              value={addrInput}
                              onChange={(e) => setAddrInput(e.target.value)}
                              placeholder="Street, area, landmark"
                              required
                            />
                          </div>
                          <div className="form-row-2">
                            <div className="field">
                              <label htmlFor="grp-host-city">City</label>
                              <select
                                id="grp-host-city"
                                value={cityInput}
                                onChange={(e) => setCityInput(e.target.value)}
                              >
                                <option value="">Select city</option>
                                {CITIES.map((c) => (
                                  <option key={c} value={c}>
                                    {c}
                                  </option>
                                ))}
                              </select>
                            </div>
                            <div className="field">
                              <label htmlFor="grp-host-mobile">Mobile (India)</label>
                              <input
                                id="grp-host-mobile"
                                type="text"
                                value={mobileInput}
                                onChange={(e) => setMobileInput(e.target.value)}
                                placeholder="+91 98765 43210"
                                required
                              />
                            </div>
                          </div>
                          {deliveryError && (
                            <div className="card-error">{deliveryError}</div>
                          )}
                          <div className="card-btn-row">
                            <button
                              type="submit"
                              className="card-action-btn primary"
                              disabled={savingDelivery}
                            >
                              {savingDelivery ? "Saving..." : "Save details"}
                            </button>
                            {hostHasDelivery && (
                              <button
                                type="button"
                                className="card-action-btn secondary"
                                disabled={savingDelivery}
                                onClick={() => {
                                  setEditingDelivery(false);
                                  setDeliveryError("");
                                }}
                              >
                                Cancel
                              </button>
                            )}
                          </div>
                        </form>
                      ) : (
                        <div className="group-delivery-summary">
                          <div>{user.address}</div>
                          <div className="group-muted">
                            {user.city} • {user.mobile}
                          </div>
                        </div>
                      )}

                      {cityMismatch && (
                        <div className="card-error">
                          ⚠️ City mismatch: restaurant is in {restaurantCity}, but
                          your delivery city is {hostCity}. Update your city to
                          place this order.
                        </div>
                      )}
                    </div>

                    {preview ? (
                      <div
                        className="bill-card"
                        style={{ maxWidth: "100%", marginTop: 12 }}
                      >
                        <div className="bill-eyebrow">🧾 Group Bill Preview</div>
                        <div className="bill-item-row">
                          <span>
                            Grand total (incl. ₹{preview.delivery_fee} fee)
                          </span>
                          <strong>₹{preview.grand_total}</strong>
                        </div>
                        <div className="bill-item-row">
                          <span>ETA</span>
                          <strong>~{preview.eta_minutes} min</strong>
                        </div>

                        {preview.per_person_totals?.length > 0 && (
                          <div className="group-shares-box">
                            <div className="group-shares-title">
                              Per-person share (incl. ₹{preview.delivery_fee_per_person} fee)
                            </div>
                            {preview.per_person_totals.map((s) => (
                              <div key={s.member_id} className="bill-item-row">
                                <span>
                                  {s.display_name} {s.is_host ? "(you)" : ""}
                                </span>
                                <strong>₹{s.total}</strong>
                              </div>
                            ))}
                          </div>
                        )}

                        {preview.allergen_warnings?.length > 0 && (
                          <div className="group-allergen-notice">
                            {preview.allergen_warnings.map((w, idx) => (
                              <div key={idx}>⚠️ {w}</div>
                            ))}
                          </div>
                        )}

                        {preview.budget_warning && (
                          <div className="group-allergen-notice">
                            💡 {preview.budget_warning}
                          </div>
                        )}

                        <div className="payment-selector" role="radiogroup" aria-label="Payment method">
                          <div className="payment-selector-title">Payment method (host pays)</div>
                          <div className="payment-selector-row">
                            <button
                              type="button"
                              role="radio"
                              aria-checked={paymentMethod === "cod"}
                              className={`payment-btn ${paymentMethod === "cod" ? "selected" : ""}`}
                              disabled={placing}
                              onClick={() => setPaymentMethod("cod")}
                            >
                              💵 Cash on Delivery
                            </button>
                            <button
                              type="button"
                              role="radio"
                              aria-checked={paymentMethod === "upi"}
                              className={`payment-btn ${paymentMethod === "upi" ? "selected" : ""}`}
                              disabled={placing}
                              onClick={() => setPaymentMethod("upi")}
                            >
                              📱 UPI
                            </button>
                          </div>
                          {paymentMethod === "upi" && (
                            <div className="payment-note">
                              Simulated demo payment — no real money will be charged.
                            </div>
                          )}
                        </div>

                        {preview.requires_high_value_confirmation && (
                          <label className="group-hv-check">
                            <input
                              type="checkbox"
                              checked={highValueChecked}
                              onChange={(e) =>
                                setHighValueChecked(e.target.checked)
                              }
                            />
                            <span>
                              This order exceeds ₹2,000. I confirm placing it.
                            </span>
                          </label>
                        )}

                        {!hostHasDelivery && (
                          <div className="card-error">
                            Add delivery address to place order.
                          </div>
                        )}

                        <div className="bill-actions">
                          <button
                            type="button"
                            className="bill-btn confirm"
                            disabled={placing || !canConfirmPreview}
                            onClick={handleConfirmPlace}
                          >
                            {placing ? "Placing..." : "Confirm & place order"}
                          </button>
                          <button
                            type="button"
                            className="bill-btn cancel"
                            disabled={placing}
                            onClick={() => setPreview(null)}
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div style={{ marginTop: 12 }}>
                        {!hostHasDelivery && (
                          <div className="group-hint-warn">
                            Add delivery address to place order
                          </div>
                        )}
                        <button
                          type="button"
                          className="submit-btn"
                          style={{ width: "100%", marginTop: 4 }}
                          disabled={
                            placing ||
                            group.items_total === 0 ||
                            !hostHasDelivery ||
                            cityMismatch
                          }
                          onClick={handlePreviewPlace}
                        >
                          {placing ? "Preparing bill..." : "Place group order"}
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="group-waiting">
                    Waiting for host to place the order.
                  </div>
                )}
              </>
            )}
          </>
        )}
      </div>
    </div>
  );
}
