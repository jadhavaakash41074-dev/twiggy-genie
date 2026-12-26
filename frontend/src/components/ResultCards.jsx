import React, { useState } from "react";

function friendlyCartError(message) {
  const raw = String(message || "Could not add item.");
  const lower = raw.toLowerCase();
  if (lower.includes("allergen")) {
    return `Not safe for your allergies — ${raw}`;
  }
  if (lower.includes("diet")) {
    return `Does not match your diet — ${raw}`;
  }
  if (lower.includes("closed")) {
    return "This restaurant is currently closed. Please try an open option.";
  }
  if (lower.includes("another restaurant")) {
    return "Your cart has items from another restaurant. Please clear your cart first.";
  }
  if (lower.includes("city")) {
    return `Outside your delivery city — ${raw}`;
  }
  return `Could not add item: ${raw}`;
}

function SpiceIndicator({ level }) {
  const n = Math.max(0, Math.min(5, Number(level) || 0));
  if (n === 0) return <span className="spice-tag mild">Mild</span>;
  return (
    <span className="spice-tag" title={`Spice level ${n}/5`}>
      {"🌶️".repeat(n)}
    </span>
  );
}

function VegDot({ vegType, isVeg }) {
  const type = String(vegType || (isVeg ? "veg" : "nonveg")).toLowerCase();
  const cls = type === "veg" ? "veg" : type === "egg" ? "egg" : "nonveg";
  const label = type === "veg" ? "Veg" : type === "egg" ? "Egg" : "Non-veg";
  return <span className={`diet-dot ${cls}`} title={label} aria-label={label} />;
}

function formatLocationLine(city, distanceKm, etaMinutes) {
  const parts = [];
  if (city) parts.push(`📍 ${city}`);
  if (typeof distanceKm === "number") parts.push(`${distanceKm.toFixed(1)} km away`);
  if (typeof etaMinutes === "number") parts.push(`${etaMinutes} min`);
  return parts.join(" • ");
}

function buildMenuPrompt(rest, lastCraving) {
  const base = `Show the menu for ${rest.name} (${rest.id})`;
  const craving = String(lastCraving || "").trim();
  if (!craving) return base;
  const lower = craving.toLowerCase();
  if (lower.includes("spicy") || lower.includes("teekha") || lower.includes("masaledar")) {
    return `${base}, spicy dishes first`;
  }
  if (lower.includes("halka") || lower.includes("mild") || lower.includes("light")) {
    return `${base}, light and mild dishes first`;
  }
  return `${base}, matching ${craving}`;
}

function getCuisineVisual(cuisine) {
  const c = String(cuisine || "").toLowerCase();
  if (c.includes("south")) return { emoji: "🥘", cls: "band-south" };
  if (c.includes("north")) return { emoji: "🍛", cls: "band-north" };
  if (c.includes("biryani")) return { emoji: "🍚", cls: "band-biryani" };
  if (c.includes("chinese")) return { emoji: "🍜", cls: "band-chinese" };
  if (c.includes("street")) return { emoji: "🥟", cls: "band-street" };
  if (c.includes("dessert") || c.includes("sweet")) return { emoji: "🍰", cls: "band-dessert" };
  if (c.includes("seafood")) return { emoji: "🦐", cls: "band-seafood" };
  if (c.includes("healthy")) return { emoji: "🥗", cls: "band-healthy" };
  return { emoji: "🍽️", cls: "band-default" };
}

function getDishVisual(name) {
  const n = String(name || "").toLowerCase();
  if (n.includes("dosa") || n.includes("idli") || n.includes("vada") || n.includes("uttapam")) return { emoji: "🥘", cls: "band-south" };
  if (n.includes("biryani") || n.includes("pulao") || n.includes("rice")) return { emoji: "🍚", cls: "band-biryani" };
  if (n.includes("noodle") || n.includes("manchurian") || n.includes("momos") || n.includes("chilli")) return { emoji: "🍜", cls: "band-chinese" };
  if (n.includes("pav") || n.includes("chaat") || n.includes("bhature") || n.includes("samosa") || n.includes("paratha")) return { emoji: "🥟", cls: "band-street" };
  if (n.includes("jamun") || n.includes("rasmalai") || n.includes("cake") || n.includes("custard") || n.includes("ice")) return { emoji: "🍰", cls: "band-dessert" };
  if (n.includes("salad") || n.includes("soup") || n.includes("bowl")) return { emoji: "🥗", cls: "band-healthy" };
  if (n.includes("prawn") || n.includes("fish")) return { emoji: "🦐", cls: "band-seafood" };
  if (n.includes("paneer") || n.includes("dal") || n.includes("chicken") || n.includes("curry") || n.includes("thali")) return { emoji: "🍛", cls: "band-north" };
  return { emoji: "🍽️", cls: "band-default" };
}

function buildWhyTags(dish, user) {
  const tags = [];
  const vegType = String(dish.veg_type || (dish.is_veg ? "veg" : "")).toLowerCase();
  if (vegType === "veg") tags.push("Veg");
  if (Number(dish.rating) >= 4.5) tags.push("Highly rated");
  if (user?.budget && typeof dish.price === "number" && dish.price <= user.budget) {
    tags.push("Within budget");
  }
  if (Array.isArray(dish.allergens) && Array.isArray(user?.allergens)) {
    const dishSet = new Set(dish.allergens.map((a) => String(a).trim().toLowerCase()));
    for (const alg of user.allergens) {
      const clean = String(alg || "").trim().toLowerCase();
      if (clean && !dishSet.has(clean)) {
        tags.push(`No ${clean}`);
        if (tags.length >= 4) break;
      }
    }
  }
  return tags.slice(0, 4);
}

function RestaurantCard({ rest, disabled, onOpenMenu, onStartGroup }) {
  const visual = getCuisineVisual(rest.cuisine);
  const tappable = !disabled && Boolean(rest.is_open);
  const hasDist = typeof rest.distance_km === "number";
  const hasEta = typeof rest.eta_minutes === "number";

  return (
    <article
      className={`food-card restaurant-card ${tappable ? "tappable-card" : ""}`}
      role={tappable ? "button" : undefined}
      tabIndex={tappable ? 0 : undefined}
      onClick={tappable ? () => onOpenMenu(rest) : undefined}
      onKeyDown={
        tappable
          ? (e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onOpenMenu(rest);
              }
            }
          : undefined
      }
    >
      <div className={`card-visual-band ${visual.cls}`} aria-hidden="true">
        <span className="card-visual-emoji">{visual.emoji}</span>
        <span className="card-visual-rating">⭐ {Number(rest.rating || 0).toFixed(1)}</span>
      </div>
      <div className="food-card-top">
        <div>
          <h4 className="food-card-title">{rest.name}</h4>
          <div className="food-card-sub">{rest.cuisine}</div>
        </div>
        <span className={`open-badge ${rest.is_open ? "open" : "closed"}`}>
          {rest.is_open ? "Open" : "Closed"}
        </span>
      </div>

      <div className="food-card-meta">
        <span>⭐ {Number(rest.rating || 0).toFixed(1)}</span>
        {rest.price_band ? (
          <>
            <span>•</span>
            <span>{"₹".repeat(Math.max(1, Math.min(4, rest.price_band)))}</span>
          </>
        ) : null}
        {rest.city ? (
          <>
            <span>•</span>
            <span>{rest.city}</span>
          </>
        ) : null}
      </div>

      {(hasDist || hasEta) && (
        <div className="distance-eta-chips">
          {hasDist && (
            <span className="metric-chip distance">
              📍 {rest.distance_km.toFixed(1)} km
            </span>
          )}
          {hasEta && (
            <span className="metric-chip eta">⏱ {rest.eta_minutes} min</span>
          )}
        </div>
      )}

      <div className="card-btn-row">
        <button
          type="button"
          className="card-action-btn secondary"
          disabled={disabled || !rest.is_open}
          onClick={(e) => {
            e.stopPropagation();
            onOpenMenu(rest);
          }}
        >
          {rest.is_open ? "View menu" : "Closed"}
        </button>
        {onStartGroup && rest.is_open && (
          <button
            type="button"
            className="card-action-btn group-btn"
            disabled={disabled}
            onClick={(e) => {
              e.stopPropagation();
              onStartGroup(rest.id);
            }}
          >
            Group order
          </button>
        )}
      </div>
    </article>
  );
}

function splitDishVariant(name) {
  const raw = String(name || "");
  const match = raw.match(/^(.*?)\s*\(([^)]+)\)\s*$/);
  if (!match) return { baseName: raw, variant: "" };
  return { baseName: match[1].trim(), variant: match[2].trim() };
}

function DishCard({ dish, user, onAddDish, showRestaurant = false }) {
  const [adding, setAdding] = useState(false);
  const [addedFlash, setAddedFlash] = useState(false);
  const [cardError, setCardError] = useState("");
  const { baseName, variant } = splitDishVariant(dish.name);
  const visual = getDishVisual(baseName);
  const whyTags = buildWhyTags(dish, user);
  const dishLoc = showRestaurant
    ? formatLocationLine(dish.restaurant_city, dish.distance_km, dish.eta_minutes)
    : "";

  async function handleAdd() {
    setCardError("");
    setAdding(true);
    try {
      await onAddDish(dish.id);
      setAddedFlash(true);
      setTimeout(() => setAddedFlash(false), 1400);
    } catch (err) {
      setCardError(friendlyCartError(err.message));
    } finally {
      setAdding(false);
    }
  }

  return (
    <article className={`food-card dish-card ${dish.over_budget ? "over-budget-card" : ""}`}>
      <div className={`card-visual-band ${visual.cls}`} aria-hidden="true">
        <span className="card-visual-emoji">{visual.emoji}</span>
        <span className="card-visual-rating">⭐ {Number(dish.rating || 0).toFixed(1)}</span>
      </div>
      {showRestaurant && dish.restaurant_name && (
        <div className="dish-rest-badge">
          <span className="dish-rest-name">
            🍽️ {dish.restaurant_name}
            {typeof dish.restaurant_rating === "number"
              ? ` • ⭐ ${dish.restaurant_rating.toFixed(1)}`
              : ""}
          </span>
          {(typeof dish.distance_km === "number" ||
            typeof dish.eta_minutes === "number" ||
            dishLoc) && (
            <div className="distance-eta-chips compact">
              {typeof dish.distance_km === "number" && (
                <span className="metric-chip distance">
                  📍 {dish.distance_km.toFixed(1)} km
                </span>
              )}
              {typeof dish.eta_minutes === "number" && (
                <span className="metric-chip eta">⏱ {dish.eta_minutes} min</span>
              )}
              {typeof dish.distance_km !== "number" &&
                typeof dish.eta_minutes !== "number" &&
                dishLoc && <span className="dish-rest-loc">{dishLoc}</span>}
            </div>
          )}
        </div>
      )}
      <div className="food-card-top">
        <div className="dish-title-row">
          <VegDot vegType={dish.veg_type} isVeg={dish.is_veg} />
          <div>
            <h4 className="food-card-title">{baseName}</h4>
            {variant && <span className="variant-pill">{variant}</span>}
          </div>
        </div>
        <strong className="dish-price">₹{dish.price}</strong>
      </div>

      <div className="food-card-meta">
        <span>⭐ {Number(dish.rating || 0).toFixed(1)}</span>
        <SpiceIndicator level={dish.spice_level} />
        {dish.over_budget && (
          <span className="allergen-pill">Over budget</span>
        )}
      </div>

      {whyTags.length > 0 && (
        <div className="why-tags-row" aria-label="Why this dish">
          {whyTags.map((tag) => (
            <span key={tag} className="why-tag">
              ✓ {tag}
            </span>
          ))}
        </div>
      )}

      {dish.allergens?.length > 0 && (
        <div className="allergen-row">
          {dish.allergens.map((a) => (
            <span key={a} className="allergen-pill">
              ⚠️ {a}
            </span>
          ))}
        </div>
      )}

      {dish.description ? (
        <p className="dish-desc">{dish.description}</p>
      ) : null}

      <button
        type="button"
        className={`card-action-btn primary ${addedFlash ? "added" : ""}`}
        disabled={adding}
        onClick={handleAdd}
      >
        {adding ? "Adding..." : addedFlash ? "✓ Added" : "Add +"}
      </button>

      {cardError && <div className="card-error">{cardError}</div>}
    </article>
  );
}

function BillConfirmCard({ data, decision, streaming, onConfirm, onCancel }) {
  const [paymentMethod, setPaymentMethod] = useState(() => {
    if (data?.payment_selected && ["cod", "upi"].includes(String(data?.payment_method || "").toLowerCase())) {
      return String(data.payment_method).toLowerCase();
    }
    return "";
  });
  const nameMissing =
    Boolean(data.name_missing) ||
    !data.delivery_name ||
    !String(data.delivery_name).trim();
  const paymentMissing = !paymentMethod;
  const locked = Boolean(decision) || streaming || nameMissing || paymentMissing;
  const items = data?.items || [];
  const billLoc = formatLocationLine(
    data.restaurant_city,
    data.distance_km,
    null
  );

  return (
    <article className="bill-card">
      <div className="bill-header">
        <div>
          <div className="bill-eyebrow">
            {nameMissing ? "⚠️ Details Needed" : "🧾 Order Preview"}
          </div>
          <h4 className="bill-rest">{data.restaurant_name || data.restaurant_id}</h4>
          {billLoc && <div className="food-card-location">{billLoc}</div>}
        </div>
        <span className="bill-eta">⏱ {data.eta_minutes} min</span>
      </div>

      <div className="bill-items">
        {items.map((item) => (
          <div key={item.dish_id} className="bill-item-row">
            <span>
              {item.quantity} × {item.name}
            </span>
            <strong>₹{item.line_total}</strong>
          </div>
        ))}
      </div>

      <div className="bill-total-row">
        <span>Total</span>
        <span>₹{data.total}</span>
      </div>

      <div className="bill-address">
        <span>👤 </span>
        {nameMissing ? (
          <span className="bill-warn">Delivery name is missing — please share your full name with Genie</span>
        ) : (
          <span>
            <strong>Name:</strong> {data.delivery_name}
          </span>
        )}
      </div>

      <div className="bill-address">
        <span>📍 </span>
        {data.address_missing ? (
          <span className="bill-warn">Delivery address is missing — please share it with Genie</span>
        ) : (
          <span>
            <strong>Address:</strong> {data.delivery_address}
          </span>
        )}
      </div>

      <div className="bill-address">
        <span>📱 </span>
        {data.mobile_missing || !data.delivery_mobile ? (
          <span className="bill-warn">Mobile number is missing</span>
        ) : (
          <span>
            <strong>Mobile:</strong> {data.delivery_mobile}
          </span>
        )}
      </div>

      <div className="payment-selector" role="radiogroup" aria-label="Payment method">
        <div className="payment-selector-title">Payment method</div>
        <div className="payment-selector-row">
          <button
            type="button"
            role="radio"
            aria-checked={paymentMethod === "cod"}
            className={`payment-btn ${paymentMethod === "cod" ? "selected" : ""}`}
            disabled={Boolean(decision) || streaming}
            onClick={() => setPaymentMethod("cod")}
          >
            💵 Cash on Delivery
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={paymentMethod === "upi"}
            className={`payment-btn ${paymentMethod === "upi" ? "selected" : ""}`}
            disabled={Boolean(decision) || streaming}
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
        {!paymentMethod && !decision && (
          <div className="payment-hint">Choose payment to continue</div>
        )}
      </div>

      {nameMissing && (
        <div className="bill-address">
          <span className="bill-warn">
            Please share your full delivery name before confirming this order.
          </span>
        </div>
      )}

      <div className="bill-actions">
        <button
          type="button"
          className="bill-btn confirm"
          disabled={locked}
          onClick={() => onConfirm(paymentMethod)}
        >
          ✅ Yes, place order
        </button>
        <button
          type="button"
          className="bill-btn cancel"
          disabled={Boolean(decision) || streaming}
          onClick={onCancel}
        >
          ❌ Hold on
        </button>
      </div>

      {decision && (
        <div className="bill-decision">
          {decision === "confirm"
            ? "Confirmation sent..."
            : "Okay, holding your order."}
        </div>
      )}
    </article>
  );
}

export default function ResultCards({
  msgId,
  steps,
  restaurantMap,
  lastCraving,
  streaming,
  user,
  onSendMessage,
  onAddDish,
  onPreviewDecision,
  onStartGroup,
}) {
  if (!steps || steps.length === 0) return null;

  return (
    <div className="result-cards-stack">
      {steps.map((step, idx) => {
        if (!step.data) return null;

        if (step.tool === "search_restaurants" && Array.isArray(step.data) && step.data.length > 0) {
          return (
            <div key={`rc-${idx}`} className="cards-grid">
              {step.data.slice(0, 5).map((rest) => (
                <RestaurantCard
                  key={rest.id}
                  rest={rest}
                  disabled={streaming}
                  onOpenMenu={(r) => onSendMessage(buildMenuPrompt(r, lastCraving))}
                  onStartGroup={onStartGroup}
                />
              ))}
            </div>
          );
        }

        if (step.tool === "search_dishes" && Array.isArray(step.data) && step.data.length > 0) {
          const dishes = step.data.slice(0, 8);
          return (
            <div key={`sd-${idx}`} className="menu-section">
              <div className="cards-grid">
                {dishes.map((dish) => (
                  <DishCard
                    key={`${dish.restaurant_id || "r"}-${dish.id}`}
                    dish={dish}
                    user={user}
                    showRestaurant
                    onAddDish={onAddDish}
                  />
                ))}
              </div>
            </div>
          );
        }

        if (step.tool === "get_menu" && Array.isArray(step.data) && step.data.length > 0) {
          const safeDishes = step.data.filter((d) => !d.unsafe_reason).slice(0, 8);
          if (safeDishes.length === 0) return null;
          const restId = step.args?.restaurant_id;
          const restInfo = restId && restaurantMap ? restaurantMap[restId] : null;
          const restLabel = restInfo?.name || restId || "Restaurant";
          const menuLoc = restInfo
            ? formatLocationLine(restInfo.city, restInfo.distance_km, restInfo.eta_minutes)
            : "";
          return (
            <div key={`dc-${idx}`} className="menu-section">
              {(restInfo || restId) && (
                <div className="menu-section-header">
                  <strong>🍽️ {restLabel}</strong>
                  {restInfo &&
                  (typeof restInfo.distance_km === "number" ||
                    typeof restInfo.eta_minutes === "number") ? (
                    <div className="distance-eta-chips compact">
                      {typeof restInfo.distance_km === "number" && (
                        <span className="metric-chip distance">
                          📍 {restInfo.distance_km.toFixed(1)} km
                        </span>
                      )}
                      {typeof restInfo.eta_minutes === "number" && (
                        <span className="metric-chip eta">
                          ⏱ {restInfo.eta_minutes} min
                        </span>
                      )}
                    </div>
                  ) : (
                    menuLoc && <span className="food-card-location">{menuLoc}</span>
                  )}
                </div>
              )}
              <div className="cards-grid">
                {safeDishes.map((dish) => (
                  <DishCard key={dish.id} dish={dish} user={user} onAddDish={onAddDish} />
                ))}
              </div>
              <div className="card-btn-row">
                {step.hasMore && (
                  <button
                    type="button"
                    className="card-action-btn secondary"
                    disabled={streaming}
                    onClick={() =>
                      onSendMessage(
                        `Show more dishes from ${restLabel}${restId ? ` (${restId})` : ""}`
                      )
                    }
                  >
                    + More dishes
                  </button>
                )}
                <button
                  type="button"
                  className="card-action-btn secondary"
                  disabled={streaming}
                  onClick={() =>
                    onSendMessage(
                      `Show the full menu for ${restLabel}${restId ? ` (${restId})` : ""}`
                    )
                  }
                >
                  View full menu
                </button>
              </div>
            </div>
          );
        }

        if (step.tool === "preview_order" && typeof step.data === "object") {
          return (
            <BillConfirmCard
              key={`bc-${idx}`}
              data={step.data}
              decision={step.decision}
              streaming={streaming}
              onConfirm={(chosenPayment) => {
                const pm = chosenPayment === "upi" ? "upi" : "cod";
                const label = pm === "upi" ? "UPI (payment_method=upi)" : "Cash on Delivery (payment_method=cod)";
                onPreviewDecision(msgId, idx, "confirm");
                onSendMessage(`Yes, confirmed. Please place the order using ${label}.`);
              }}
              onCancel={() => {
                onPreviewDecision(msgId, idx, "cancel");
                onSendMessage("Hold on, please do not place the order yet.");
              }}
            />
          );
        }

        return null;
      })}
    </div>
  );
}
