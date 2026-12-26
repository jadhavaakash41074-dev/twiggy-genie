import React, { useState } from "react";
import { updateMeApi } from "../api/client.js";
import { validateIndianMobile } from "../utils/mobile.js";
import OrderHistoryList from "./OrderHistoryList.jsx";

const CITIES = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"];
const ALLERGEN_OPTIONS = [
  "dairy",
  "egg",
  "gluten",
  "peanut",
  "shellfish",
  "soy",
  "tree_nut",
];

export default function ProfileModal({
  token,
  user,
  orders,
  onReorder,
  onSaved,
  onClose,
}) {
  const [name, setName] = useState(user.name || "");
  const [city, setCity] = useState(user.city || "");
  const [diet, setDiet] = useState(user.diet || "veg");
  const [allergens, setAllergens] = useState(user.allergens || []);
  const [budget, setBudget] = useState(user.budget ? String(user.budget) : "");
  const [address, setAddress] = useState(user.address || "");
  const [mobile, setMobile] = useState(user.mobile || "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  function toggleAllergen(item) {
    setAllergens((prev) =>
      prev.includes(item) ? prev.filter((a) => a !== item) : [...prev, item]
    );
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    const mobCheck = validateIndianMobile(mobile);
    if (!mobCheck.valid) {
      setError(mobCheck.error);
      return;
    }
    setSaving(true);
    try {
      const payload = {
        name: name.trim(),
        city: city || null,
        diet,
        allergens,
        budget: budget ? Number(budget) : null,
        address: address.trim() || null,
        mobile: mobCheck.value,
      };
      const updated = await updateMeApi(token, payload);
      onSaved(updated);
      onClose();
    } catch (err) {
      setError(err.message || "Could not save profile.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-label="Edit profile"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h3>👤 Your Profile</h3>
          <button type="button" className="icon-btn" onClick={onClose}>
            Close
          </button>
        </div>

        <form className="form-stack" onSubmit={handleSubmit}>
          <div className="field">
            <label htmlFor="prof-name">Name</label>
            <input
              id="prof-name"
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
            />
          </div>

          <div className="form-row-2">
            <div className="field">
              <label htmlFor="prof-city">City</label>
              <select
                id="prof-city"
                value={city}
                onChange={(e) => setCity(e.target.value)}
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
              <label htmlFor="prof-diet">Diet</label>
              <select
                id="prof-diet"
                value={diet}
                onChange={(e) => setDiet(e.target.value)}
              >
                <option value="veg">Veg</option>
                <option value="jain">Jain</option>
                <option value="eggetarian">Eggetarian</option>
                <option value="nonveg">Non-Veg</option>
              </select>
            </div>
          </div>

          <div className="field">
            <label>Allergens</label>
            <div className="checkbox-grid">
              {ALLERGEN_OPTIONS.map((item) => (
                <label
                  key={item}
                  className={`checkbox-pill ${
                    allergens.includes(item) ? "checked" : ""
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={allergens.includes(item)}
                    onChange={() => toggleAllergen(item)}
                  />
                  <span>{item}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="form-row-2">
            <div className="field">
              <label htmlFor="prof-budget">Budget (₹)</label>
              <input
                id="prof-budget"
                type="number"
                min="1"
                value={budget}
                onChange={(e) => setBudget(e.target.value)}
                placeholder="500"
              />
            </div>
            <div className="field">
              <label htmlFor="prof-mobile">Mobile (India)</label>
              <input
                id="prof-mobile"
                type="text"
                value={mobile}
                onChange={(e) => setMobile(e.target.value)}
                placeholder="+91 98765 43210"
              />
            </div>
          </div>

          <div className="field">
            <label htmlFor="prof-address">Delivery Address</label>
            <input
              id="prof-address"
              type="text"
              value={address}
              onChange={(e) => setAddress(e.target.value)}
              placeholder="HSR Layout, Bengaluru"
            />
          </div>

          {error && <div className="auth-error">{error}</div>}

          <button type="submit" className="submit-btn" disabled={saving}>
            {saving ? "Saving..." : "Save Profile"}
          </button>
        </form>

        {orders && orders.length > 0 && (
          <div className="modal-history-section">
            <OrderHistoryList
              orders={orders}
              onReorder={async (order) => {
                await onReorder(order);
                onClose();
              }}
            />
          </div>
        )}
      </div>
    </div>
  );
}
