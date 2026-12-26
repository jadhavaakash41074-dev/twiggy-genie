import React, { useState } from "react";
import { createDemoToken, loginUser, signupUser } from "../api/client.js";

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

const HERO_CATEGORIES = [
  { label: "🥘 South Indian", craving: "Show me South Indian food" },
  { label: "🍲 North Indian", craving: "Show me North Indian food" },
  { label: "🥟 Street Food", craving: "Show me Street Food" },
  { label: "🍨 Desserts", craving: "Show me Desserts" },
];

export default function AuthScreen({ onAuthenticated }) {
  const [mode, setMode] = useState("login");
  const [loadingDemo, setLoadingDemo] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [city, setCity] = useState("Bengaluru");
  const [diet, setDiet] = useState("veg");
  const [allergens, setAllergens] = useState([]);

  function toggleAllergen(item) {
    setAllergens((prev) =>
      prev.includes(item) ? prev.filter((a) => a !== item) : [...prev, item]
    );
  }

  async function handleDemo(initialCraving = "") {
    setError("");
    setLoadingDemo(true);
    try {
      const res = await createDemoToken();
      await onAuthenticated(res.token, {
        resetSession: true,
        initialMessage: typeof initialCraving === "string" ? initialCraving : "",
      });
    } catch (err) {
      setError(err.message || "Could not start the demo. Please try again.");
    } finally {
      setLoadingDemo(false);
    }
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      if (mode === "login") {
        const res = await loginUser({ email: email.trim(), password });
        await onAuthenticated(res.access_token, { resetSession: true });
      } else {
        const payload = {
          email: email.trim(),
          password,
          name: name.trim() || "Foodie",
          city,
          diet,
          allergens,
        };
        const res = await signupUser(payload);
        await onAuthenticated(res.access_token, { resetSession: true });
      }
    } catch (err) {
      setError(err.message || "Login/Signup failed. Please check your details.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-shell">
      <div className="auth-grid">
        <section className="brand-hero">
          <div className="hero-badge">🍛 Powered by fresh local menus</div>
          <h1 className="hero-title">
            Twiggy <span>Genie</span>
          </h1>
          <p className="hero-tagline">
            Tell Genie what you are craving — in English or Hinglish. It keeps
            track of your diet, allergens, city, and budget so every order is
            safe and effortless.
          </p>

          <button
            type="button"
            className="demo-cta"
            onClick={() => handleDemo("")}
            disabled={loadingDemo || submitting}
          >
            {loadingDemo ? "Starting demo..." : "Try the demo ✨"}
          </button>

          <div className="demo-meta">
            <span className="demo-chip">✨ No setup required — Genie asks your city &amp; preferences</span>
          </div>

          <div className="hero-food-strip">
            {HERO_CATEGORIES.map((cat) => (
              <button
                key={cat.label}
                type="button"
                className="food-pill food-pill-btn"
                disabled={loadingDemo || submitting}
                onClick={() => handleDemo(cat.craving)}
              >
                {cat.label}
              </button>
            ))}
          </div>
        </section>

        <section className="auth-card">
          <div className="auth-tabs">
            <button
              type="button"
              className={`auth-tab ${mode === "login" ? "active" : ""}`}
              onClick={() => {
                setMode("login");
                setError("");
              }}
            >
              Login
            </button>
            <button
              type="button"
              className={`auth-tab ${mode === "signup" ? "active" : ""}`}
              onClick={() => {
                setMode("signup");
                setError("");
              }}
            >
              Sign up
            </button>
          </div>

          <form className="form-stack" onSubmit={handleSubmit}>
            {mode === "signup" && (
              <div className="field">
                <label htmlFor="auth-name">Name</label>
                <input
                  id="auth-name"
                  type="text"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Your name"
                  required
                />
              </div>
            )}

            <div className="field">
              <label htmlFor="auth-email">Email</label>
              <input
                id="auth-email"
                type="email"
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                required
              />
            </div>

            <div className="field">
              <label htmlFor="auth-password">Password</label>
              <input
                id="auth-password"
                type="password"
                autoComplete={mode === "login" ? "current-password" : "new-password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter your password"
                required
              />
            </div>

            {mode === "signup" && (
              <>
                <div className="form-row-2">
                  <div className="field">
                    <label htmlFor="auth-city">City</label>
                    <select
                      id="auth-city"
                      value={city}
                      onChange={(e) => setCity(e.target.value)}
                    >
                      {CITIES.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="field">
                    <label htmlFor="auth-diet">Diet</label>
                    <select
                      id="auth-diet"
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
              </>
            )}

            <button
              type="submit"
              className="submit-btn"
              disabled={submitting || loadingDemo}
            >
              {submitting
                ? "Please wait..."
                : mode === "login"
                ? "Login & Order"
                : "Create Account"}
            </button>
          </form>

          {error && <div className="auth-error">{error}</div>}
        </section>
      </div>
    </div>
  );
}
