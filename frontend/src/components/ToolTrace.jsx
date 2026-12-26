import React, { useState } from "react";

const TOOL_LABELS = {
  search_restaurants: {
    running: "🔍 Searching restaurants...",
    done: "🔍 Searched restaurants",
    detail: "Searched restaurants",
  },
  search_dishes: {
    running: "🍲 Searching dishes...",
    done: "🍲 Searched dishes",
    detail: "Searched dishes",
  },
  get_menu: {
    running: "📋 Checking the menu...",
    done: "📋 Checked the menu",
    detail: "Checked the menu",
  },
  add_to_cart: {
    running: "🛒 Adding to cart...",
    done: "🛒 Updated cart",
    detail: "Updated cart",
  },
  view_cart: {
    running: "🧺 Checking your cart...",
    done: "🧺 Checked your cart",
    detail: "Checked your cart",
  },
  preview_order: {
    running: "🧾 Preparing bill preview...",
    done: "🧾 Prepared bill preview",
    detail: "Prepared bill preview",
  },
  place_order: {
    running: "🎉 Placing your order...",
    done: "🎉 Placed your order",
    detail: "Placed your order",
  },
  track_order: {
    running: "🛵 Tracking your order...",
    done: "🛵 Tracked your order",
    detail: "Tracked your order",
  },
  cancel_order: {
    running: "✖️ Cancelling your order...",
    done: "✖️ Cancelled your order",
    detail: "Cancelled your order",
  },
  save_contact_details: {
    running: "📍 Saving delivery details...",
    done: "📍 Saved delivery details",
    detail: "Saved delivery details",
  },
  save_city: {
    running: "🏙️ Updating your city...",
    done: "🏙️ Updated your city",
    detail: "Updated your city",
  },
  set_cart_quantity: {
    running: "✏️ Updating item quantity...",
    done: "✏️ Updated item quantity",
    detail: "Updated item quantity",
  },
  clear_cart: {
    running: "🧹 Clearing cart...",
    done: "🧹 Cleared cart",
    detail: "Cleared cart",
  },
  save_budget: {
    running: "💰 Saving budget...",
    done: "💰 Saved budget",
    detail: "Saved budget",
  },
  get_weather_suggestion: {
    running: "🌤️ Checking weather & time...",
    done: "🌤️ Checked weather & time",
    detail: "Checked weather & time",
  },
};

function isEmptyOrFailed(step) {
  if (step.status !== "done") return false;
  const summary = String(step.summary || "").trim();
  if (!summary) return false;
  if (/^ERROR:/i.test(summary)) return true;
  if (/^Returned\s+0\b/i.test(summary)) return true;
  return false;
}

function getToolMeta(tool) {
  return (
    TOOL_LABELS[tool] || {
      running: "⚙️ Working...",
      done: "⚙️ Completed step",
      detail: "Completed step",
    }
  );
}

export default function ToolTrace({ steps }) {
  const [expanded, setExpanded] = useState(false);

  if (!steps || steps.length === 0) return null;

  const runningSteps = steps.filter((s) => s.status !== "done");
  const activeStep = runningSteps.length > 0 ? runningSteps[runningSteps.length - 1] : null;
  const completedSteps = steps.filter((s) => s.status === "done");

  const successfulSummaryParts = [];
  const seenLabels = new Set();
  for (const step of completedSteps) {
    if (isEmptyOrFailed(step)) continue;
    const label = getToolMeta(step.tool).done;
    if (!seenLabels.has(label)) {
      seenLabels.add(label);
      successfulSummaryParts.push(label);
    }
  }

  const hasFailedOrEmpty = completedSteps.some(isEmptyOrFailed);
  const summaryText =
    successfulSummaryParts.length > 0
      ? successfulSummaryParts.join(" · ")
      : completedSteps.length > 0 && hasFailedOrEmpty
        ? "🔎 Checked, no direct match found"
        : "";

  return (
    <div className="tool-trace" aria-label="Tool activity">
      {activeStep && (
        <div className="tool-step running">
          <span className="tool-spinner" aria-hidden="true" />
          <span>{getToolMeta(activeStep.tool).running}</span>
        </div>
      )}

      {completedSteps.length > 0 && (
        <div className="tool-summary-bar">
          <span className="tool-summary-line">{summaryText}</span>
          <button
            type="button"
            className="tool-details-toggle"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
          >
            {expanded ? "Hide ▴" : "Details ▾"}
          </button>
        </div>
      )}

      {expanded && completedSteps.length > 0 && (
        <div className="tool-details-list">
          {completedSteps.map((step, idx) => {
            const meta = getToolMeta(step.tool);
            const muted = isEmptyOrFailed(step);
            return (
              <div
                key={`${step.tool}-${idx}`}
                className={`tool-detail-row ${muted ? "muted" : "done"}`}
              >
                <span className="tool-detail-icon">{muted ? "○" : "✓"}</span>
                <span className="tool-detail-label">{meta.detail}</span>
                <span className="tool-raw">{step.tool}</span>
                <span className="tool-detail-summary">
                  {muted
                    ? `— tried, nothing found${step.summary ? ` (${step.summary})` : ""}`
                    : step.summary
                      ? `— ${step.summary}`
                      : ""}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
