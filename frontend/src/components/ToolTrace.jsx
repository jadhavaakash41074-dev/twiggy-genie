import React from "react";

const TOOL_LABELS = {
  search_restaurants: {
    running: "🔍 Restaurants dhundh raha hai...",
    done: "🔍 Restaurants mil gaye",
  },
  get_menu: {
    running: "📋 Menu dekh raha hai...",
    done: "📋 Menu dekh liya",
  },
  add_to_cart: {
    running: "🛒 Cart mein add kar raha hai...",
    done: "🛒 Cart update ho gaya",
  },
  view_cart: {
    running: "🧺 Cart check kar raha hai...",
    done: "🧺 Cart check kiya",
  },
  preview_order: {
    running: "🧾 Bill preview bana raha hai...",
    done: "🧾 Bill preview ready",
  },
  place_order: {
    running: "🎉 Order place kar raha hai...",
    done: "🎉 Order place ho gaya",
  },
  track_order: {
    running: "🛵 Order track kar raha hai...",
    done: "🛵 Order status mila",
  },
  cancel_order: {
    running: "✖️ Order cancel kar raha hai...",
    done: "✖️ Order cancel ho gaya",
  },
  save_contact_details: {
    running: "📍 Address & mobile save kar raha hai...",
    done: "📍 Delivery details save ho gayi",
  },
  set_cart_quantity: {
    running: "✏️ Cart quantity update kar raha hai...",
    done: "✏️ Cart quantity update ho gayi",
  },
  clear_cart: {
    running: "🧹 Cart khaali kar raha hai...",
    done: "🧹 Cart khaali ho gaya",
  },
  save_budget: {
    running: "💰 Budget save kar raha hai...",
    done: "💰 Budget save ho gaya",
  },
};

export default function ToolTrace({ steps }) {
  if (!steps || steps.length === 0) return null;

  return (
    <div className="tool-trace" aria-label="Tool activity">
      {steps.map((step, idx) => {
        const meta = TOOL_LABELS[step.tool] || {
          running: `⚙️ ${step.tool} chal raha hai...`,
          done: `⚙️ ${step.tool} done`,
        };
        const isDone = step.status === "done";
        const isError = isDone && String(step.summary || "").startsWith("ERROR:");
        const cls = isError ? "error" : isDone ? "done" : "running";
        return (
          <div key={`${step.tool}-${idx}`} className={`tool-step ${cls}`}>
            {!isDone && <span className="tool-dot" />}
            {isDone && <span>{isError ? "⚠️" : "✓"}</span>}
            <span>{isDone ? meta.done : meta.running}</span>
            <span className="tool-raw">{step.tool}</span>
            {isDone && step.summary && (
              <span className="tool-summary">— {step.summary}</span>
            )}
          </div>
        );
      })}
    </div>
  );
}
