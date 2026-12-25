async function parseJsonOrError(resp) {
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (!resp.ok) {
    const detail =
      (data && typeof data.detail === "string" && data.detail) ||
      (data && Array.isArray(data.detail) && data.detail[0]?.msg) ||
      `Request failed (${resp.status})`;
    const err = new Error(detail);
    err.status = resp.status;
    throw err;
  }
  return data;
}

export async function createDemoToken() {
  const resp = await fetch("/api/eval/token", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      diet: "veg",
      allergens: ["peanut"],
      city: "Bengaluru",
      budget: 500,
    }),
  });
  return parseJsonOrError(resp);
}

export async function loginUser({ email, password }) {
  const resp = await fetch("/api/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  return parseJsonOrError(resp);
}

export async function signupUser(payload) {
  const resp = await fetch("/api/signup", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrError(resp);
}

export async function fetchMe(token) {
  const resp = await fetch("/api/me", {
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseJsonOrError(resp);
}

export async function updateMeApi(token, payload) {
  const resp = await fetch("/api/me", {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(payload),
  });
  return parseJsonOrError(resp);
}

export async function fetchCart(token) {
  const resp = await fetch("/api/cart", {
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseJsonOrError(resp);
}

export async function addToCartApi(token, dishId, quantity = 1) {
  const resp = await fetch("/api/cart/add", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ dish_id: dishId, quantity }),
  });
  return parseJsonOrError(resp);
}

export async function setCartQuantityApi(token, dishId, quantity) {
  const resp = await fetch(`/api/cart/items/${encodeURIComponent(dishId)}`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ quantity }),
  });
  return parseJsonOrError(resp);
}

export async function clearCartApi(token) {
  const resp = await fetch("/api/cart", {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseJsonOrError(resp);
}

export async function fetchOrders(token) {
  const resp = await fetch("/api/orders", {
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseJsonOrError(resp);
}

export async function fetchOrderByRef(token, orderRef) {
  const resp = await fetch(`/api/orders/${encodeURIComponent(orderRef)}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseJsonOrError(resp);
}

export async function cancelOrderApi(token, orderRef) {
  const resp = await fetch(
    `/api/orders/${encodeURIComponent(orderRef)}/cancel`,
    {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
    }
  );
  return parseJsonOrError(resp);
}

export async function streamAgentChat({ token, message, sessionId, onEvent, signal }) {
  const resp = await fetch("/api/agent/chat/stream", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({
      message,
      session_id: sessionId || undefined,
    }),
    signal,
  });

  if (!resp.ok) {
    await parseJsonOrError(resp);
  }
  if (!resp.body) {
    throw new Error("Streaming response body missing.");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      const lines = frame.split("\n");
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        let event = null;
        try {
          event = JSON.parse(jsonStr);
        } catch {
          continue;
        }
        onEvent(event);
      }
    }
  }
}
