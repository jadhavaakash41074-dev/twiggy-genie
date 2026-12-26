async function parseJsonOrError(resp) {
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    let code = null;
    if (data && typeof data.detail === "string") {
      detail = data.detail;
    } else if (data && data.detail && typeof data.detail === "object" && !Array.isArray(data.detail)) {
      detail = data.detail.message || detail;
      code = data.detail.code || null;
    } else if (data && Array.isArray(data.detail) && data.detail[0]?.msg) {
      detail = data.detail[0].msg;
    }
    const err = new Error(detail);
    err.status = resp.status;
    if (code) err.code = code;
    throw err;
  }
  return data;
}

export async function createDemoToken() {
  const resp = await fetch("/api/eval/token", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: "Guest" }),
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

export async function fetchWeather(city) {
  if (!city) return null;
  try {
    const resp = await fetch(`/api/weather?city=${encodeURIComponent(city)}`);
    if (!resp.ok) return null;
    const data = await resp.json();
    return data && data.available ? data : null;
  } catch {
    return null;
  }
}

export async function fetchPublicMenuApi(restaurantId, token = "") {
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  const resp = await fetch(
    `/api/restaurants/${encodeURIComponent(
      restaurantId
    )}/menu?include_unsafe=true&include_over_budget=true&limit=30`,
    { headers }
  );
  return parseJsonOrError(resp);
}

export async function createGroupApi(token, restaurantId) {
  const resp = await fetch("/api/groups", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ restaurant_id: restaurantId }),
  });
  return parseJsonOrError(resp);
}

export async function fetchGroupApi(code) {
  const resp = await fetch(`/api/groups/${encodeURIComponent(code)}`);
  return parseJsonOrError(resp);
}

export async function joinGroupApi(code, displayName) {
  const resp = await fetch(`/api/groups/${encodeURIComponent(code)}/join`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ display_name: displayName }),
  });
  return parseJsonOrError(resp);
}

export async function addGroupItemApi(
  code,
  dishId,
  quantity = 1,
  { token = "", guestToken = "" } = {}
) {
  const headers = { "Content-Type": "application/json" };
  if (guestToken) {
    headers["X-Guest-Token"] = guestToken;
  } else if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const resp = await fetch(`/api/groups/${encodeURIComponent(code)}/items`, {
    method: "POST",
    headers,
    body: JSON.stringify({ dish_id: dishId, quantity }),
  });
  return parseJsonOrError(resp);
}

export async function deleteGroupItemApi(
  code,
  itemId,
  { token = "", guestToken = "" } = {}
) {
  const headers = {};
  if (guestToken) {
    headers["X-Guest-Token"] = guestToken;
  } else if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const resp = await fetch(
    `/api/groups/${encodeURIComponent(code)}/items/${encodeURIComponent(itemId)}`,
    {
      method: "DELETE",
      headers,
    }
  );
  return parseJsonOrError(resp);
}

export async function placeGroupOrderApi(
  token,
  code,
  { confirmationId = null, confirmHighValue = false, paymentMethod = "cod" } = {}
) {
  const resp = await fetch(`/api/groups/${encodeURIComponent(code)}/place`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({
      confirmation_id: confirmationId || undefined,
      confirm_high_value: confirmHighValue,
      payment_method: paymentMethod || "cod",
    }),
  });
  return parseJsonOrError(resp);
}

export async function transcribeVoiceApi(token, audioBlob, durationSeconds) {
  const form = new FormData();
  const ext = String(audioBlob?.type || "").includes("mp4")
    ? "mp4"
    : String(audioBlob?.type || "").includes("ogg")
      ? "ogg"
      : "webm";
  form.append("audio", audioBlob, `voice.${ext}`);
  if (typeof durationSeconds === "number" && Number.isFinite(durationSeconds)) {
    form.append("duration_seconds", durationSeconds.toFixed(2));
  }
  const resp = await fetch("/api/voice/transcribe", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
    },
    body: form,
  });
  return parseJsonOrError(resp);
}

export async function streamAgentChat({
  token,
  message,
  sessionId,
  viaVoice = false,
  onEvent,
  signal,
}) {
  const resp = await fetch("/api/agent/chat/stream", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({
      message,
      session_id: sessionId || undefined,
      via_voice: Boolean(viaVoice),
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
