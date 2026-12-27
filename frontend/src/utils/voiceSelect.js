export const DEFAULT_UTTERANCE_LANG = "en-IN";
export const ALLOWED_RECOGNITION_LANGS = new Set(["hi-IN", "en-IN"]);
export const DEFAULT_RECOGNITION_LANG = "hi-IN";

export const FEMALE_VOICE_PRIORITY = [
  "google uk english female",
  "google हिन्दी",
  "veena",
  "heera",
  "kalpana",
  "swara",
  "lekha",
  "aria",
  "jenny",
  "samantha",
  "google us english",
  "zira", // last resort only within allowed languages
];

const MALE_BLACKLIST = ["ravi", "hemant", "david", "mark", "george", "male"];
const FEMALE_NAME_RE =
  /female|woman|veena|heera|kalpana|swara|aria|jenny|samantha|lekha|neerja|aditi|priya|karen|moira|tessa|victoria|susan|hazel|libby/i;

export function normalizeVoiceLang(lang) {
  return String(lang || "")
    .trim()
    .replace(/_/g, "-")
    .toLowerCase();
}

export function getVoiceLangTier(lang) {
  const norm = normalizeVoiceLang(lang);
  if (!norm) return -1;
  if (norm === "en-in" || norm.startsWith("en-in-")) return 0;
  if (norm === "hi-in" || norm.startsWith("hi-in-")) return 1;
  if (
    norm === "en-gb" ||
    norm.startsWith("en-gb-") ||
    norm === "en-us" ||
    norm.startsWith("en-us-") ||
    norm === "en"
  ) {
    return 2;
  }
  return -1;
}

export function isAllowedVoiceLang(lang) {
  return getVoiceLangTier(lang) >= 0;
}

function isBlacklistedMale(voice) {
  const name = String(voice?.name || "").toLowerCase();
  return MALE_BLACKLIST.some((m) => name.includes(m));
}

function pickSoftFemaleInPool(pool) {
  if (!pool || pool.length === 0) return null;
  const nonMale = pool.filter((v) => !isBlacklistedMale(v));
  const candidates = nonMale.length > 0 ? nonMale : pool;

  for (const target of FEMALE_VOICE_PRIORITY) {
    const match = nonMale.find((v) =>
      String(v.name || "").toLowerCase().includes(target)
    );
    if (match) return match;
  }

  const namedFemale = nonMale.find((v) => FEMALE_NAME_RE.test(v.name || ""));
  if (namedFemale) return namedFemale;

  return candidates[0] || null;
}

/**
 * Pick the best soft female voice STRICTLY within allowed languages:
 *   Tier 0: en-IN
 *   Tier 1: hi-IN
 *   Tier 2: en-GB / en-US / en
 * Never selects es/zh/fr/de or any other unsupported language voice.
 * Returns null if no allowed voice exists (caller falls back to lang="en-IN" default voice).
 */
export function selectBestFemaleVoice(voices) {
  if (!Array.isArray(voices) || voices.length === 0) return null;

  for (const tier of [0, 1, 2]) {
    const tierVoices = voices.filter((v) => getVoiceLangTier(v?.lang) === tier);
    if (tierVoices.length > 0) {
      return pickSoftFemaleInPool(tierVoices);
    }
  }

  return null;
}

/**
 * Resolve the voice + explicit BCP-47 lang to assign on SpeechSynthesisUtterance.
 * Always returns lang="en-IN" so utterance.lang is never left unset.
 * Never returns a voice outside allowed languages.
 */
export function resolveSpeechTarget(lockedVoice, voices = []) {
  if (lockedVoice && isAllowedVoiceLang(lockedVoice.lang)) {
    return { voice: lockedVoice, lang: DEFAULT_UTTERANCE_LANG };
  }
  const picked = selectBestFemaleVoice(voices);
  if (picked) {
    return { voice: picked, lang: DEFAULT_UTTERANCE_LANG };
  }
  return { voice: null, lang: DEFAULT_UTTERANCE_LANG };
}

export function resolveRecognitionLang(langCode) {
  return ALLOWED_RECOGNITION_LANGS.has(langCode)
    ? langCode
    : DEFAULT_RECOGNITION_LANG;
}

export const SPOKEN_BUDGET_PROMPT_EN =
  "What is your budget? You can choose three hundred, five hundred, one thousand, or no limit.";
export const SPOKEN_BUDGET_PROMPT_HI =
  "Aapka budget kitna rakhen? three hundred, five hundred, one thousand, ya no limit?";

const ENGLISH_DIGIT_WORDS = {
  zero: "0",
  oh: "0",
  one: "1",
  two: "2",
  three: "3",
  four: "4",
  five: "5",
  six: "6",
  seven: "7",
  eight: "8",
  nine: "9",
};
const ENGLISH_TEENS = {
  ten: "10",
  eleven: "11",
  twelve: "12",
  thirteen: "13",
  fourteen: "14",
  fifteen: "15",
  sixteen: "16",
  seventeen: "17",
  eighteen: "18",
  nineteen: "19",
};
const ENGLISH_TENS = {
  twenty: 20,
  thirty: 30,
  forty: 40,
  fifty: 50,
  sixty: 60,
  seventy: 70,
  eighty: 80,
  ninety: 90,
};

const PHONE_WORD_TOKEN_RE =
  /(?:\+?\s*91[\s,\-]+)?(?:(?:\d{1,10}|zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s,\-]+){1,14}(?:\d{1,10}|zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)/gi;

const MOBILE_GROUPED_RE =
  /(?<![₹\d])(?<!Rs\s)(?<!Rs\.\s)(?:(\+?91)[\s,\-]?)?([6-9](?:[\s,\-]?\d){9})(?!\d)/g;

function collapsePhoneWordTokens(rawMatch) {
  const tokens = String(rawMatch || "")
    .trim()
    .split(/[\s,\-]+/)
    .map((t) => t.toLowerCase())
    .filter(Boolean);
  if (tokens.length === 0) return null;
  if (!tokens.some((t) => !/^\d+$/.test(t) && !t.startsWith("+"))) return null;

  let prefix = "";
  let i = 0;
  if (tokens[0] === "+91") {
    prefix = "+91";
    i = 1;
  }
  let out = "";
  while (i < tokens.length) {
    const tok = tokens[i];
    if (/^\d+$/.test(tok)) {
      out += tok;
      i += 1;
    } else if (tok in ENGLISH_DIGIT_WORDS) {
      out += ENGLISH_DIGIT_WORDS[tok];
      i += 1;
    } else if (tok in ENGLISH_TEENS) {
      out += ENGLISH_TEENS[tok];
      i += 1;
    } else if (tok in ENGLISH_TENS) {
      let val = ENGLISH_TENS[tok];
      const next = tokens[i + 1];
      if (next && next in ENGLISH_DIGIT_WORDS && next !== "zero" && next !== "oh") {
        val += Number(ENGLISH_DIGIT_WORDS[next]);
        i += 2;
      } else {
        i += 1;
      }
      out += String(val);
    } else {
      return null;
    }
  }
  if (!prefix && out.startsWith("91") && out.length === 12) {
    prefix = "91";
    out = out.slice(2);
  }
  if (out.length === 10 && /^[6-9]/.test(out)) {
    return { prefix, digits: out };
  }
  return null;
}

export function normalizeMobilesPlainDigits(raw) {
  let s = String(raw || "");
  s = s.replace(PHONE_WORD_TOKEN_RE, (match, offset) => {
    if (offset > 0 && s[offset - 1] === "₹") return match;
    const collapsed = collapsePhoneWordTokens(match);
    if (!collapsed) return match;
    return collapsed.prefix ? `${collapsed.prefix} ${collapsed.digits}` : collapsed.digits;
  });
  s = s.replace(MOBILE_GROUPED_RE, (match, cc, num) => {
    const digits = String(num || "").replace(/\D+/g, "");
    if (digits.length !== 10) return match;
    return cc ? `${cc} ${digits}` : digits;
  });
  return s;
}

const FINAL_ORDER_NOTICE_RE =
  /order\s+(?:has\s+been\s+|is\s+)?placed|placed\s+successfully|order\s+confirmed|accepted\s+by\s+(?:the\s+)?restaurant|being\s+prepared|out\s+for\s+delivery|has\s+been\s+delivered|has\s+been\s+cancelled|order\s+cancelled/i;

const EXPECTS_INPUT_RE =
  /\?\s*$|which\s+(?:one|restaurant)|choose|select|batao|bataiye|chunein|would\s+you\s+like|shall\s+i|should\s+i|please\s+share|let\s+me\s+know|anything\s+else|aur\s+kuch|are\s+you\s+sure|pakka\s+order/i;

/**
 * Decide whether hands-free auto-mic should start 5s after TTS finishes.
 * Never auto-starts after final order confirmations or tracking status updates.
 */
export function shouldAutoStartMic(replyText, { isFinalOrderNotice = false } = {}) {
  if (isFinalOrderNotice) return false;
  const text = String(replyText || "").trim();
  if (!text) return false;
  if (text.endsWith("?")) return true;
  if (FINAL_ORDER_NOTICE_RE.test(text)) return false;
  return EXPECTS_INPUT_RE.test(text);
}

