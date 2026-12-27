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
