import { transliterateToRoman } from "./transliterate.js";

// Phrase-level corrections (longest first to avoid partial shadowing).
const PHRASE_FIXES = [
  [/\bpao\s+bha+ji\b/gi, "pav bhaji"],
  [/\bpav\s+bha+ji\b/gi, "pav bhaji"],
  [/\bpao\s+bhaji\b/gi, "pav bhaji"],
  [/\bsoya\s+chap\b/gi, "soya chaap"],
  [/\bdal\s+makhni\b/gi, "dal makhani"],
  [/\bras\s+malai\b/gi, "rasmalai"],
  [/\bgulab\s+jamoon\b/gi, "gulab jamun"],
  [/\bchhole\s+bhature\b/gi, "chole bhature"],
  [/\bnew\s+dehli\b/gi, "New Delhi"],
  [/\bkar\s+du\b/gi, "kar do"],
];

// Single-word corrections (cities, common dishes, Hinglish order words).
const WORD_FIXES = {
  // 6 dataset cities + aliases/misspellings
  mumbaee: "Mumbai",
  mumbay: "Mumbai",
  mumbayi: "Mumbai",
  bombay: "Mumbai",
  bambai: "Mumbai",
  bangalore: "Bengaluru",
  bengluru: "Bengaluru",
  banglor: "Bengaluru",
  bengalooru: "Bengaluru",
  poona: "Pune",
  puna: "Pune",
  dilli: "Delhi",
  dehli: "Delhi",
  deli: "Delhi",
  madras: "Chennai",
  chenai: "Chennai",
  chennay: "Chennai",
  haidarabad: "Hyderabad",
  hydrabad: "Hyderabad",
  hyderabd: "Hyderabad",
  // Common dishes
  biriyani: "biryani",
  bryani: "biryani",
  biryni: "biryani",
  dossa: "dosa",
  dosaa: "dosa",
  panir: "paneer",
  panner: "paneer",
  masla: "masala",
  idly: "idli",
  momoz: "momos",
  // Common Hinglish order words
  chahie: "chahiye",
  chahye: "chahiye",
  chaiye: "chahiye",
  chahiya: "chahiye",
  kardo: "kar do",
  krdo: "kar do",
  nahin: "nahi",
  nahee: "nahi",
  nai: "nahi",
  han: "haan",
  ha: "haan",
  bajat: "budget",
  bujet: "budget",
  budjet: "budget",
  vej: "veg",
  vegg: "veg",
};

/**
 * Transliterate Devanagari to Roman and fix obvious Hinglish/dish/city STT typos
 * before sending the message so both the chat bubble and agent see clean text.
 */
export function correctVoiceTranscript(raw) {
  let text = transliterateToRoman(String(raw || "")).replace(/\s+/g, " ").trim();
  if (!text) return "";

  for (const [pattern, replacement] of PHRASE_FIXES) {
    text = text.replace(pattern, replacement);
  }

  text = text
    .split(" ")
    .map((tok) => {
      const m = tok.match(/^([A-Za-z]+)([^A-Za-z]*)$/);
      if (!m) return tok;
      const [, word, punct] = m;
      const fixed = WORD_FIXES[word.toLowerCase()];
      return fixed ? `${fixed}${punct}` : tok;
    })
    .join(" ");

  return text.replace(/\s+/g, " ").trim();
}
