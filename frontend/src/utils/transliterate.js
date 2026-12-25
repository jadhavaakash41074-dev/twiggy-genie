// Lightweight Devanagari (U+0900–U+097F) -> Roman Hinglish transliteration
// Zero external dependencies.

const DEVANAGARI_RE = /[\u0900-\u097F]/;

// Common Hindi & food-ordering words mapped directly for natural Roman spelling.
const WORD_MAP = {
  "मुझे": "mujhe",
  "मैं": "main",
  "मेरा": "mera",
  "मेरी": "meri",
  "मेरे": "mere",
  "आप": "aap",
  "आपका": "aapka",
  "आपकी": "aapki",
  "आपके": "aapke",
  "तुम": "tum",
  "तुम्हारा": "tumhara",
  "तुम्हारी": "tumhari",
  "हम": "hum",
  "कुछ": "kuch",
  "तीखा": "teekha",
  "तीखी": "teekhi",
  "हल्का": "halka",
  "हल्की": "halki",
  "मीठा": "meetha",
  "खाना": "khana",
  "खाने": "khane",
  "खानी": "khani",
  "खाओ": "khao",
  "है": "hai",
  "हैं": "hain",
  "हो": "ho",
  "हूँ": "hoon",
  "था": "tha",
  "थी": "thi",
  "नहीं": "nahi",
  "नही": "nahi",
  "ना": "na",
  "मत": "mat",
  "हाँ": "haan",
  "हां": "haan",
  "हा": "haan",
  "जी": "ji",
  "यही": "yahi",
  "वही": "wahi",
  "यह": "yeh",
  "ये": "ye",
  "वह": "woh",
  "वो": "wo",
  "क्या": "kya",
  "कब": "kab",
  "कहाँ": "kahan",
  "कहा": "kahan",
  "कैसे": "kaise",
  "क्यों": "kyon",
  "कौन": "kaun",
  "कौनसा": "kaunsa",
  "कौनसी": "kaunsi",
  "कितने": "kitne",
  "कितना": "kitna",
  "कितनी": "kitni",
  "कर": "kar",
  "करो": "karo",
  "करना": "karna",
  "करदो": "kar do",
  "करें": "karein",
  "करिए": "kariye",
  "दो": "do",
  "दे": "de",
  "देना": "dena",
  "देदो": "de do",
  "दीजिए": "dijiye",
  "दिखाओ": "dikhao",
  "दिखाना": "dikhana",
  "दिखाइए": "dikhaiye",
  "बताओ": "batao",
  "बताइए": "bataiye",
  "मंगाओ": "mangao",
  "मंगवाओ": "mangwao",
  "मंगाना": "mangana",
  "चाहिए": "chahiye",
  "चाहता": "chahta",
  "चाहती": "chahti",
  "ले": "le",
  "लो": "lo",
  "लेना": "lena",
  "जाओ": "jao",
  "आओ": "aao",
  "रुको": "ruko",
  "अच्छा": "accha",
  "अच्छी": "acchi",
  "ठीक": "theek",
  "बहुत": "bahut",
  "थोड़ा": "thoda",
  "थोड़ी": "thodi",
  "ज्यादा": "zyada",
  "ज़्यादा": "zyada",
  "कम": "kam",
  "और": "aur",
  "या": "ya",
  "भी": "bhi",
  "ही": "hi",
  "तो": "to",
  "से": "se",
  "में": "mein",
  "मे": "mein",
  "पर": "par",
  "पे": "pe",
  "के": "ke",
  "का": "ka",
  "की": "ki",
  "को": "ko",
  "ने": "ne",
  "लिए": "liye",
  "साथ": "saath",
  "अंदर": "andar",
  "ऊपर": "upar",
  "पास": "paas",
  "दूर": "door",
  "अभी": "abhi",
  "पहले": "pehle",
  "बाद": "baad",
  "आज": "aaj",
  "कल": "kal",
  "एक": "ek",
  "तीन": "teen",
  "चार": "char",
  "पांच": "paanch",
  "पाँच": "paanch",
  "लोग": "log",
  "लोगों": "logon",
  "प्लेट": "plate",
  "आर्डर": "order",
  "ऑर्डर": "order",
  "मेन्यू": "menu",
  "मेनू": "menu",
  "कार्ट": "cart",
  "बिल": "bill",
  "बजट": "budget",
  "रुपये": "rupees",
  "रुपए": "rupees",
  "पनीर": "paneer",
  "टिक्का": "tikka",
  "मसाला": "masala",
  "डोसा": "dosa",
  "इडली": "idli",
  "वड़ा": "vada",
  "सांबर": "sambar",
  "बिरयानी": "biryani",
  "चिकन": "chicken",
  "मटन": "mutton",
  "अंडा": "anda",
  "एग": "egg",
  "वेज": "veg",
  "नॉनवेज": "nonveg",
  "जैन": "jain",
  "चाप": "chaap",
  "सोया": "soya",
  "चाट": "chaat",
  "रोटी": "roti",
  "नान": "naan",
  "दाल": "dal",
  "चावल": "chawal",
  "समोसा": "samosa",
  "मोमोज": "momos",
  "पिज़्ज़ा": "pizza",
  "बर्गर": "burger",
  "स्पाइसी": "spicy",
  "स्वीट": "sweet",
  "डेजर्ट": "dessert",
  "होटल": "hotel",
  "रेस्टोरेंट": "restaurant",
  "रेस्तरां": "restaurant",
  "कैंसल": "cancel",
  "कन्फर्म": "confirm",
  "कन्फ़र्म": "confirm",
  "ट्रैक": "track",
  "डिलीवरी": "delivery",
  "एड्रेस": "address",
  "मोबाइल": "mobile",
  "नंबर": "number",
  "सेव": "save",
  "ऐड": "add",
  "हटा": "hata",
  "हटाओ": "hatao",
  "साफ": "saaf",
  "साफ़": "saaf",
  "पूरा": "poora",
  "ओके": "ok",
  "प्लीज़": "please",
  "प्लीज": "please",
  "थैंक्यू": "thank you",
  "धन्यवाद": "dhanyawad",
  "नमस्ते": "namaste",
  "जल्दी": "jaldi",
  "सस्ता": "sasta",
  "बढ़िया": "badhiya",
  "असली": "asli",
  "स्वादिष्ट": "swadisht",
  "गरम": "garam",
  "ठंडा": "thanda",
  "बिना": "bina",
  "वाला": "wala",
  "वाली": "wali",
  "वाले": "wale",
  "दोबारा": "dobara",
  "फिर": "phir",
  "फ़िर": "phir",
  "वक्त": "waqt",
  "मिनट": "minute",
  "ऑप्शन": "option",
  "डिश": "dish",
};

const INDEPENDENT_VOWELS = {
  "अ": "a",
  "आ": "aa",
  "इ": "i",
  "ई": "ee",
  "उ": "u",
  "ऊ": "oo",
  "ऋ": "ri",
  "ए": "e",
  "ऐ": "ai",
  "ओ": "o",
  "औ": "au",
  "ऑ": "o",
  "ॲ": "a",
  "ऍ": "e",
};

const CONSONANTS = {
  "क": "k",
  "ख": "kh",
  "ग": "g",
  "घ": "gh",
  "ङ": "n",
  "च": "ch",
  "छ": "chh",
  "ज": "j",
  "झ": "jh",
  "ञ": "n",
  "ट": "t",
  "ठ": "th",
  "ड": "d",
  "ढ": "dh",
  "ण": "n",
  "त": "t",
  "थ": "th",
  "द": "d",
  "ध": "dh",
  "न": "n",
  "प": "p",
  "फ": "ph",
  "ब": "b",
  "भ": "bh",
  "म": "m",
  "य": "y",
  "र": "r",
  "ल": "l",
  "व": "v",
  "श": "sh",
  "ष": "sh",
  "स": "s",
  "ह": "h",
  "ळ": "l",
  "क़": "q",
  "ख़": "kh",
  "ग़": "gh",
  "ज़": "z",
  "ड़": "r",
  "ढ़": "rh",
  "फ़": "f",
};

const MATRAS = {
  "ा": "a",
  "ि": "i",
  "ी": "ee",
  "ु": "u",
  "ू": "oo",
  "ृ": "ri",
  "े": "e",
  "ै": "ai",
  "ो": "o",
  "ौ": "au",
  "ॉ": "o",
  "ॅ": "e",
};

const DIGITS = {
  "०": "0",
  "१": "1",
  "२": "2",
  "३": "3",
  "४": "4",
  "५": "5",
  "६": "6",
  "७": "7",
  "८": "8",
  "९": "9",
};

const VIRAMA = "्";
const NUKTA = "़";
const ANUSVARA = "ं";
const CHANDRABINDU = "ँ";
const VISARGA = "ः";
const DANDA = "।";
const DOUBLE_DANDA = "॥";

function transliterateToken(token) {
  if (!DEVANAGARI_RE.test(token)) return token;
  if (WORD_MAP[token]) return WORD_MAP[token];

  let out = "";
  const chars = Array.from(token);
  for (let i = 0; i < chars.length; i += 1) {
    const ch = chars[i];
    const next = chars[i + 1];

    if (ch === DANDA || ch === DOUBLE_DANDA) {
      out += ".";
      continue;
    }
    if (DIGITS[ch] !== undefined) {
      out += DIGITS[ch];
      continue;
    }
    if (INDEPENDENT_VOWELS[ch] !== undefined) {
      out += INDEPENDENT_VOWELS[ch];
      continue;
    }
    if (ch === ANUSVARA || ch === CHANDRABINDU) {
      out += "n";
      continue;
    }
    if (ch === VISARGA) {
      out += "h";
      continue;
    }
    if (ch === VIRAMA || ch === NUKTA) {
      continue;
    }

    // Handle consonant + nukta as a single glyph
    let cons = CONSONANTS[ch];
    let advance = 0;
    if (next === NUKTA && CONSONANTS[ch + NUKTA]) {
      cons = CONSONANTS[ch + NUKTA];
      advance = 1;
    }

    if (cons !== undefined) {
      out += cons;
      const after = chars[i + 1 + advance];
      if (after === VIRAMA) {
        i += advance + 1;
      } else if (after && MATRAS[after] !== undefined) {
        out += MATRAS[after];
        i += advance + 1;
      } else if (i + advance < chars.length - 1) {
        // Inherent schwa inside a word (omitted word-finally for Hindi)
        out += "a";
        i += advance;
      } else {
        i += advance;
      }
      continue;
    }

    if (MATRAS[ch] !== undefined) {
      out += MATRAS[ch];
      continue;
    }

    out += ch;
  }
  return out;
}

export function hasDevanagari(text) {
  return DEVANAGARI_RE.test(String(text || ""));
}

export function transliterateToRoman(text) {
  const raw = String(text || "");
  if (!DEVANAGARI_RE.test(raw)) return raw;
  // Split preserving punctuation & whitespace so commas/spaces stay intact.
  return raw
    .split(/([\s,.;:!?()[\]{}"'—–\-/]+)/)
    .map((part) => (DEVANAGARI_RE.test(part) ? transliterateToken(part) : part))
    .join("");
}
