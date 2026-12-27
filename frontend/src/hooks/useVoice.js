import { useCallback, useEffect, useRef, useState } from "react";
import { transcribeVoiceApi } from "../api/client.js";
import { transliterateToRoman } from "../utils/transliterate.js";
import {
  DEFAULT_RECOGNITION_LANG,
  DEFAULT_UTTERANCE_LANG,
  SPOKEN_BUDGET_PROMPT_EN,
  SPOKEN_BUDGET_PROMPT_HI,
  isAllowedVoiceLang,
  normalizeMobilesPlainDigits,
  resolveRecognitionLang,
  resolveSpeechTarget,
  selectBestFemaleVoice,
  shouldAutoStartMic,
} from "../utils/voiceSelect.js";

const MAX_RECORD_MS = 15000;
const SILENCE_THRESHOLD = 0.02;
const SILENCE_STOP_MS = 1600;
const AUTO_MIC_COUNTDOWN_SECONDS = 5;

const VOICE_PREF_KEY = "twiggy_voice_enabled";
const HANDS_FREE_PREF_KEY = "twiggy_hands_free_enabled";

// Session-scoped voice lock — NEVER changes once locked.
let _lockedVoice = null;
let _loggedLockedVoice = false;
let _loggedAvailableVoices = false;

function getSpeechRecognitionCtor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

const _ONES = [
  "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
  "seventeen", "eighteen", "nineteen",
];
const _TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

function intToWords(num) {
  const n = Math.floor(Math.abs(Number(num)));
  if (!Number.isFinite(n)) return String(num);
  if (n < 20) return _ONES[n];
  if (n < 100) {
    const rem = n % 10;
    return rem ? `${_TENS[Math.floor(n / 10)]} ${_ONES[rem]}` : _TENS[Math.floor(n / 10)];
  }
  if (n < 1000) {
    const rem = n % 100;
    return rem ? `${_ONES[Math.floor(n / 100)]} hundred ${intToWords(rem)}` : `${_ONES[Math.floor(n / 100)]} hundred`;
  }
  if (n < 100000) {
    const rem = n % 1000;
    return rem ? `${intToWords(Math.floor(n / 1000))} thousand ${intToWords(rem)}` : `${intToWords(Math.floor(n / 1000))} thousand`;
  }
  return String(n);
}

export function numberToEnglishWords(rawNum) {
  const clean = String(rawNum || "").replace(/,/g, "").trim();
  if (!clean) return "";
  if (clean.includes(".")) {
    const [whole, frac] = clean.split(".", 2);
    const fracWords = Array.from(frac)
      .filter((ch) => /\d/.test(ch))
      .map((ch) => _ONES[Number(ch)])
      .join(" ");
    const wholeWord = /^\d+$/.test(whole) ? intToWords(Number(whole)) : whole;
    return fracWords ? `${wholeWord} point ${fracWords}` : wholeWord;
  }
  if (/^\d+$/.test(clean)) return intToWords(Number(clean));
  return clean;
}

const HINDI_AMOUNT_PATTERNS = [
  // Devanagari currency words stripped first
  [/(?:रुपये|रुपए|रुपया|रु\.)/g, ""],
  // Devanagari thousands & hundreds (compounds before singles)
  [/एक\s+ह(?:ज\u093c?|ज़)ार/g, "one thousand"],
  [/दो\s+ह(?:ज\u093c?|ज़)ार/g, "two thousand"],
  [/तीन\s+ह(?:ज\u093c?|ज़)ार/g, "three thousand"],
  [/चार\s+ह(?:ज\u093c?|ज़)ार/g, "four thousand"],
  [/पा[ँं]च\s+ह(?:ज\u093c?|ज़)ार/g, "five thousand"],
  [/ह(?:ज\u093c?|ज़)ार/g, "thousand"],
  [/एक\s+सौ/g, "one hundred"],
  [/दो\s+सौ/g, "two hundred"],
  [/तीन\s+सौ/g, "three hundred"],
  [/चार\s+सौ/g, "four hundred"],
  [/पा[ँं]च\s+सौ/g, "five hundred"],
  [/(?:छह|छः|छे)\s+सौ/g, "six hundred"],
  [/सात\s+सौ/g, "seven hundred"],
  [/आठ\s+सौ/g, "eight hundred"],
  [/नौ\s+सौ/g, "nine hundred"],
  [/सौ/g, "hundred"],
  [/पचास/g, "fifty"],
  [/साठ/g, "sixty"],
  [/सत्तर/g, "seventy"],
  [/अस्सी/g, "eighty"],
  [/नब्बे/g, "ninety"],
  [/चालीस/g, "forty"],
  [/तीस/g, "thirty"],
  [/बीस/g, "twenty"],
  [/दस/g, "ten"],
  [/पा[ँं]च/g, "five"],
  [/चार/g, "four"],
  [/तीन/g, "three"],
  [/दो/g, "two"],
  [/एक/g, "one"],
  // Roman Hinglish thousands & hundreds
  [/\bek\s+haza?ar\b/gi, "one thousand"],
  [/\bdo\s+haza?ar\b/gi, "two thousand"],
  [/\bteen\s+haza?ar\b/gi, "three thousand"],
  [/\bchaa?r\s+haza?ar\b/gi, "four thousand"],
  [/\bpaa?nch\s+haza?ar\b/gi, "five thousand"],
  [/\bhaza?ar\b/gi, "thousand"],
  [/\bek\s+sau\b/gi, "one hundred"],
  [/\bdo\s+sau\b/gi, "two hundred"],
  [/\bteen\s+sau\b/gi, "three hundred"],
  [/\bchaa?r\s+sau\b/gi, "four hundred"],
  [/\bpaa?nch\s+sau\b/gi, "five hundred"],
  [/\b(?:chhe|che|chhah)\s+sau\b/gi, "six hundred"],
  [/\bsaat\s+sau\b/gi, "seven hundred"],
  [/\baath\s+sau\b/gi, "eight hundred"],
  [/\bnau\s+sau\b/gi, "nine hundred"],
  [/\bsau\b/gi, "hundred"],
  // Roman Hinglish tens (preserve "ke saath" = "with")
  [/\bnabbey?\b/gi, "ninety"],
  [/\b(?:assi|assee)\b/gi, "eighty"],
  [/\bsattar\b/gi, "seventy"],
  [/(?<!\bke\s)(?<!\bmere\s)(?<!\baapke\s)(?<!\btumhare\s)(?<!\bhamare\s)(?<!\biske\s)(?<!\buske\s)(?<!\bunke\s)\bsaath\b/gi, "sixty"],
  [/\bpachaa?s\b/gi, "fifty"],
  [/\bchaa?lis\b/gi, "forty"],
  [/\btees\b/gi, "thirty"],
  [/\b(?:pachchees|pachis)\b/gi, "twenty five"],
  [/\bbees\b/gi, "twenty"],
  [/\bpandrah\b/gi, "fifteen"],
  [/\bdas\b/gi, "ten"],
];

export function convertHindiAmountsToEnglish(raw) {
  let s = String(raw || "");
  // Convert Devanagari phrases BEFORE transliterating to Roman so exact Hindi words match.
  for (const [pattern, repl] of HINDI_AMOUNT_PATTERNS) {
    s = s.replace(pattern, repl);
  }
  return s;
}

const MOBILE_SPOKEN_RE = /(?<![₹\d])(?<!Rs\s)(?<!Rs\.\s)(?:(\+?91)[\s,\-]?)?([6-9](?:[\s,\-]?\d){9})(?!\d)/g;
const ORDER_CODE_SPOKEN_RE = /\b(TG|GRP)[\s-]([A-Z0-9]{4,8})\b/g;
const ORDER_ID_SPOKEN_RE = /\border(?:\s+id)?\s*#?(\d{1,6})\b/gi;
const PIN_CODE_SPOKEN_RE = /(?<![₹\d])(?<!Rs\s)(?<!Rs\.\s)\b([1-9]\d{5})\b/gi;
const BUDGET_QUESTION_EN_RE =
  /(?:what(?:'s|\s+is)\s+your\s+budget(?:\s+for\s+this\s+meal)?[^.?!]*\?(?:\s*\(or\s+no\s+limit\))?)/gi;
const BUDGET_QUESTION_HI_RE =
  /(?:(?:aapka\s+)?budget\s+(?:range\s+)?(?:kya|kitna)\s+rakhen[^.?!]*\?)/gi;

function digitsToWords(digits) {
  return Array.from(String(digits || ""))
    .filter((ch) => /\d/.test(ch))
    .map((ch) => _ONES[Number(ch)])
    .join(" ");
}

function codeToSpokenChars(code) {
  return Array.from(String(code || ""))
    .map((ch) => (/\d/.test(ch) ? _ONES[Number(ch)] : ch))
    .join(" ");
}

export function convertIdsAndPhonesToSpokenDigits(raw) {
  let s = normalizeMobilesPlainDigits(String(raw || ""));
  s = s.replace(MOBILE_SPOKEN_RE, (_, cc, num) => {
    const digits = String(num).replace(/\D+/g, "");
    if (digits.length !== 10) return _;
    const prefix =
      cc === "+91" ? "plus nine one, " : cc === "91" ? "nine one, " : "";
    return `${prefix}${digitsToWords(digits.slice(0, 5))}, ${digitsToWords(digits.slice(5))}`;
  });
  s = s.replace(ORDER_CODE_SPOKEN_RE, (_, pfx, body) => {
    return `${Array.from(pfx.toUpperCase()).join(" ")}, ${codeToSpokenChars(body.toUpperCase())}`;
  });
  s = s.replace(ORDER_ID_SPOKEN_RE, (_, id) => `order ${digitsToWords(id)}`);
  s = s.replace(PIN_CODE_SPOKEN_RE, (_, pin) => digitsToWords(pin));
  return s;
}

export function cleanTextForSpeech(raw) {
  let text = String(raw || "")
    .replace(BUDGET_QUESTION_HI_RE, SPOKEN_BUDGET_PROMPT_HI)
    .replace(BUDGET_QUESTION_EN_RE, SPOKEN_BUDGET_PROMPT_EN);
  text = convertIdsAndPhonesToSpokenDigits(text);
  text = convertHindiAmountsToEnglish(text);
  text = transliterateToRoman(text);
  // Run once more in case transliteration produced any Roman Hindi words (e.g. "sau", "hazaar").
  text = convertHindiAmountsToEnglish(text);
  text = text.replace(/₹\s*(\d+(?:,\d+)*(?:\.\d+)?)/g, (_, n) => numberToEnglishWords(n));
  text = text.replace(/\bRs\.?\s*(\d+(?:,\d+)*(?:\.\d+)?)/gi, (_, n) => numberToEnglishWords(n));
  text = text.replace(/\b(?:rupees?|rupaye|rupaya|rupaiya|inr)\b/gi, "");
  text = text.replace(/\b(\d+(?:,\d+)*(?:\.\d+)?)\s*km\b/gi, (_, n) => `${numberToEnglishWords(n)} kilometre`);
  text = text.replace(/\b(\d+)\s*(?:mins?|minutes?)\b/gi, (_, n) => `${numberToEnglishWords(n)} minute`);
  text = text.replace(/\b\d+(?:,\d+)*(?:\.\d+)?\b/g, (n) => numberToEnglishWords(n));
  text = text.replace(/```[\s\S]*?```/g, " ");
  text = text.replace(/`([^`]+)`/g, "$1");
  text = text.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
  text = text.replace(/\*\*([^*]+)\*\*/g, "$1");
  text = text.replace(/\*([^*]+)\*/g, "$1");
  text = text.replace(/^#{1,6}\s+/gm, "");
  text = text.replace(/^[-*•]\s+/gm, "");
  text = text.replace(/^\d+\.\s+/gm, "");
  text = text.replace(/[\p{Extended_Pictographic}\uFE0F\u200D]/gu, "");
  text = text.replace(/\s+/g, " ").trim();
  return text;
}

function formatVoiceLabel(voice) {
  if (!voice) return `Voice: Default (${DEFAULT_UTTERANCE_LANG})`;
  const shortName = String(voice.name || "")
    .replace(/^Microsoft\s+/i, "")
    .replace(/\s*Online\s*\(Natural\)\s*/i, " ")
    .replace(/\s*-\s*.*$/, "")
    .trim();
  return `Voice: ${shortName || voice.name} (${voice.lang})`;
}

function ensureLockedVoice(voices) {
  if (voices && voices.length > 0 && !_loggedAvailableVoices) {
    _loggedAvailableVoices = true;
    console.info("Available voices:");
    voices.forEach((v) => {
      console.info(`  ${v.name} (${v.lang})`);
    });
  }
  // Only lock ONCE; never overwrite once set. Never lock a non-allowed language.
  if (_lockedVoice !== null && isAllowedVoiceLang(_lockedVoice.lang)) {
    return _lockedVoice;
  }
  const chosen = selectBestFemaleVoice(voices);
  if (chosen) {
    _lockedVoice = chosen;
    if (!_loggedLockedVoice) {
      _loggedLockedVoice = true;
      console.info(`Locked voice: ${chosen.name} (${chosen.lang})`);
    }
  } else if (voices && voices.length > 0 && !_loggedLockedVoice) {
    _loggedLockedVoice = true;
    console.info(
      `Locked voice: none in allowed languages (en-IN/hi-IN/en-GB/en-US); using default (${DEFAULT_UTTERANCE_LANG})`
    );
  }
  return _lockedVoice;
}

function friendlyRecognitionError(errCode) {
  switch (errCode) {
    case "not-allowed":
    case "service-not-allowed":
      return "Microphone access is blocked. Please allow it in your browser settings.";
    case "no-speech":
      return "Didn't catch that, try again or type.";
    case "audio-capture":
      return "No microphone was found. Please check your device settings.";
    case "network":
      return "Voice recognition hit a network issue. Please try again.";
    case "aborted":
    case "language-not-supported":
      return "";
    default:
      return "Could not process voice input. Please try again.";
  }
}

function getMediaRecorderSupported() {
  return (
    typeof window !== "undefined" &&
    typeof window.MediaRecorder !== "undefined" &&
    Boolean(navigator?.mediaDevices?.getUserMedia)
  );
}

function pickSupportedAudioMime() {
  if (typeof window === "undefined" || typeof window.MediaRecorder === "undefined") {
    return "";
  }
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  for (const mime of candidates) {
    if (window.MediaRecorder.isTypeSupported?.(mime)) return mime;
  }
  return "";
}

export function useVoice({ token, onFinalTranscript, onInterimTranscript }) {
  const webSpeechSupported = Boolean(getSpeechRecognitionCtor());
  const mediaRecorderSupported = getMediaRecorderSupported();
  const recognitionSupported = mediaRecorderSupported || webSpeechSupported;
  const synthesisSupported =
    typeof window !== "undefined" && "speechSynthesis" in window;

  const [voiceEnabled, setVoiceEnabled] = useState(() => {
    try {
      return localStorage.getItem(VOICE_PREF_KEY) === "true";
    } catch {
      return false;
    }
  });
  const [handsFreeEnabled, setHandsFreeEnabled] = useState(() => {
    try {
      const saved = localStorage.getItem(HANDS_FREE_PREF_KEY);
      return saved === null ? true : saved === "true";
    } catch {
      return true;
    }
  });
  const [autoMicCountdown, setAutoMicCountdown] = useState(null);
  const [listening, setListening] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [voiceError, setVoiceError] = useState("");
  const [activeVoiceLabel, setActiveVoiceLabel] = useState(() =>
    _lockedVoice ? formatVoiceLabel(_lockedVoice) : "Voice: Loading..."
  );

  const recognitionRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const audioCtxRef = useRef(null);
  const silenceRafRef = useRef(null);
  const maxTimerRef = useRef(null);
  const autoMicTimerRef = useRef(null);
  const handsFreePausedRef = useRef(false);
  const handsFreeEnabledRef = useRef(handsFreeEnabled);
  const voiceEnabledRef = useRef(voiceEnabled);
  const listeningRef = useRef(listening);
  const processingRef = useRef(processing);
  const tokenRef = useRef(token);
  const preferLatnRef = useRef(true);
  const activeUtteranceRef = useRef(null);
  const pendingSpeakTimerRef = useRef(null);
  const finalCallbackRef = useRef(onFinalTranscript);
  const interimCallbackRef = useRef(onInterimTranscript);

  handsFreeEnabledRef.current = handsFreeEnabled;
  voiceEnabledRef.current = voiceEnabled;
  listeningRef.current = listening;
  processingRef.current = processing;
  tokenRef.current = token;
  finalCallbackRef.current = onFinalTranscript;
  interimCallbackRef.current = onInterimTranscript;

  // Lock the best female voice ONCE when voices become available.
  useEffect(() => {
    if (!synthesisSupported) {
      setActiveVoiceLabel("Voice unavailable");
      return undefined;
    }

    const synth = window.speechSynthesis;
    const tryLock = () => {
      if (_lockedVoice !== null) {
        setActiveVoiceLabel(formatVoiceLabel(_lockedVoice));
        return;
      }
      const list = synth.getVoices?.() || [];
      if (list.length > 0) {
        const locked = ensureLockedVoice(list);
        setActiveVoiceLabel(formatVoiceLabel(locked));
      }
    };

    tryLock();
    if (typeof synth.addEventListener === "function") {
      synth.addEventListener("voiceschanged", tryLock);
      return () => synth.removeEventListener("voiceschanged", tryLock);
    }
    synth.onvoiceschanged = tryLock;
    return () => {
      if (synth.onvoiceschanged === tryLock) {
        synth.onvoiceschanged = null;
      }
    };
  }, [synthesisSupported]);

  useEffect(() => {
    try {
      localStorage.setItem(VOICE_PREF_KEY, String(voiceEnabled));
    } catch {
      // ignore storage errors
    }
  }, [voiceEnabled]);

  useEffect(() => {
    try {
      localStorage.setItem(HANDS_FREE_PREF_KEY, String(handsFreeEnabled));
    } catch {
      // ignore storage errors
    }
  }, [handsFreeEnabled]);

  const cancelAutoMic = useCallback(() => {
    if (autoMicTimerRef.current !== null) {
      clearInterval(autoMicTimerRef.current);
      autoMicTimerRef.current = null;
    }
    setAutoMicCountdown(null);
  }, []);

  const pauseHandsFreeThisTurn = useCallback(() => {
    handsFreePausedRef.current = true;
    cancelAutoMic();
  }, [cancelAutoMic]);

  const toggleHandsFreeEnabled = useCallback(() => {
    setHandsFreeEnabled((prev) => {
      const next = !prev;
      if (!next) {
        cancelAutoMic();
      }
      return next;
    });
  }, [cancelAutoMic]);

  const stopSpeaking = useCallback(() => {
    cancelAutoMic();
    if (pendingSpeakTimerRef.current !== null) {
      clearTimeout(pendingSpeakTimerRef.current);
      pendingSpeakTimerRef.current = null;
    }
    activeUtteranceRef.current = null;
    if (synthesisSupported) {
      try {
        const synth = window.speechSynthesis;
        if (synth.speaking || synth.pending) {
          synth.cancel();
        }
      } catch {
        // ignore
      }
    }
    setSpeaking(false);
  }, [synthesisSupported, cancelAutoMic]);

  const cleanupMediaCapture = useCallback(() => {
    if (silenceRafRef.current !== null) {
      cancelAnimationFrame(silenceRafRef.current);
      silenceRafRef.current = null;
    }
    if (maxTimerRef.current !== null) {
      clearTimeout(maxTimerRef.current);
      maxTimerRef.current = null;
    }
    if (audioCtxRef.current) {
      try {
        audioCtxRef.current.close();
      } catch {
        // ignore
      }
      audioCtxRef.current = null;
    }
    if (mediaStreamRef.current) {
      try {
        mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      } catch {
        // ignore
      }
      mediaStreamRef.current = null;
    }
  }, []);

  const stopListening = useCallback(() => {
    const rec = recognitionRef.current;
    recognitionRef.current = null;
    if (rec) {
      try {
        rec.stop();
      } catch {
        // ignore
      }
    }
    const mr = mediaRecorderRef.current;
    if (mr && mr.state !== "inactive") {
      try {
        mr.stop();
      } catch {
        cleanupMediaCapture();
        mediaRecorderRef.current = null;
      }
      // Keep listening->false transition cleanly inside onstop so audio uploads!
      setListening(false);
      return;
    }
    cleanupMediaCapture();
    mediaRecorderRef.current = null;
    setListening(false);
  }, [cleanupMediaCapture]);

  const toggleVoiceEnabled = useCallback(() => {
    setVoiceEnabled((prev) => {
      const next = !prev;
      if (!next) {
        stopSpeaking();
      }
      return next;
    });
  }, [stopSpeaking]);

  const waitForLockedVoice = useCallback(async () => {
    if (!synthesisSupported) return null;
    if (_lockedVoice !== null) return _lockedVoice;

    const synth = window.speechSynthesis;
    const immediate = synth.getVoices?.() || [];
    if (immediate.length > 0) {
      const locked = ensureLockedVoice(immediate);
      if (locked) setActiveVoiceLabel(formatVoiceLabel(locked));
      return locked;
    }

    return new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        const list = synth.getVoices?.() || [];
        const locked = ensureLockedVoice(list);
        setActiveVoiceLabel(formatVoiceLabel(locked));
        resolve(locked);
      };
      const timer = setTimeout(finish, 1500);
      if (typeof synth.addEventListener === "function") {
        const handler = () => {
          clearTimeout(timer);
          synth.removeEventListener("voiceschanged", handler);
          finish();
        };
        synth.addEventListener("voiceschanged", handler);
      } else {
        const prev = synth.onvoiceschanged;
        synth.onvoiceschanged = (ev) => {
          clearTimeout(timer);
          synth.onvoiceschanged = prev;
          if (typeof prev === "function") prev(ev);
          finish();
        };
      }
    });
  }, [synthesisSupported]);

  const startListeningRef = useRef(null);

  const scheduleAutoMicCountdown = useCallback(() => {
    cancelAutoMic();
    if (
      !voiceEnabledRef.current ||
      !handsFreeEnabledRef.current ||
      handsFreePausedRef.current ||
      listeningRef.current ||
      processingRef.current ||
      !recognitionSupported
    ) {
      handsFreePausedRef.current = false;
      return;
    }
    let remaining = AUTO_MIC_COUNTDOWN_SECONDS;
    setAutoMicCountdown(remaining);
    autoMicTimerRef.current = setInterval(() => {
      remaining -= 1;
      if (
        !voiceEnabledRef.current ||
        !handsFreeEnabledRef.current ||
        handsFreePausedRef.current
      ) {
        cancelAutoMic();
        return;
      }
      if (remaining <= 0) {
        cancelAutoMic();
        if (
          !listeningRef.current &&
          !processingRef.current &&
          !(typeof window !== "undefined" && window.speechSynthesis?.speaking) &&
          startListeningRef.current
        ) {
          startListeningRef.current({ fromAutoMic: true });
        }
        return;
      }
      setAutoMicCountdown(remaining);
    }, 1000);
  }, [cancelAutoMic, recognitionSupported]);

  // Single central speak() function — ALWAYS uses the locked voice.
  const speak = useCallback(
    async (rawText, { allowAutoMic = false, replyText = "" } = {}) => {
      if (!voiceEnabled) {
        console.debug("[Twiggy Voice] Voice toggle is off — skipping speech.");
        return;
      }
      if (!synthesisSupported) return;

      const cleaned = cleanTextForSpeech(rawText);
      if (!cleaned) {
        console.warn("[Twiggy Voice] Spoken summary is empty (raw len=%d) — skipping.", String(rawText || "").length);
        return;
      }

      const synth = window.speechSynthesis;
      const neededCancel = Boolean(synth.speaking || synth.pending);
      stopSpeaking();

      const lockedVoice = await waitForLockedVoice();
      const { voice: targetVoice, lang: targetLang } = resolveSpeechTarget(
        lockedVoice,
        synth.getVoices?.() || []
      );

      const runUtterance = () => {
        pendingSpeakTimerRef.current = null;
        try {
          if (synth.paused) {
            synth.resume();
          }
        } catch {
          // ignore
        }

        console.info(
          `[Twiggy Voice] Speaking (len=${cleaned.length}) with: ${
            targetVoice ? `${targetVoice.name} (${targetVoice.lang})` : "default voice"
          } | utterance.lang=${targetLang}`
        );
        const utterance = new SpeechSynthesisUtterance(cleaned);
        if (targetVoice) {
          utterance.voice = targetVoice;
        }
        utterance.lang = targetLang;
        utterance.pitch = 1.0;
        utterance.rate = 1.05;

        // Retain reference so Chrome does not GC the utterance before onend/onerror.
        activeUtteranceRef.current = utterance;

        utterance.onstart = () => {
          cancelAutoMic();
          setSpeaking(true);
        };
        utterance.onend = () => {
          if (activeUtteranceRef.current === utterance) {
            activeUtteranceRef.current = null;
          }
          console.debug("[Twiggy Voice] Speech ended.");
          setSpeaking(false);
          if (allowAutoMic && shouldAutoStartMic(replyText || rawText)) {
            scheduleAutoMicCountdown();
          } else {
            handsFreePausedRef.current = false;
          }
        };
        utterance.onerror = (event) => {
          if (activeUtteranceRef.current === utterance) {
            activeUtteranceRef.current = null;
          }
          console.warn("[Twiggy Voice] Speech error:", event?.error || event);
          setSpeaking(false);
        };

        try {
          synth.speak(utterance);
        } catch (err) {
          activeUtteranceRef.current = null;
          console.warn("[Twiggy Voice] synth.speak threw:", err);
          setSpeaking(false);
        }
      };

      // Chrome silently drops speak() called immediately after cancel(); wait one short tick.
      if (neededCancel) {
        pendingSpeakTimerRef.current = setTimeout(runUtterance, 60);
      } else {
        runUtterance();
      }
    },
    [
      voiceEnabled,
      synthesisSupported,
      stopSpeaking,
      waitForLockedVoice,
      cancelAutoMic,
      scheduleAutoMicCountdown,
    ]
  );

  const startRecognitionWithLang = useCallback(
    (langCode) => {
      const Ctor = getSpeechRecognitionCtor();
      if (!Ctor) return;

      const recognition = new Ctor();
      const effectiveLang = resolveRecognitionLang(langCode);
      recognition.lang = effectiveLang;
      recognition.interimResults = true;
      recognition.continuous = false;
      recognition.maxAlternatives = 3;

      let finalSent = false;
      let retryWithHiIn = false;

      recognition.onstart = () => {
        setListening(true);
        setVoiceError("");
      };

      recognition.onresult = (event) => {
        let interim = "";
        let finalText = "";
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const res = event.results[i];
          const transcript = res[0]?.transcript || "";
          if (res.isFinal) {
            finalText += transcript;
          } else {
            interim += transcript;
          }
        }

        if (interim && interimCallbackRef.current) {
          interimCallbackRef.current(transliterateToRoman(interim.trim()));
        }

        if (finalText.trim() && !finalSent) {
          finalSent = true;
          const roman = transliterateToRoman(finalText.trim());
          if (interimCallbackRef.current) {
            interimCallbackRef.current("");
          }
          if (finalCallbackRef.current) {
            finalCallbackRef.current(roman);
          }
        }
      };

      recognition.onerror = (event) => {
        if (event?.error === "language-not-supported" && langCode === "hi-Latn-IN") {
          preferLatnRef.current = false;
          retryWithHiIn = true;
          recognitionRef.current = null;
          return;
        }
        const msg = friendlyRecognitionError(event?.error);
        if (msg) setVoiceError(msg);
        setListening(false);
        recognitionRef.current = null;
      };

      recognition.onend = () => {
        recognitionRef.current = null;
        if (retryWithHiIn) {
          startRecognitionWithLang("hi-IN");
          return;
        }
        setListening(false);
      };

      recognitionRef.current = recognition;
      try {
        recognition.start();
      } catch {
        if (langCode === "hi-Latn-IN") {
          preferLatnRef.current = false;
          recognitionRef.current = null;
          startRecognitionWithLang("hi-IN");
          return;
        }
        setVoiceError("Could not start the microphone. Please try again.");
        setListening(false);
        recognitionRef.current = null;
      }
    },
    []
  );

  const startGroqRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;

      const mimeType = pickSupportedAudioMime();
      const recorder = mimeType
        ? new window.MediaRecorder(stream, { mimeType })
        : new window.MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      const chunks = [];
      const startedAt = Date.now();
      let hadSpeech = false;
      let silenceStart = null;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunks.push(ev.data);
        }
      };

      recorder.onstop = async () => {
        const durationSec = Math.min(15, (Date.now() - startedAt) / 1000);
        cleanupMediaCapture();
        mediaRecorderRef.current = null;
        setListening(false);

        const blob = new Blob(chunks, {
          type: mimeType || recorder.mimeType || "audio/webm",
        });
        if (!blob.size || blob.size < 400) {
          setVoiceError("Didn't catch that, try again or type.");
          return;
        }

        const currentToken = tokenRef.current;
        if (!currentToken) {
          if (webSpeechSupported) {
            startRecognitionWithLang("hi-IN");
          }
          return;
        }

        setProcessing(true);
        const t0 = performance.now();
        try {
          const result = await transcribeVoiceApi(currentToken, blob, durationSec);
          const elapsedMs = Math.round(performance.now() - t0);
          console.info(`[Twiggy Voice] Groq Whisper latency: ${elapsedMs}ms`);
          const roman = transliterateToRoman(String(result?.text || "").trim()).trim();
          if (!roman) {
            setVoiceError("Didn't catch that, try again or type.");
            return;
          }
          if (interimCallbackRef.current) interimCallbackRef.current("");
          if (finalCallbackRef.current) finalCallbackRef.current(roman);
        } catch (err) {
          console.warn(
            "[Twiggy Voice] Groq transcription failed — falling back to browser Web Speech:",
            err?.message || err
          );
          if (webSpeechSupported) {
            setVoiceError("Switching to browser voice...");
            startRecognitionWithLang("hi-IN");
          } else {
            setVoiceError("Could not process voice input. Please try again or type.");
          }
        } finally {
          setProcessing(false);
        }
      };

      recorder.start();
      setListening(true);
      setVoiceError("");

      // Hard 15-second max capture cap.
      maxTimerRef.current = setTimeout(() => {
        if (mediaRecorderRef.current === recorder && recorder.state !== "inactive") {
          recorder.stop();
        }
      }, MAX_RECORD_MS);

      // Silence detection via Web Audio RMS (auto-stops after speech pauses).
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        try {
          const ctx = new AudioCtx();
          audioCtxRef.current = ctx;
          const source = ctx.createMediaStreamSource(stream);
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 1024;
          source.connect(analyser);
          const buf = new Float32Array(analyser.fftSize);

          const monitor = () => {
            if (mediaRecorderRef.current !== recorder || recorder.state === "inactive") {
              return;
            }
            analyser.getFloatTimeDomainData(buf);
            let sum = 0;
            for (let i = 0; i < buf.length; i += 1) {
              sum += buf[i] * buf[i];
            }
            const rms = Math.sqrt(sum / buf.length);
            if (rms > SILENCE_THRESHOLD) {
              hadSpeech = true;
              silenceStart = null;
            } else if (hadSpeech) {
              if (silenceStart === null) {
                silenceStart = Date.now();
              } else if (Date.now() - silenceStart >= SILENCE_STOP_MS) {
                recorder.stop();
                return;
              }
            }
            silenceRafRef.current = requestAnimationFrame(monitor);
          };
          silenceRafRef.current = requestAnimationFrame(monitor);
        } catch {
          // If AudioContext fails, user can still stop by tapping mic or 15s cap.
        }
      }
    } catch (err) {
      cleanupMediaCapture();
      mediaRecorderRef.current = null;
      if (err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError") {
        setVoiceError("Microphone access is blocked. Please allow it in your browser settings.");
        return;
      }
      if (webSpeechSupported) {
        startRecognitionWithLang(DEFAULT_RECOGNITION_LANG);
      } else {
        setVoiceError("Could not start the microphone. Please try again.");
      }
    }
  }, [cleanupMediaCapture, webSpeechSupported, startRecognitionWithLang]);

  const startListening = useCallback(({ fromAutoMic = false } = {}) => {
    setVoiceError("");
    cancelAutoMic();
    if (!fromAutoMic) {
      handsFreePausedRef.current = true;
    }
    if (processing) return;
    if (!recognitionSupported) {
      setVoiceError("Voice input is supported in Chrome.");
      return;
    }

    stopSpeaking();
    if (mediaRecorderSupported && tokenRef.current) {
      startGroqRecording();
    } else {
      startRecognitionWithLang(DEFAULT_RECOGNITION_LANG);
    }
  }, [
    processing,
    recognitionSupported,
    mediaRecorderSupported,
    cancelAutoMic,
    stopSpeaking,
    startGroqRecording,
    startRecognitionWithLang,
  ]);
  startListeningRef.current = startListening;

  const toggleListening = useCallback(() => {
    if (listening) {
      stopListening();
    } else {
      startListening({ fromAutoMic: false });
    }
  }, [listening, startListening, stopListening]);

  useEffect(() => {
    return () => {
      cancelAutoMic();
      stopListening();
      stopSpeaking();
    };
  }, [cancelAutoMic, stopListening, stopSpeaking]);

  return {
    recognitionSupported,
    synthesisSupported,
    voiceEnabled,
    handsFreeEnabled,
    autoMicCountdown,
    listening,
    processing,
    speaking,
    voiceError,
    activeVoiceLabel,
    setVoiceError,
    toggleVoiceEnabled,
    toggleHandsFreeEnabled,
    cancelAutoMic,
    pauseHandsFreeThisTurn,
    startListening,
    stopListening,
    toggleListening,
    speak,
    speakReply: speak,
    stopSpeaking,
  };
}
