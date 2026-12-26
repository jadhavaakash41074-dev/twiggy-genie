import { useCallback, useEffect, useRef, useState } from "react";
import { transcribeVoiceApi } from "../api/client.js";
import { transliterateToRoman } from "../utils/transliterate.js";

const MAX_RECORD_MS = 15000;
const SILENCE_THRESHOLD = 0.02;
const SILENCE_STOP_MS = 1600;

const VOICE_PREF_KEY = "twiggy_voice_enabled";

const FEMALE_VOICE_PRIORITY = [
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
  "zira", // last resort only when nothing else is available
];

const MALE_BLACKLIST = ["ravi", "hemant", "david", "mark", "george", "male"];
const FEMALE_NAME_RE =
  /female|woman|veena|heera|kalpana|swara|aria|jenny|samantha|lekha|neerja|aditi|priya|karen|moira|tessa|victoria|susan|hazel|libby/i;

// Session-scoped voice lock — NEVER changes once locked.
let _lockedVoice = null;
let _loggedLockedVoice = false;
let _loggedAvailableVoices = false;

function getSpeechRecognitionCtor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

export function cleanTextForSpeech(raw) {
  let text = transliterateToRoman(String(raw || ""));
  text = text.replace(/₹\s*(\d+(?:,\d+)*(?:\.\d+)?)/g, "$1 rupees");
  text = text.replace(/\bRs\.?\s*(\d+(?:,\d+)*(?:\.\d+)?)/gi, "$1 rupees");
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

function isBlacklistedMale(voice) {
  const name = String(voice?.name || "").toLowerCase();
  return MALE_BLACKLIST.some((m) => name.includes(m));
}

function selectBestFemaleVoice(voices) {
  if (!voices || voices.length === 0) return null;
  const nonMale = voices.filter((v) => !isBlacklistedMale(v));

  for (const target of FEMALE_VOICE_PRIORITY) {
    const match = nonMale.find((v) =>
      String(v.name || "").toLowerCase().includes(target)
    );
    if (match) return match;
  }

  const inFemale = nonMale.find((v) => {
    const lang = String(v.lang || "").toLowerCase();
    return (lang === "en-in" || lang === "hi-in") && FEMALE_NAME_RE.test(v.name || "");
  });
  if (inFemale) return inFemale;

  const anyFemale = nonMale.find((v) => FEMALE_NAME_RE.test(v.name || ""));
  if (anyFemale) return anyFemale;

  const enInOrUs = nonMale.find((v) => {
    const lang = String(v.lang || "").toLowerCase();
    return lang === "en-in" || lang === "en-us" || lang.startsWith("en-");
  });
  if (enInOrUs) return enInOrUs;

  return nonMale[0] || voices[0] || null;
}

function formatVoiceLabel(voice) {
  if (!voice) return "Voice: Loading...";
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
  // Only lock ONCE; never overwrite once set.
  if (_lockedVoice !== null) return _lockedVoice;
  const chosen = selectBestFemaleVoice(voices);
  if (chosen) {
    _lockedVoice = chosen;
    if (!_loggedLockedVoice) {
      _loggedLockedVoice = true;
      console.info(`Locked voice: ${chosen.name} (${chosen.lang})`);
    }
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
  const tokenRef = useRef(token);
  const preferLatnRef = useRef(true);
  const activeUtteranceRef = useRef(null);
  const pendingSpeakTimerRef = useRef(null);
  const finalCallbackRef = useRef(onFinalTranscript);
  const interimCallbackRef = useRef(onInterimTranscript);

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
        if (locked) {
          setActiveVoiceLabel(formatVoiceLabel(locked));
        }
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

  const stopSpeaking = useCallback(() => {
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
  }, [synthesisSupported]);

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
        if (locked) setActiveVoiceLabel(formatVoiceLabel(locked));
        resolve(locked);
      };
      const timer = setTimeout(finish, 1000);
      if (typeof synth.addEventListener === "function") {
        const handler = () => {
          clearTimeout(timer);
          synth.removeEventListener("voiceschanged", handler);
          finish();
        };
        synth.addEventListener("voiceschanged", handler);
      }
    });
  }, [synthesisSupported]);

  // Single central speak() function — ALWAYS uses the locked voice.
  const speak = useCallback(
    async (rawText) => {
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
      if (!lockedVoice) {
        console.warn("[Twiggy Voice] Skipping speech — locked voice not ready yet.");
        return;
      }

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
          `[Twiggy Voice] Speaking (len=${cleaned.length}) with: ${lockedVoice.name} (${lockedVoice.lang})`
        );
        const utterance = new SpeechSynthesisUtterance(cleaned);
        utterance.voice = lockedVoice;
        utterance.lang = lockedVoice.lang || "en-IN";
        utterance.pitch = 1.0;
        utterance.rate = 1.05;

        // Retain reference so Chrome does not GC the utterance before onend/onerror.
        activeUtteranceRef.current = utterance;

        utterance.onstart = () => setSpeaking(true);
        utterance.onend = () => {
          if (activeUtteranceRef.current === utterance) {
            activeUtteranceRef.current = null;
          }
          console.debug("[Twiggy Voice] Speech ended.");
          setSpeaking(false);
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
    [voiceEnabled, synthesisSupported, stopSpeaking, waitForLockedVoice]
  );

  const startRecognitionWithLang = useCallback(
    (langCode) => {
      const Ctor = getSpeechRecognitionCtor();
      if (!Ctor) return;

      const recognition = new Ctor();
      recognition.lang = langCode;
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
        startRecognitionWithLang("hi-IN");
      } else {
        setVoiceError("Could not start the microphone. Please try again.");
      }
    }
  }, [cleanupMediaCapture, webSpeechSupported, startRecognitionWithLang]);

  const startListening = useCallback(() => {
    setVoiceError("");
    if (processing) return;
    if (!recognitionSupported) {
      setVoiceError("Voice input is supported in Chrome.");
      return;
    }

    stopSpeaking();
    if (mediaRecorderSupported && tokenRef.current) {
      startGroqRecording();
    } else {
      startRecognitionWithLang("hi-IN");
    }
  }, [
    processing,
    recognitionSupported,
    mediaRecorderSupported,
    stopSpeaking,
    startGroqRecording,
    startRecognitionWithLang,
  ]);

  const toggleListening = useCallback(() => {
    if (listening) {
      stopListening();
    } else {
      startListening();
    }
  }, [listening, startListening, stopListening]);

  useEffect(() => {
    return () => {
      stopListening();
      stopSpeaking();
    };
  }, [stopListening, stopSpeaking]);

  return {
    recognitionSupported,
    synthesisSupported,
    voiceEnabled,
    listening,
    processing,
    speaking,
    voiceError,
    activeVoiceLabel,
    setVoiceError,
    toggleVoiceEnabled,
    startListening,
    stopListening,
    toggleListening,
    speak,
    speakReply: speak,
    stopSpeaking,
  };
}
