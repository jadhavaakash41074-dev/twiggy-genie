import assert from "node:assert/strict";
import test from "node:test";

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
} from "../src/utils/voiceSelect.js";

test("picks en-IN over es-ES, zh-CN, hi-IN, and en-US voices", () => {
  const voices = [
    { name: "Google Español Female", lang: "es-ES" },
    { name: "Google 普通话（中国大陆）", lang: "zh-CN" },
    { name: "Google US English", lang: "en-US" },
    { name: "Google हिन्दी", lang: "hi-IN" },
    { name: "Veena", lang: "en-IN" },
  ];

  const picked = selectBestFemaleVoice(voices);
  assert.ok(picked);
  assert.equal(picked.lang, "en-IN");
  assert.equal(picked.name, "Veena");

  const target = resolveSpeechTarget(picked, voices);
  assert.equal(target.voice, picked);
  assert.equal(target.lang, DEFAULT_UTTERANCE_LANG);
});

test("falls back to hi-IN then en-GB/en-US, never es/zh/fr/de", () => {
  const onlyHiAndForeign = [
    { name: "Samantha", lang: "es-ES" },
    { name: "Aria Female", lang: "fr-FR" },
    { name: "Google Deutsch", lang: "de-DE" },
    { name: "Google हिन्दी", lang: "hi-IN" },
  ];
  const pickedHi = selectBestFemaleVoice(onlyHiAndForeign);
  assert.equal(pickedHi?.lang, "hi-IN");

  const onlyEnGbAndForeign = [
    { name: "Google Español Female", lang: "es-ES" },
    { name: "Google 普通话", lang: "zh-CN" },
    { name: "Google UK English Female", lang: "en-GB" },
  ];
  const pickedGb = selectBestFemaleVoice(onlyEnGbAndForeign);
  assert.equal(pickedGb?.lang, "en-GB");
});

test("given only es/zh voices, returns null and resolves to default voice with lang=en-IN", () => {
  const foreignOnly = [
    { name: "Google Español Female", lang: "es-ES" },
    { name: "Mei-Jia", lang: "zh-CN" },
    { name: "Google Français", lang: "fr-FR" },
    { name: "Anna", lang: "de-DE" },
  ];

  assert.equal(selectBestFemaleVoice(foreignOnly), null);
  const target = resolveSpeechTarget(null, foreignOnly);
  assert.equal(target.voice, null);
  assert.equal(target.lang, "en-IN");

  // Even if a stale foreign voice object were passed in, it must NEVER be used.
  const guarded = resolveSpeechTarget(foreignOnly[0], foreignOnly);
  assert.equal(guarded.voice, null);
  assert.equal(guarded.lang, "en-IN");
});

test("isAllowedVoiceLang rejects unsupported languages and allows en-IN/hi-IN/en-GB/en-US", () => {
  assert.equal(isAllowedVoiceLang("en-IN"), true);
  assert.equal(isAllowedVoiceLang("en_IN"), true);
  assert.equal(isAllowedVoiceLang("hi-IN"), true);
  assert.equal(isAllowedVoiceLang("en-GB"), true);
  assert.equal(isAllowedVoiceLang("en-US"), true);
  assert.equal(isAllowedVoiceLang("es-ES"), false);
  assert.equal(isAllowedVoiceLang("zh-CN"), false);
  assert.equal(isAllowedVoiceLang("fr-FR"), false);
  assert.equal(isAllowedVoiceLang("de-DE"), false);
  assert.equal(isAllowedVoiceLang(""), false);
});

test("resolveRecognitionLang enforces explicit hi-IN or en-IN", () => {
  assert.equal(resolveRecognitionLang("en-IN"), "en-IN");
  assert.equal(resolveRecognitionLang("hi-IN"), "hi-IN");
  assert.equal(resolveRecognitionLang(""), DEFAULT_RECOGNITION_LANG);
  assert.equal(resolveRecognitionLang("es-ES"), "hi-IN");
  assert.equal(resolveRecognitionLang(undefined), "hi-IN");
});

test("normalizeMobilesPlainDigits handles Indian comma grouping, +91 spaced, and partly-worded mobiles", () => {
  assert.equal(normalizeMobilesPlainDigits("Call 72,33,45,67,89 now"), "Call 7233456789 now");
  assert.equal(normalizeMobilesPlainDigits("Call +91 72 33 45 67 89"), "Call +91 7233456789");
  assert.equal(
    normalizeMobilesPlainDigits("Mobile: seventy two 33 45 67 89"),
    "Mobile: 7233456789"
  );
  assert.equal(normalizeMobilesPlainDigits("Bill is ₹476"), "Bill is ₹476");
});

test("shouldAutoStartMic only triggers when reply expects input, never after final order/tracking updates", () => {
  assert.equal(shouldAutoStartMic("Which restaurant would you like?"), true);
  assert.equal(shouldAutoStartMic("Please share your delivery address"), true);
  assert.equal(
    shouldAutoStartMic("Your order TG-AB12CD has been placed successfully. Enjoy your meal!"),
    false
  );
  assert.equal(
    shouldAutoStartMic("Order TG-AB12CD is out for delivery."),
    false
  );
  assert.equal(
    shouldAutoStartMic("Order TG-AB12CD has been delivered."),
    false
  );
  assert.equal(
    shouldAutoStartMic("Anything else?", { isFinalOrderNotice: true }),
    false
  );
});

test("spoken budget prompts use budget word, never kharcha, matching user language", () => {
  assert.match(SPOKEN_BUDGET_PROMPT_EN, /budget/i);
  assert.doesNotMatch(SPOKEN_BUDGET_PROMPT_EN, /kharcha/i);
  assert.doesNotMatch(SPOKEN_BUDGET_PROMPT_EN, /rupee|aapka|rakhen/i);

  assert.match(SPOKEN_BUDGET_PROMPT_HI, /budget/i);
  assert.doesNotMatch(SPOKEN_BUDGET_PROMPT_HI, /kharcha/i);
  assert.doesNotMatch(SPOKEN_BUDGET_PROMPT_HI, /rupee/i);
});
