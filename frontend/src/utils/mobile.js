/**
 * Normalize & validate an Indian 10-digit mobile number (starting with 6-9).
 * Strips spaces, dashes, and +91 / 12-digit 91 prefix.
 * Returns { valid: true, value: "9876543210" } or { valid: false, receivedDigits, error }.
 */
export function validateIndianMobile(raw) {
  if (raw === null || raw === undefined) {
    return { valid: true, value: null };
  }
  const trimmed = String(raw).trim();
  if (!trimmed) {
    return { valid: true, value: null };
  }
  let cleaned = trimmed.replace(/[\s-]+/g, "");
  if (cleaned.startsWith("+91")) {
    cleaned = cleaned.slice(3);
  } else if (cleaned.startsWith("91") && cleaned.length === 12) {
    cleaned = cleaned.slice(2);
  }
  const digitsOnly = cleaned.replace(/\D+/g, "");
  if (!/^[6-9]\d{9}$/.test(cleaned)) {
    return {
      valid: false,
      receivedDigits: digitsOnly.length,
      error: `Please enter a valid 10-digit Indian mobile number starting with 6-9 (got ${digitsOnly.length} digit(s)).`,
    };
  }
  return { valid: true, value: cleaned };
}
