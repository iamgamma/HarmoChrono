/**
 * Bilingual i18n helper for HarmoChrono Studio Desktop (English & Vietnamese).
 */

const LANG_KEY = "hc_desktop_lang_v1";
let currentDict = {};
let fallbackDict = {};
let currentLang = "en";

async function loadLocaleJson(lang) {
  const url = new URL(`./_locales/${lang}/messages.json`, import.meta.url);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load locale ${lang}`);
  return await res.json();
}

export function getSavedLanguagePref() {
  try {
    return localStorage.getItem(LANG_KEY) || "auto";
  } catch {
    return "auto";
  }
}

export function resolveLanguage(pref) {
  if (pref === "vi" || pref === "en") return pref;
  const nav = (navigator.language || "en").toLowerCase();
  return nav.startsWith("vi") ? "vi" : "en";
}

export async function initI18n() {
  fallbackDict = await loadLocaleJson("en");
  const pref = getSavedLanguagePref();
  const lang = resolveLanguage(pref);
  currentLang = lang;
  currentDict = lang === "en" ? fallbackDict : await loadLocaleJson(lang);
  fillPage();
  return pref;
}

export async function setLanguagePref(pref) {
  try {
    localStorage.setItem(LANG_KEY, pref);
  } catch {}
  const lang = resolveLanguage(pref);
  currentLang = lang;
  currentDict = lang === "en" ? fallbackDict : await loadLocaleJson(lang);
  fillPage();
}

export function getActiveLanguage() {
  return currentLang;
}

export function tr(key, ...values) {
  const given = values.map(String);
  const entry = currentDict[key] || fallbackDict[key];
  const raw = entry?.message;
  if (!raw) return key;
  return raw.replace(/\$([1-9])/g, (_, n) => given[Number(n) - 1] ?? "");
}

export function explain(error) {
  return String(error?.message ?? error ?? "");
}

export function fillPage(root = document) {
  for (const el of root.querySelectorAll("[data-text]")) {
    const inside = [...el.children];
    const parts = tr(el.dataset.text, "$1", "$2", "$3").split(/(\$[1-3])/);
    el.replaceChildren(
      ...parts.map((part) => (/^\$[1-3]$/.test(part) ? inside[Number(part[1]) - 1] ?? "" : part))
    );
  }
  for (const el of root.querySelectorAll("[data-title]")) {
    el.title = tr(el.dataset.title);
  }
  for (const el of root.querySelectorAll("[data-label]")) {
    el.setAttribute("aria-label", tr(el.dataset.label));
  }
  document.documentElement.lang = tr("languageCode");
}
