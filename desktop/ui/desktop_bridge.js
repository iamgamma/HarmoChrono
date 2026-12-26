/**
 * HarmoChrono Studio Desktop — Tauri v2 IPC Bridge.
 *
 * Wraps `window.__TAURI__.core.invoke` and `window.__TAURI__.event.listen`
 * (enabled via `app.withGlobalTauri: true` in `tauri.conf.json`), with a
 * graceful preview fallback when opened in a standalone browser for UI tests.
 */

export const IS_TAURI =
  typeof globalThis.__TAURI__ !== "undefined" &&
  typeof globalThis.__TAURI__?.core?.invoke === "function";

export async function invokeCmd(cmd, args = {}) {
  if (!IS_TAURI) {
    throw new Error(`Tauri runtime unavailable (preview mode): ${cmd}`);
  }
  return await globalThis.__TAURI__.core.invoke(cmd, args);
}

export async function listenEvent(eventName, handler) {
  if (!IS_TAURI || typeof globalThis.__TAURI__?.event?.listen !== "function") {
    return () => {};
  }
  return await globalThis.__TAURI__.event.listen(eventName, (ev) => {
    handler(ev?.payload);
  });
}

export function packPcm16Base64(f32) {
  const i16 = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    const s = Math.max(-1.0, Math.min(1.0, f32[i]));
    i16[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
  }
  const u8 = new Uint8Array(i16.buffer);
  let bin = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < u8.length; i += CHUNK) {
    bin += String.fromCharCode.apply(null, u8.subarray(i, i + CHUNK));
  }
  return btoa(bin);
}

export function unpackPcm16Base64(b64) {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(u8.buffer, u8.byteOffset, Math.floor(u8.byteLength / 2));
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768.0;
  return f32;
}
