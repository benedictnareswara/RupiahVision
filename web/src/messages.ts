// Everything the app says or shows besides denominations (those live in data/labels.json).
import type { Lang } from "./speech";

export const MESSAGES = {
  "id-ID": {
    start: "Ketuk di mana saja untuk mulai",
    startHint: "Kamera akan menyala. Nilai uang kertas akan disebutkan.",
    startScreenReader:
      "Jika memakai VoiceOver atau TalkBack, nyalakan dulu Mode pembaca layar di bagian bawah.",
    loading: "Memuat",
    percent: "persen",
    ready: "Siap. Arahkan kamera ke uang kertas.",
    paused: "Dijeda. Ketuk untuk melanjutkan.",
    searching: "Mencari uang kertas…",
    tooDark: "Terlalu gelap",
    lightOn: "Terlalu gelap. Lampu dinyalakan.",
    seen: "Uang terlihat, tahan sebentar",
    ask: "Sebutkan uang di depan kamera",
    askHint: "Ketuk layar untuk mendengar lagi",
    retryHint: "Ketuk layar untuk mencoba lagi",
    last: "Terakhir:",
    cameraError: "Kamera tidak bisa dibuka. Izinkan akses kamera, lalu ketuk layar.",
    cameraLost: "Kamera terputus. Ketuk layar untuk menyalakannya lagi.",
    modelError: "Aplikasi gagal dimuat. Periksa internet, lalu ketuk layar.",
    stopped: "Pengenalan uang terhenti. Ketuk layar untuk mulai lagi.",
    language: "English",
    screenReader: "Mode pembaca layar",
    sounds: "Bunyi bantuan",
  },
  "en-US": {
    start: "Tap anywhere to start",
    startHint: "The camera will turn on. The app says the value of banknotes.",
    startScreenReader:
      "If you use VoiceOver or TalkBack, first turn on Screen reader mode at the bottom.",
    loading: "Loading",
    percent: "percent",
    ready: "Ready. Point the camera at a banknote.",
    paused: "Paused. Tap to continue.",
    searching: "Looking for a banknote…",
    tooDark: "Too dark",
    lightOn: "Too dark. Light turned on.",
    seen: "Note in view, hold still",
    ask: "Say the note in front of the camera",
    askHint: "Tap the screen to hear it again",
    retryHint: "Tap the screen to try again",
    last: "Last:",
    cameraError: "The camera could not be opened. Allow camera access, then tap the screen.",
    cameraLost: "The camera stopped. Tap the screen to turn it on again.",
    modelError: "The app could not load. Check the internet connection, then tap the screen.",
    stopped: "Recognition stopped. Tap the screen to start again.",
    language: "Bahasa Indonesia",
    screenReader: "Screen reader mode",
    sounds: "Aiming sounds",
  },
} satisfies Record<Lang, Record<string, string>>;

export type MessageKey = keyof (typeof MESSAGES)["id-ID"];

export function message(lang: Lang, key: MessageKey): string {
  return MESSAGES[lang][key];
}
