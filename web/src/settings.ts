// The three choices a user makes, kept between visits. A screen reader user would otherwise
// have to find the screen reader switch again every time, with two voices talking over it.

import type { Lang } from "./speech";

export interface Settings {
  lang: Lang;
  screenReader: boolean;
  sounds: boolean;
}

const KEY = "rupiahvision.settings";
export const DEFAULT_SETTINGS: Settings = { lang: "id-ID", screenReader: false, sounds: true };

export function loadSettings(): Settings {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<Settings>;
    return {
      lang: saved.lang === "en-US" ? "en-US" : "id-ID",
      screenReader: saved.screenReader === true,
      sounds: saved.sounds !== false,
    };
  } catch {
    return DEFAULT_SETTINGS; // storage blocked (private mode) or unreadable
  }
}

export function saveSettings(settings: Settings): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(settings));
  } catch {
    // Storage blocked: the settings last until the page is closed.
  }
}
