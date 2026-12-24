// The app is one full-screen button above a row of settings. First tap: start camera, model
// and speech (iOS needs a gesture for audio). After that it runs hands-free, and a tap asks
// "what is in front of the camera?". The picture is for sighted helpers and low-vision users.
//
// Everything visible inside the button is hidden from screen readers and replaced by one
// steady name. VoiceOver re-reads a focused button whenever its text changes, and this text
// changes several times a second.

import { useEffect, useRef, useState } from "react";
import { openCamera, stillSource, type Source } from "./camera";
import { message } from "./messages";
import { INITIAL_STATE, RecognitionSession, type SessionState } from "./session";
import { loadSettings, saveSettings, type Settings } from "./settings";

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`cannot load ${url}`));
    image.src = url;
  });
}

function formatRupiah(label: string): string {
  return `Rp${Number(label).toLocaleString("id-ID")}`;
}

export default function App() {
  const [state, setState] = useState<SessionState>(INITIAL_STATE);
  const [settings, setSettings] = useState<Settings>(loadSettings);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [session] = useState(() => new RecognitionSession(setState));

  useEffect(() => {
    session.configure(settings);
    document.documentElement.lang = settings.lang.slice(0, 2);
    saveSettings(settings);
  }, [session, settings]);

  useEffect(() => {
    const onVisibility = () => session.setVisible(document.visibilityState === "visible");
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      session.stop();
    };
  }, [session]);

  const change = (patch: Partial<Settings>) => setSettings((s) => ({ ...s, ...patch }));
  const t = (key: Parameters<typeof message>[1]) => message(settings.lang, key);

  // ?image=<url> replaces the camera with a still image (for testing without a camera).
  const testImage = new URLSearchParams(window.location.search).get("image");
  const open = async (): Promise<Source> =>
    testImage ? stillSource(await loadImage(testImage)) : openCamera(videoRef.current!);

  const { phase, status, current, lastLabel } = state;
  const running = phase === "running";
  const percent = Math.floor(state.progress * 100);

  let headline = "RupiahVision";
  let detail = "";
  let hint = "";
  if (phase === "idle") {
    headline = t("start");
    detail = t("startHint");
  } else if (phase === "loading") {
    detail = percent > 0 && percent < 100 ? `${t("loading")} ${percent}%` : t("loading");
  } else if (phase === "paused") {
    detail = t("paused");
  } else if (phase === "error" && state.error) {
    detail = t(state.error);
  } else if (running) {
    if (current) headline = formatRupiah(current);
    detail = t(status === "too_dark" ? "tooDark" : status === "seen" && !current ? "seen" : "searching");
    if (current) detail = t("askHint");
    else if (lastLabel) hint = `${t("last")} ${formatRupiah(lastLabel)}`;
  }

  const name =
    phase === "idle"
      ? `${t("start")}. ${t("startHint")}${settings.screenReader ? "" : ` ${t("startScreenReader")}`}`
      : phase === "error" && state.error
        ? t(state.error)
        : phase === "loading" || phase === "paused"
          ? t(phase)
          : t("ask");

  return (
    <main className="app">
      <button type="button" className="tap-area" aria-label={name} onClick={() => session.tap(open)}>
        <span className="view" data-status={running ? (current ? "read" : status) : "off"}>
          <video ref={videoRef} aria-hidden="true" muted playsInline />
        </span>
        <span className="readout" aria-hidden="true">
          <span className="headline" data-note={current ?? undefined}>
            {headline}
          </span>
          <span className="status">{detail}</span>
          {hint && <span className="hint">{hint}</span>}
        </span>
      </button>

      <div className="settings">
        <button
          type="button"
          lang={settings.lang === "id-ID" ? "en" : "id"}
          onClick={() => change({ lang: settings.lang === "id-ID" ? "en-US" : "id-ID" })}
        >
          {t("language")}
        </button>
        <label>
          <input
            type="checkbox"
            checked={settings.screenReader}
            onChange={(e) => change({ screenReader: e.target.checked })}
          />
          {t("screenReader")}
        </label>
        <label>
          <input
            type="checkbox"
            checked={settings.sounds}
            onChange={(e) => change({ sounds: e.target.checked })}
          />
          {t("sounds")}
        </label>
      </div>

      {/* Filled in screen reader mode, and when the browser has no speech engine. */}
      <p className="visually-hidden" role="status" aria-live="assertive">
        {state.announcement}
      </p>
    </main>
  );
}
