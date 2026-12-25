// One recognition session: camera (or a test image) -> model -> voting -> speech and cues.
// Owns the frame loop so React only renders the state it reports.
//
// The rule behind most of this file: the app never stops without saying so. A sighted user
// sees a frozen picture or an error; a blind user only hears silence, which also means "no
// note here".

import type { Source } from "./camera";
import { Cues } from "./cues";
import { Announcer } from "./decision";
import { speechFor } from "./labels";
import { message, type MessageKey } from "./messages";
import { Recognizer } from "./recognizer";
import type { Settings } from "./settings";
import { type Lang, Speaker } from "./speech";

const FRAME_INTERVAL_MS = 150; // ~6 frames per second when inference is fast enough
const HINT_COOLDOWN_MS = 6000; // don't repeat "too dark" more often than this
const PROGRESS_EVERY_MS = 8000; // on a slow first download, say how far it is this often
const MAX_FAILED_FRAMES = 3; // failures in a row before giving up and saying so

export type Phase = "idle" | "loading" | "running" | "paused" | "error";
export type Status = "searching" | "too_dark" | "seen";

export interface SessionState {
  phase: Phase;
  status: Status;
  current: string | null; // announced denomination whose note is still in view
  lastLabel: string | null; // last announced denomination
  announcement: string; // text for the aria-live region (screen reader mode)
  progress: number; // share of the model downloaded, 0..1
  error: MessageKey | null;
}

export const INITIAL_STATE: SessionState = {
  phase: "idle",
  status: "searching",
  current: null,
  lastLabel: null,
  announcement: "",
  progress: 0,
  error: null,
};

/** The parts a test replaces. */
export interface SessionParts {
  speaker: Pick<Speaker, "lang" | "supported" | "speaking" | "say" | "unlock" | "cancel" | "setLang">;
  cues: Pick<Cues, "enabled" | "unlock" | "setLevel" | "earcon" | "stop">;
  loadRecognizer: (onProgress: (share: number) => void) => Promise<Pick<Recognizer, "recognize">>;
}

export class RecognitionSession {
  private state: SessionState = INITIAL_STATE;
  private readonly speaker: SessionParts["speaker"];
  private readonly cues: SessionParts["cues"];
  private readonly loadRecognizer: SessionParts["loadRecognizer"];
  private readonly announcer = new Announcer();
  private recognizer: Pick<Recognizer, "recognize"> | null = null;
  private open: (() => Promise<Source>) | null = null;
  private source: Source | null = null;
  private wakeLock: { release(): Promise<void> } | null = null;
  private lightTried = false;
  private lastHintAt = -Infinity;
  /** Goes up on every start, pause and stop. Work begun under an older number is dropped. */
  private run = 0;
  private readonly onChange: (state: SessionState) => void;
  private screenReaderMode = false;

  constructor(onChange: (state: SessionState) => void, parts: Partial<SessionParts> = {}) {
    this.onChange = onChange;
    this.speaker = parts.speaker ?? new Speaker("id-ID");
    this.cues = parts.cues ?? new Cues();
    this.loadRecognizer = parts.loadRecognizer ?? Recognizer.load;
  }

  get lang(): Lang {
    return this.speaker.lang;
  }

  private update(patch: Partial<SessionState>): void {
    this.state = { ...this.state, ...patch };
    this.onChange(this.state);
  }

  /** Speak through the speech engine, or hand the text to the screen reader. */
  private say(text: string): void {
    if (this.screenReaderMode || !this.speaker.supported) {
      // Changing the text (even to the same words) makes the live region announce again.
      this.update({ announcement: this.state.announcement === text ? `${text} ` : text });
    } else {
      this.speaker.say(text);
    }
  }

  /** The one action of the full-screen button. Must run inside the tap handler: iOS only
   *  allows speech and sound that a gesture started. */
  tap(open: () => Promise<Source>): void {
    this.speaker.unlock();
    this.cues.unlock();
    switch (this.state.phase) {
      case "idle":
      case "paused":
      case "error":
        this.open = open;
        void this.start();
        break;
      case "loading":
        this.say(this.progressText());
        break;
      case "running":
        this.say(this.answer());
        break;
    }
  }

  /** What is in front of the camera now? Never passes an old value off as the current one. */
  private answer(): string {
    const { current, lastLabel } = this.state;
    if (current) return speechFor(current, this.lang);
    const notNow = speechFor("unknown", this.lang);
    if (!lastLabel) return notNow;
    return `${notNow}. ${message(this.lang, "last")} ${speechFor(lastLabel, this.lang)}`;
  }

  private progressText(): string {
    const percent = Math.floor(this.state.progress * 100);
    const loading = message(this.lang, "loading");
    return percent > 0 && percent < 100
      ? `${loading}, ${percent} ${message(this.lang, "percent")}`
      : loading;
  }

  private async start(): Promise<void> {
    const run = ++this.run;
    this.release();
    this.update({ phase: "loading", status: "searching", current: null, error: null });
    this.say(message(this.lang, "loading"));
    const timer = setInterval(() => this.say(this.progressText()), PROGRESS_EVERY_MS);

    let source: Source;
    try {
      const opening = this.open!();
      // Held from the moment it opens, so that leaving or a failed model closes it. If either
      // came first, while the permission question was still open, close it here.
      opening
        .then((s) => (run === this.run ? (this.source = s) : s.close()))
        .catch(() => undefined);
      const loading = this.recognizer
        ? Promise.resolve(this.recognizer)
        : this.loadRecognizer((progress) => run === this.run && this.update({ progress }));
      [source, this.recognizer] = await Promise.all([
        opening.catch((e: unknown) => Promise.reject({ key: "cameraError", e })),
        loading.catch((e: unknown) => Promise.reject({ key: "modelError", e })),
      ]);
    } catch (failure) {
      console.error(failure);
      if (run === this.run) this.fail((failure as { key: MessageKey }).key);
      return;
    } finally {
      clearInterval(timer);
    }
    if (run !== this.run) return; // stopped or hidden while loading

    this.lightTried = false;
    this.lastHintAt = -Infinity;
    this.update({ phase: "running" });
    this.say(message(this.lang, "ready"));
    void this.keepScreenOn(run);
    void this.loop(run, source, this.recognizer);
  }

  private fail(key: MessageKey): void {
    this.run++;
    this.release();
    this.update({ phase: "error", current: null, error: key });
    this.say(message(this.lang, key));
  }

  private async loop(
    run: number,
    source: Source,
    recognizer: Pick<Recognizer, "recognize">,
  ): Promise<void> {
    let failed = 0;
    while (run === this.run) {
      const started = performance.now();
      if (!source.alive(started)) return this.fail("cameraLost");
      try {
        const outcome = await recognizer.recognize(source.frame);
        if (run !== this.run) return;
        failed = 0;
        if (outcome.kind === "too_dark") this.onDark(run, source, started);
        else if (outcome.kind === "result") {
          const { result } = outcome;
          const spoken = this.announcer.push(result);
          // The ticks are for aiming. Once the note is read they would only talk over the value.
          this.cues.setLevel(this.announcer.current ? 0 : result.noteLevel);
          this.show(result.noteLevel >= 0.5 ? "seen" : "searching");
          if (spoken) {
            this.cues.earcon();
            this.update({ lastLabel: spoken });
            this.say(speechFor(spoken, this.lang));
          }
        }
      } catch (e) {
        console.error(e);
        if (run !== this.run) return;
        if (++failed >= MAX_FAILED_FRAMES) return this.fail("stopped");
      }
      const elapsed = performance.now() - started;
      await new Promise((r) => setTimeout(r, Math.max(0, FRAME_INTERVAL_MS - elapsed)));
    }
  }

  /** Report the frame's status, but only when something on screen changes. */
  private show(status: Status): void {
    const { current } = this.announcer;
    if (status !== this.state.status || current !== this.state.current) {
      this.update({ status, current });
    }
  }

  private onDark(run: number, source: Source, now: number): void {
    this.cues.setLevel(0);
    this.announcer.push(null);
    this.show("too_dark");
    if (now - this.lastHintAt <= HINT_COOLDOWN_MS || this.speaker.speaking) return;
    this.lastHintAt = now;
    if (this.lightTried) {
      this.say(message(this.lang, "tooDark"));
      return;
    }
    this.lightTried = true;
    void source.light().then((on) => {
      if (run === this.run) this.say(message(this.lang, on ? "lightOn" : "tooDark"));
    });
  }

  /** The page went to the background or came back (screen lock, app switch, phone call). */
  setVisible(visible: boolean): void {
    if (!visible && (this.state.phase === "running" || this.state.phase === "loading")) {
      this.run++;
      this.release();
      this.speaker.cancel();
      this.update({ phase: "paused", current: null });
    } else if (visible && this.state.phase === "paused") {
      void this.start();
    }
  }

  /** The user holds the phone still and doesn't touch it, so it would lock by itself. */
  private async keepScreenOn(run: number): Promise<void> {
    try {
      const lock = await navigator.wakeLock?.request("screen");
      if (!lock) return;
      if (run === this.run) this.wakeLock = lock;
      else await lock.release();
    } catch {
      // Refused, for example in low power mode. The app works, the screen just locks sooner.
    }
  }

  private release(): void {
    this.cues.stop();
    this.announcer.reset();
    this.source?.close();
    this.source = null;
    this.wakeLock?.release().catch(() => undefined);
    this.wakeLock = null;
  }

  configure({ lang, screenReader, sounds }: Settings): void {
    this.speaker.setLang(lang);
    this.screenReaderMode = screenReader;
    if (screenReader) this.speaker.cancel(); // or both voices finish the sentence
    this.cues.enabled = sounds;
  }

  stop(): void {
    this.run++;
    this.release();
  }
}
