import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Source } from "./camera";
import type { FrameResult } from "./decision";
import type { FrameOutcome } from "./recognizer";
import { RecognitionSession, type SessionState } from "./session";

const read = (label: string): FrameOutcome => {
  const result: FrameResult = {
    label,
    confidence: 0.99,
    noteLevel: label === "unknown" ? 0 : 0.99,
    confident: label !== "unknown",
  };
  return { kind: "result", result, ms: { preprocess: 1, inference: 1 } };
};
const EMPTY = read("unknown");
const DARK: FrameOutcome = { kind: "too_dark", brightness: 5 };

/** A session on fakes. `see` sets what the model answers from now on. */
function setup({ light = false } = {}) {
  const said: string[] = [];
  let state!: SessionState;
  let answer: () => Promise<FrameOutcome> = async () => EMPTY;
  const speaker = {
    lang: "id-ID" as const,
    supported: true,
    speaking: false,
    say: (text: string) => void said.push(text),
    unlock: vi.fn(),
    cancel: vi.fn(),
    setLang: vi.fn(),
  };
  const cues = {
    enabled: true,
    unlock: vi.fn(),
    setLevel: vi.fn(),
    earcon: vi.fn(),
    stop: vi.fn(),
  };
  const loadRecognizer = vi.fn(async () => ({ recognize: () => answer() }));
  const session = new RecognitionSession((s) => (state = s), { speaker, cues, loadRecognizer });
  const camera = { alive: true, closed: 0, opened: 0 };
  const open = vi.fn(async (): Promise<Source> => {
    camera.opened++;
    camera.alive = true;
    return {
      frame: document.createElement("canvas"),
      alive: () => camera.alive,
      light: async () => light,
      close: () => void camera.closed++,
    };
  });
  return {
    session,
    said,
    camera,
    open,
    cues,
    speaker,
    loadRecognizer,
    state: () => state,
    see: (next: FrameOutcome | Error) => {
      answer = async () => {
        if (next instanceof Error) throw next;
        return next;
      };
    },
    tap: () => session.tap(open),
    wait: (ms: number) => vi.advanceTimersByTimeAsync(ms),
  };
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.spyOn(console, "error").mockImplementation(() => undefined);
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

async function running(options?: { light?: boolean }) {
  const s = setup(options);
  s.tap();
  await s.wait(0);
  expect(s.state().phase).toBe("running");
  s.said.length = 0;
  return s;
}

describe("RecognitionSession", () => {
  it("says a note once, and again on a tap while it is in view", async () => {
    const s = await running();
    s.see(read("50000"));
    await s.wait(3000);
    expect(s.said).toEqual(["Lima puluh ribu rupiah"]);
    s.tap();
    expect(s.said).toEqual(["Lima puluh ribu rupiah", "Lima puluh ribu rupiah"]);
  });

  it("ticks while aiming and goes quiet once the note is read", async () => {
    const s = await running();
    s.see({ ...read("50000"), result: { label: "50000", confidence: 0.4, noteLevel: 0.4, confident: false } } as FrameOutcome);
    await s.wait(300);
    expect(s.cues.setLevel).toHaveBeenLastCalledWith(0.4);
    s.see(read("50000"));
    await s.wait(1000);
    expect(s.cues.setLevel).toHaveBeenLastCalledWith(0);
  });

  it("does not present an earlier note as the current one", async () => {
    const s = await running();
    s.see(read("2000"));
    await s.wait(1000);
    s.see(EMPTY);
    await s.wait(2000);
    expect(s.state().current).toBeNull();
    s.said.length = 0;
    s.tap();
    expect(s.said).toEqual(["Tidak dikenali. Terakhir: Dua ribu rupiah"]);
  });

  it("answers a tap with 'not recognized' when nothing was ever read", async () => {
    const s = await running();
    s.tap();
    expect(s.said).toEqual(["Tidak dikenali"]);
  });

  it("says that the camera stopped, and a tap starts it again", async () => {
    const s = await running();
    s.camera.alive = false;
    await s.wait(200);
    expect(s.state()).toMatchObject({ phase: "error", error: "cameraLost" });
    expect(s.said.at(-1)).toMatch(/^Kamera terputus/);
    expect(s.camera.closed).toBe(1);
    s.tap();
    await s.wait(0);
    expect(s.state().phase).toBe("running");
    expect(s.camera.opened).toBe(2);
    expect(s.loadRecognizer).toHaveBeenCalledTimes(1); // the model is kept
  });

  it("survives one failed frame but not a run of them", async () => {
    const s = await running();
    s.see(new Error("wasm"));
    await s.wait(150);
    s.see(EMPTY);
    await s.wait(1000);
    expect(s.state().phase).toBe("running");
    s.see(new Error("wasm"));
    await s.wait(1000);
    expect(s.state()).toMatchObject({ phase: "error", error: "stopped" });
    expect(s.said.at(-1)).toMatch(/^Pengenalan uang terhenti/);
  });

  it("closes the camera in the background and reopens it on return", async () => {
    const s = await running();
    s.session.setVisible(false);
    expect(s.state().phase).toBe("paused");
    expect(s.camera.closed).toBe(1);
    s.see(read("1000"));
    await s.wait(3000);
    expect(s.said).toEqual([]); // nothing is said from the background
    s.session.setVisible(true);
    await s.wait(1000);
    expect(s.state()).toMatchObject({ phase: "running", current: "1000" });
  });

  it("stays idle when the page is hidden and shown before the first tap", async () => {
    const s = setup();
    s.session.setVisible(false);
    s.session.setVisible(true);
    await s.wait(100);
    expect(s.open).not.toHaveBeenCalled();
  });

  it("lets a refused camera be retried without reloading", async () => {
    const s = setup();
    s.open.mockRejectedValueOnce(new Error("NotAllowedError"));
    s.tap();
    await s.wait(0);
    expect(s.state()).toMatchObject({ phase: "error", error: "cameraError" });
    s.tap();
    await s.wait(0);
    expect(s.state().phase).toBe("running");
  });

  it.each(["hidden", "failed"])("closes an open camera when the model is %s mid-load", async (how) => {
    const s = setup();
    let fail!: (e: Error) => void;
    s.loadRecognizer.mockImplementationOnce(() => new Promise((_, reject) => (fail = reject)));
    s.tap();
    await s.wait(0);
    expect(s.camera).toMatchObject({ opened: 1, closed: 0 });
    if (how === "hidden") s.session.setVisible(false);
    else fail(new Error("offline"));
    await s.wait(0);
    expect(s.camera.closed).toBe(1);
  });

  it("runs one loop however often the page is hidden and shown", async () => {
    const s = await running();
    for (let i = 0; i < 5; i++) {
      s.session.setVisible(false);
      s.session.setVisible(true);
    }
    await s.wait(100);
    expect(s.camera.opened - s.camera.closed).toBe(1);
    s.cues.setLevel.mockClear();
    await s.wait(1500);
    expect(s.cues.setLevel.mock.calls.length).toBeLessThanOrEqual(11); // one per 150 ms
  });

  it("closes a camera that opens after the model has failed", async () => {
    const s = setup();
    s.loadRecognizer.mockRejectedValueOnce(new Error("offline"));
    let allow!: () => void;
    const source = { frame: document.createElement("canvas"), alive: () => true };
    const close = vi.fn();
    s.open.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          allow = () => resolve({ ...source, light: async () => false, close });
        }),
    );
    s.tap();
    await s.wait(0);
    expect(s.state()).toMatchObject({ phase: "error", error: "modelError" });
    allow();
    await s.wait(0);
    expect(close).toHaveBeenCalledTimes(1);
  });

  it("turns the phone's light on once when it is too dark, and says so", async () => {
    const s = await running({ light: true });
    s.see(DARK);
    await s.wait(1000);
    expect(s.said).toEqual(["Terlalu gelap. Lampu dinyalakan."]);
    await s.wait(6500);
    expect(s.said.at(-1)).toBe("Terlalu gelap");
    expect(s.said).toHaveLength(2);
  });

  it("uses the live region instead of speech in screen reader mode", async () => {
    const s = await running();
    s.session.configure({ lang: "id-ID", screenReader: true, sounds: true });
    s.see(read("100000"));
    await s.wait(1000);
    expect(s.said).toEqual([]);
    expect(s.state().announcement).toBe("Seratus ribu rupiah");
  });
});
