// The phone's camera: open it, notice when it stops delivering pictures, close it.
//
// A phone takes the camera away without telling the user: when the screen locks, another app
// opens, or a call comes in. The last picture then stays on screen, which a blind user can't
// see. `alive` is how the session finds out.

import type { FrameSource } from "./recognizer";

const STALL_MS = 2000; // a camera that shows no new picture for this long has stopped

/** Where frames come from. The camera in the app; a still image or a fake in tests. */
export interface Source {
  readonly frame: FrameSource;
  /** False once the source has stopped delivering new pictures. */
  alive(now: number): boolean;
  /** Turn the phone's light on. Resolves to false if it has none the browser can use. */
  light(): Promise<boolean>;
  close(): void;
}

export function stillSource(image: HTMLImageElement): Source {
  return { frame: image, alive: () => true, light: async () => false, close: () => undefined };
}

export async function openCamera(video: HTMLVideoElement): Promise<Source> {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  const track = stream.getVideoTracks()[0]!;
  const close = () => {
    for (const t of stream.getTracks()) t.stop();
    if (video.srcObject === stream) video.srcObject = null;
  };
  try {
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
  } catch (e) {
    close();
    throw e;
  }

  let lastTime = -1;
  let changedAt = performance.now();
  return {
    frame: video,
    alive(now) {
      if (video.currentTime !== lastTime) {
        lastTime = video.currentTime;
        changedAt = now;
      }
      return track.readyState === "live" && now - changedAt < STALL_MS;
    },
    async light() {
      // `torch` is missing from TypeScript's DOM types. Browsers without it report no
      // capability, so this stays false there.
      const capabilities = track.getCapabilities?.() as { torch?: boolean } | undefined;
      if (!capabilities?.torch) return false;
      try {
        await track.applyConstraints({ advanced: [{ torch: true } as MediaTrackConstraintSet] });
        return true;
      } catch {
        return false;
      }
    },
    close,
  };
}
