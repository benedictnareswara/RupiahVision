// When to speak. Mirrors ml/src/rupiahvision/training/metrics.py:
//   1. softmax(logits / temperature): calibrated probabilities (temperature fitted on val);
//   2. a frame is "confident" if its top output isn't "unknown" and its probability is at
//      least the threshold (chosen on val so at most 1% of announcements were wrong);
//   3. the app speaks only when `agree` of the last `window` frames are confident about the
//      same denomination, with at most `maxOther` saying a different one. One lucky frame
//      never triggers an announcement, and neither do two notes side by side.

export interface ModelMeta {
  run: string;
  outputs: string[];
  input: { name: string; size: number; mean: number[]; std: number[] };
  temperature: number;
  threshold: number;
}

export interface FrameResult {
  label: string; // top output: "unknown" or a denomination like "50000"
  confidence: number; // calibrated probability of `label`
  noteLevel: number; // confidence of the top guess if it's a note, else 0; drives aiming cues
  confident: boolean;
}

export function softmax(logits: ArrayLike<number>, temperature = 1): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]! / temperature);
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    out[i] = Math.exp(logits[i]! / temperature - max);
    sum += out[i]!;
  }
  for (let i = 0; i < out.length; i++) out[i]! /= sum;
  return out;
}

export function classify(logits: ArrayLike<number>, meta: ModelMeta): FrameResult {
  const probs = softmax(logits, meta.temperature);
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i]! > probs[best]!) best = i;
  const label = meta.outputs[best]!;
  const confidence = probs[best]!;
  return {
    label,
    confidence,
    // Not 1 - P(unknown): when "unknown" is the top guess but spread thin (say 0.3), that
    // would still report a strong note and tick over an empty table.
    noteLevel: label === "unknown" ? 0 : confidence,
    confident: label !== "unknown" && confidence >= meta.threshold,
  };
}

export interface AnnouncerOptions {
  window: number; // frames remembered
  agree: number; // confident frames that must agree to speak
  maxOther: number; // confident frames in the window that may say another denomination
  clearAfter: number; // frames in a row that point elsewhere before a note counts as gone
  weakFor: number; // weak reads of the same note in a row before it counts as gone too
}

export const DEFAULT_ANNOUNCER: AnnouncerOptions = {
  window: 5,
  agree: 3,
  maxOther: 1,
  clearAfter: 7,
  weakFor: 20,
};

/** Turns a stream of per-frame results into announcements, each spoken once. */
export class Announcer {
  private recent: (string | null)[] = [];
  private spoken: string | null = null;
  private awayFrames = 0;
  private weakFrames = 0;
  private readonly options: AnnouncerOptions;

  constructor(options: AnnouncerOptions = DEFAULT_ANNOUNCER) {
    this.options = options;
  }

  /** Add one frame (null for a frame that was skipped, e.g. too dark). Returns what to say. */
  push(frame: FrameResult | null): string | null {
    const label = frame?.confident ? frame.label : null;
    this.recent.push(label);
    if (this.recent.length > this.options.window) this.recent.shift();

    // A weak read of the same denomination means the note is still there but blurred or
    // tilted. Counting it as "gone" would make the app repeat itself over one shaky note. But
    // the model also gives weak reads of an empty table, so they only count for a while.
    if (this.spoken !== null) {
      if (frame?.label === this.spoken) {
        this.awayFrames = 0;
        this.weakFrames = frame.confident ? 0 : this.weakFrames + 1;
      } else {
        this.awayFrames++;
      }
      const { clearAfter, weakFor } = this.options;
      if (this.awayFrames >= clearAfter || this.weakFrames >= weakFor) this.spoken = null;
    }

    if (label === null || label === this.spoken) return null;
    const votes = this.recent.filter((l) => l === label).length;
    const others = this.recent.filter((l) => l !== null && l !== label).length;
    // Two notes in view make the reads alternate. Then neither is said.
    if (votes < this.options.agree || others > this.options.maxOther) return null;
    this.spoken = label;
    this.awayFrames = this.weakFrames = 0;
    return label;
  }

  /** The announced denomination while its note is still in view, else null. */
  get current(): string | null {
    return this.spoken;
  }

  reset(): void {
    this.recent = [];
    this.spoken = null;
    this.awayFrames = this.weakFrames = 0;
  }
}
