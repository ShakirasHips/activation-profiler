// Turn-taking for voice mode (voice.js): from the voice detector's chance of speech in each 32 ms frame of 16 kHz
// audio, when someone starts talking, when they have finished, and when they talk over the reply being spoken.
// Starting needs a few frames of speech in a row, so a click or a cough doesn't count; finishing needs ~0.7 s of
// quiet. Talking over the reply needs more (a higher chance, held longer), since the voice's own sound can leak
// back through the speakers past the browser's echo cancellation. The audio from a little before the start is
// kept, so the first word isn't clipped.

export const FRAME = 512; // samples a frame, at 16 kHz
const RATE = 16000;
const ms = (t) => Math.round((t * RATE) / 1000 / FRAME);

export const DEFAULTS = {
  start: 0.5, // chance of speech that counts as talking
  startFrames: ms(96),
  stop: 0.35, // below this counts as quiet
  stopFrames: ms(700),
  interrupt: 0.8, // while the reply is spoken
  interruptFrames: ms(250),
  before: ms(320), // audio kept from before the start
  shortest: ms(250), // less speech than this is dropped as noise
  longest: ms(30000),
};

/** Feed it each frame with push(chance, frame, speaking); it answers with what happened, if anything:
 *  { type: 'start' } when someone starts talking (or 'interrupt', if the reply was being spoken), and
 *  { type: 'end', audio } once they finish, with their speech as one Float32Array, or { type: 'drop' } if it was
 *  too short to be words. */
export class Turns {
  constructor(options = {}) {
    this.o = { ...DEFAULTS, ...options };
    this.reset();
  }

  reset() {
    this.talking = false;
    this.run = 0; // frames in a row over the start (or interrupt) level
    this.quiet = 0; // frames in a row under the stop level, while talking
    this.voiced = 0; // frames of speech in this turn
    this.recent = []; // the last frames before a start
    this.frames = [];
  }

  push(chance, frame, speaking = false) {
    const o = this.o;
    if (!this.talking) {
      this.recent.push(frame);
      if (this.recent.length > o.before + o.interruptFrames) this.recent.shift();
      const [level, needed] = speaking ? [o.interrupt, o.interruptFrames] : [o.start, o.startFrames];
      this.run = chance >= level ? this.run + 1 : 0;
      if (this.run < needed) return null;
      this.talking = true;
      this.frames = this.recent.slice(-(o.before + this.run));
      this.recent = [];
      this.voiced = this.run;
      this.quiet = 0;
      return { type: speaking ? 'interrupt' : 'start' };
    }
    this.frames.push(frame);
    if (chance >= o.stop) {
      this.quiet = 0;
      this.voiced++;
    } else this.quiet++;
    if (this.quiet < o.stopFrames && this.frames.length < o.longest) return null;
    const enough = this.voiced >= o.shortest;
    // The quiet at the end is left out.
    const kept = this.frames.slice(0, this.frames.length - this.quiet);
    this.talking = false;
    this.run = 0;
    this.frames = [];
    if (!enough) return { type: 'drop' };
    const audio = new Float32Array(kept.length * FRAME);
    kept.forEach((f, i) => audio.set(f, i * FRAME));
    return { type: 'end', audio };
  }
}
