// Turn-taking for voice mode (voice.js): from the voice detector's chance of speech in each 32 ms frame of 16 kHz
// audio, when someone starts talking, pauses, carries on and finishes. Starting needs a few frames of speech in a
// row, so a click or a cough doesn't count. A pause (a quarter second of quiet) is when voice.js reads what was
// said so far and, if it sounds finished, asks it ahead; how long the quiet must last for the turn to be over is
// then set from those words (wait()): a question is answered sooner than a sentence left hanging on "and". Over the
// voice's own speech, starting needs a little more (its echo can leak back past the browser's echo cancellation),
// and `long` says when there has been enough speech that it can't be a "yeah" or a cough. The audio from a little
// before the start is kept, so the first word isn't clipped. Also the words that tell a finished thought from one
// that goes on, a "mm-hmm" from an interruption, and "stop" from a question.

export const FRAME = 512; // samples a frame, at 16 kHz
const RATE = 16000;
export const ms = (t) => Math.round((t * RATE) / 1000 / FRAME);

export const DEFAULTS = {
  start: 0.5, // chance of speech that counts as talking
  startFrames: ms(96),
  stop: 0.35, // below this counts as quiet
  pauseFrames: ms(250), // quiet that is a pause: what was said so far is read
  stopFrames: ms(1000), // quiet that ends the turn if the words of its pause aren't in yet (wait() sets it from them)
  over: 0.7, // while the voice is speaking
  overFrames: ms(160),
  longFrames: ms(600), // speech over the voice that is more than a "yeah"
  before: ms(320), // audio kept from before the start
  shortest: ms(250), // less speech than this is dropped as noise
  longest: ms(30000),
};

/** Feed it each frame with push(chance, frame, overVoice); it answers with what happened, if anything:
 *  { type: 'start', over } when someone starts talking (`over`: while the voice was speaking);
 *  { type: 'pause', audio } after a quarter second of quiet, with the speech so far; { type: 'resume' } when they
 *  carry on after one; { type: 'long' } once the turn holds `longFrames` of speech; and { type: 'end', audio }
 *  once the quiet is as long as wait() set, or { type: 'drop' } if there was too little speech to be words. */
export class Turns {
  constructor(options = {}) {
    this.o = { ...DEFAULTS, ...options };
    this.reset();
  }

  reset() {
    this.talking = false;
    this.run = 0; // frames in a row over the start level
    this.quiet = 0; // frames in a row under the stop level, while talking
    this.voiced = 0; // frames of speech in this turn
    this.recent = []; // the last frames before a start
    this.frames = [];
    this.paused = false;
    this.long = false;
    this.stopAt = this.o.stopFrames;
  }

  /** The quiet (in frames) that ends this turn, from now on. */
  wait(frames) {
    this.stopAt = frames;
  }

  /** The turn's speech so far, without the quiet at its end. */
  audio() {
    return join(this.frames.slice(0, this.frames.length - this.quiet));
  }

  push(chance, frame, overVoice = false) {
    const o = this.o;
    if (!this.talking) {
      this.recent.push(frame);
      if (this.recent.length > o.before + o.overFrames) this.recent.shift();
      const [level, needed] = overVoice ? [o.over, o.overFrames] : [o.start, o.startFrames];
      this.run = chance >= level ? this.run + 1 : 0;
      if (this.run < needed) return null;
      const run = this.run, frames = this.recent.slice(-(o.before + run));
      this.reset();
      this.talking = true;
      this.frames = frames;
      this.voiced = run;
      return { type: 'start', over: overVoice };
    }
    this.frames.push(frame);
    if (chance >= o.stop) {
      this.quiet = 0;
      this.voiced++;
      if (this.paused) {
        this.paused = false;
        this.stopAt = o.stopFrames;
        return { type: 'resume' };
      }
      if (!this.long && this.voiced >= o.longFrames) {
        this.long = true;
        return { type: 'long' };
      }
      if (this.frames.length < o.longest) return null;
    } else this.quiet++;
    const enough = this.voiced >= o.shortest;
    if (this.quiet === o.pauseFrames && enough && this.quiet < this.stopAt) {
      this.paused = true;
      return { type: 'pause', audio: this.audio() };
    }
    if (this.quiet < this.stopAt && this.frames.length < o.longest) return null;
    const audio = this.audio();
    this.reset();
    return enough ? { type: 'end', audio } : { type: 'drop' };
  }
}

function join(frames) {
  const audio = new Float32Array(frames.length * FRAME);
  frames.forEach((f, i) => audio.set(f, i * FRAME));
  return audio;
}

// Words a thought that goes on ends with: "I want to make bread and…", "it's for my…".
const TRAILING = new Set(('and but or nor so because cause like um uh er erm hmm the a an to of with without if ' +
  'that than then my your our their his her its is are was were be been for in on at by about into onto from when ' +
  'which what how why where who whose i we you they it just also as can could would should will do does did have ' +
  'has had not very really more some any this these those there well basically actually maybe plus while ' +
  'until unless whether though although since after before').split(' '));

/** Whether `text` (what was heard so far) sounds like a finished thought: not ending on "and", "the", a comma or a
 *  trailing dash. */
export function finished(text) {
  const t = text.trim();
  if (!/\p{L}/u.test(t)) return false;
  if (/(\.\.\.|…|,|-|—|–)$/.test(t)) return false;
  const last = t.toLowerCase().replace(/[^\p{L}\p{N}']+$/u, '').split(/[^\p{L}\p{N}']+/u).at(-1);
  return !TRAILING.has(last);
}

/** How long a quiet ends a turn whose words so far are `text`, in frames: soonest after a question, longer after a
 *  statement (often what a question goes on from), and much longer after words that go on. Never under the 0.7 s
 *  turns ended after before (2026-11-01: at 0.42 s and 0.52 s people were cut off at a pause mid-thought, since the
 *  recogniser ends most of what it hears with a full stop or a question mark); a reply asked ahead at the first
 *  pause is ready by then anyway. */
export function waitFor(text) {
  if (!finished(text)) return ms(1600);
  return /\?["'”’)]*$/.test(text.trim()) ? ms(700) : ms(900);
}

const norm = (text) => text.toLowerCase().replace(/[^\p{L}\p{N}' -]+/gu, ' ').replace(/\s+/g, ' ').trim();

// What people say while listening, which shouldn't stop a reply.
const BACKCHANNEL = /^((m+-?)?h?m+(-?hm+)?|mhm|uh-?huh|yeah|yea|yep|yes|yup|right|okay|ok|sure|cool|nice|great|i see|got it|ah|aha|oh|ooh|wow|really|true|exactly|alright|all right|indeed|interesting|good|fine|thanks|thank you)( (yeah|yes|okay|ok|right|sure|i see))?$/;

/** Whether `text`, said over the reply, is only listening ("mm-hmm", "yeah", "right") or noise. */
export function backchannel(text) {
  const t = norm(text);
  return !/\p{L}{2,}/u.test(t) || BACKCHANNEL.test(t);
}

const STOP = /^((ok|okay|oh|no|hey|alright|all right|please|just|um|uh) )*(stop|stop it|stop talking|stop please|please stop|wait|wait a (second|sec|minute|moment)|hold on|hang on|shh+|sh+|hush|quiet|be quiet|pause|enough|that's enough|that is enough|never ?mind|cancel|shut up)( please| now| then| there)?$/;

/** Whether `text`, said over the reply, only asks it to stop ("stop", "wait", "hold on"), not a question. */
export function stopWord(text) {
  return STOP.test(norm(text));
}

/**
 * Tells the user's voice from the reply's own, leaking from the speakers into the microphone (the browser's echo
 * cancellation doesn't remove sound the page plays itself on most browsers). While the reply plays, the microphone's
 * level is mostly its echo, a steady share of what is played: push(mic, out) for each frame (RMS levels; `out` the
 * loudest the voice was over the last quarter second, since its echo arrives late) learns that share, and answers
 * whether the microphone is louder than the echo explains, so could be the user talking over it. With nothing
 * playing, anything could be. `learn` false (the user is known to be talking) holds what it has learnt, so a long
 * interruption isn't taken for a louder echo.
 */
export class EchoGate {
  constructor({ margin = 2.5, floor = 0.004, start = 1, rate = 0.1, slow = 0.02, learnAbove = 0.02 } = {}) {
    Object.assign(this, { margin, floor, rate, slow, learnAbove, share: start });
  }

  push(mic, out, learn = true) {
    if (out < 1e-4) return true;
    const user = mic > this.margin * this.share * out + this.floor;
    if (!learn) return user;
    // Learnt only while the voice is clearly playing (between words the share is mostly room noise over almost
    // nothing), mostly from the frames that look like echo, so talking over the reply barely teaches it to expect
    // more; slowly from the rest too, so an echo louder than it first allows for is learnt within a second or two.
    if (out > this.learnAbove) this.share += (user ? this.slow : this.rate) * (mic / out - this.share);
    return user;
  }
}
