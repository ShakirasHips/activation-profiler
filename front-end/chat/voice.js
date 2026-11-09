// Voice mode for the chat (chat-app.js): a conversation, not turns. All on the device: the microphone's sound goes to
// a voice detector (hear-worker.js, Silero) whose chances drive the turn-taking (voice-turns.js), and to the speech
// recogniser (the same worker, Moonshine), which reads what is said while it is said.
//  - While the user talks, their words so far are read every 1.2 s: shown on the talk screen and sent to the chat
//    (`prepare`), which routes them and loads the package and its notes and reads the conversation ahead.
//  - At a pause (a quarter second of quiet) the words are read again, and if they sound finished the question is
//    asked ahead (`guess`): its reply is written and made into speech but held back. How long the quiet must last
//    for the turn to be over is set from the words: a question 0.7 s, a sentence 0.9 s, one left hanging on "and…"
//    1.6 s (never sooner than before the reply was asked ahead, as people pause mid-thought and the recogniser puts
//    a full stop on most things). If they carry on, what was asked ahead is dropped; once the turn is over it is `commit`ted, and
//    said at once if it is ready. If nothing is ready a moment later, a short "Hmm," or "Okay." covers the wait (and
//    "Let me see." if it goes on), as a person would.
//  - The reply is said a sentence at a time as it is written (speech-text.js), each piece made on its own
//    (student-voice-worker.js), trimmed of the silence the voice puts around it, and played on the audio clock with
//    the pause a person would leave after it. The voice is the student distilled from Kokoro (student-voice-worker.js) where the server has it,
//    else the device's own voices (speechSynthesis, on-device ones only; ?voice=device), or Kokoro itself
//    (voice-worker.js, ?voice=kokoro), which is too slow on most CPUs.
//  - Talking over it fades it down at once, and nothing new starts while the user talks. A "yeah" or "mm-hmm" lets it
//    carry on; "stop" or "wait" stops it; more than that (0.6 s of speech, or words that aren't listening noises)
//    stops it and is the next question, and the conversation keeps only the sentences that had started being said
//    (`interrupt`). Talking again just after asking, before the reply has said much, carries the question on: the
//    question and its reply are taken back (`retract`) and the two parts asked as one.
import { Sentences } from './speech-text.js';
import { EchoGate, Turns, backchannel, finished, stopWord, waitFor, ms } from './voice-turns.js';
import { forget } from './voice-files.js';

const rmsOf = (a) => {
  let sum = 0;
  for (const v of a) sum += v * v;
  return Math.sqrt(sum / a.length);
};

const PARTIAL_EVERY = ms(1200); // frames of a turn between readings of its words while it goes on
const PARTIAL_MOST = ms(10000); // none past this: reading a long turn takes longer each time
const MERGE_SAID = 1500; // ms: a reply that has said less than this is taken back if the question carries on
const FILLER_AFTER = 450; // ms after the turn ends with nothing ready to say
const FILLER_AGAIN = 2600; // ms after that, if still nothing
const DUCK = 0.25; // the voice's level while the user talks over it
// Seconds of quiet after a sentence, after a piece that ends at a comma, and after a "Hmm," (with the 60 ms each
// piece keeps after its sound, a sentence is followed by about half a second, as the voice paces a paragraph read in
// one go; 0.24 s sounded rushed).
const PAUSE = { sentence: 0.45, piece: 0.15, filler: 0.3 };

// What it says to cover a wait: after a question, after anything else, and if the wait goes on.
const FILLERS = {
  question: ['Hmm,', 'Hmm, let me think.', 'Let me see.', 'Okay, let me think.'],
  statement: ['Mm-hmm.', 'Okay.', 'Right.', 'I see.'],
  again: ['Just a moment.', 'Let me see.', 'One moment.'],
};
const fillerSpeed = (t) => (/^(hmm|mm)/i.test(t) ? 0.9 : 1);
// `?pitch=` on the page: how much more the student voice's pitch moves than it predicts (its own default otherwise,
// student-voice-worker.js's PITCH_RANGE; 1 is the voice as it was before 2026-11-09).
const PITCH = (() => {
  try {
    const v = Number(new URLSearchParams(location.search).get('pitch'));
    return v > 0 && v < 4 ? v : null;
  } catch {
    return null;
  }
})();

/** The user's words carried on from what they said before (a question taken back): a thought left hanging loses the
 *  full stop the recogniser gave it. */
function join(before, after) {
  if (!before) return after;
  if (!after) return before;
  return finished(before) ? `${before} ${after}` : `${before.replace(/[.…]+$/, '')} ${after.replace(/^\p{Lu}(?!\p{Lu})/u, (c) => c.toLowerCase())}`;
}

/** The device's own voices: instant and nothing to download, but robotic on some systems. Only voices that run on
 *  the device are used (Chrome's "Google" voices send the text away). One sentence is handed over at a time, so the
 *  rest can be held back while the user talks. */
class DeviceSpeaker {
  constructor(onChange) {
    Object.assign(this, { onChange, voice: null, speaking: false, holds: new Set(), q: [], current: null });
  }

  /** How loud it is now, 0 to 1. Its sound can't be read, so a made-up wobble while it speaks. */
  level() {
    if (!this.speaking) return 0;
    const t = performance.now() / 1000;
    return 0.35 + 0.25 * Math.sin(t * 17) * Math.sin(t * 5.3);
  }

  audible() {
    return this.speaking;
  }

  busy() {
    return !!this.current || this.q.length > 0;
  }

  async load() {
    if (!('speechSynthesis' in self)) throw new Error('this browser has no speech synthesis');
    let all = speechSynthesis.getVoices();
    if (!all.length) await new Promise((r) => { speechSynthesis.onvoiceschanged = r; setTimeout(r, 1000); });
    all = speechSynthesis.getVoices().filter((v) => v.localService && /^en(-|_|$)/i.test(v.lang));
    // A natural-sounding one if there is one, else the language's default.
    this.voice = all.find((v) => /natural|neural|premium|enhanced|siri/i.test(v.name)) ?? all.find((v) => v.default) ?? all[0] ?? null;
    if (!this.voice) throw new Error('no English voice on this device');
    return this.voice.name;
  }

  /** Says `text` after anything queued; `started()` when it starts, and resolves when it ends (or is cancelled). */
  say(text, started) {
    return new Promise((done) => {
      this.q.push({ text, started, done });
      this.next();
    });
  }

  next() {
    if (this.holds.size || this.current || !this.q.length) return;
    const item = (this.current = this.q.shift());
    const u = new SpeechSynthesisUtterance(item.text);
    u.voice = this.voice;
    u.lang = this.voice.lang;
    u.onstart = () => {
      if (this.current !== item) return;
      this.speaking = true;
      item.started?.();
      this.onChange();
    };
    u.onend = u.onerror = () => {
      if (this.current !== item) return;
      this.speaking = false;
      this.current = null;
      item.done();
      this.onChange();
      this.next();
    };
    speechSynthesis.speak(u);
  }

  hold(reason) {
    this.holds.add(reason);
  }

  release(reason) {
    this.holds.delete(reason);
    this.next();
  }

  // An utterance already speaking can't be turned down.
  duck() {}

  cancel() {
    const items = [...this.q, ...(this.current ? [this.current] : [])];
    this.q = [];
    this.current = null;
    this.speaking = false;
    speechSynthesis.cancel();
    items.forEach((i) => i.done());
    this.onChange();
  }
}

/** A voice in a worker (the student voice, or Kokoro-82M in voice-worker.js), played through the page's audio.
 *  Sentences are made in order while earlier ones play, and each is scheduled on the audio clock right after the
 *  one before, with its pause, so nothing waits on the page's own thread. Everything it plays goes through one gain
 *  (turned down while the user talks over it, and faded out when stopped) and an analyser (how loud it is, for the
 *  talk screen and the echo gate). */
class WorkerSpeaker {
  constructor(worker, ctx, voice, name, onChange) {
    // `epoch` counts cancels: a sentence made before one isn't played. `ready`: clips in order, not yet scheduled;
    // `scheduled`: on the audio clock, playing or about to.
    Object.assign(this, { worker, ctx, voice, name, onChange, seq: 0, epoch: 0, made: new Map(), ready: [], scheduled: [], holds: new Set(), end: 0, lastKind: 'sentence', ducked: false });
    this.gain = ctx.createGain();
    this.analyser = Object.assign(ctx.createAnalyser(), { fftSize: 1024 });
    this.gain.connect(this.analyser).connect(ctx.destination);
    this.samples = new Float32Array(this.analyser.fftSize);
    worker.addEventListener('message', ({ data: m }) => {
      if (m.type === 'said') this.made.get(m.seq)?.(m.audio);
    });
  }

  async load() {
    return this.name;
  }

  /** The audio for `text` (or null if cancelled first), without playing it. */
  make(text, { speed = 1 } = {}) {
    const seq = this.seq++;
    const made = new Promise((r) => this.made.set(seq, r));
    this.worker.postMessage({ type: 'say', id: seq, seq, text, voice: this.voice, speed, ...(PITCH ? { range: PITCH } : {}) });
    return made.finally(() => this.made.delete(seq));
  }

  /** Says `text` after everything before it; `started()` when its sound starts, and resolves once it has been said
   *  (or dropped). `kind`: 'sentence' or 'piece' (it ends at a comma), for the pause after it. */
  say(text, started, { kind = 'sentence' } = {}) {
    return this.enqueue(this.make(text), started, kind);
  }

  /** Plays audio already made (a "Hmm,"), after what is queued. */
  play(audio, started) {
    return this.enqueue(Promise.resolve(audio), started, 'filler');
  }

  enqueue(made, started, kind) {
    const epoch = this.epoch;
    return new Promise((done) => {
      const clip = { audio: null, kind, started, done };
      this.ready.push(clip);
      made.then((audio) => {
        if (epoch !== this.epoch) return;
        if (!audio?.length) {
          this.ready.splice(this.ready.indexOf(clip), 1);
          done();
        } else clip.audio = audio;
        this.pump();
      });
    });
  }

  // Schedules the clips that are ready, in order, unless held.
  pump() {
    while (!this.holds.size && this.ready[0]?.audio) {
      const clip = this.ready.shift(), now = this.ctx.currentTime;
      clip.buffer ??= (() => {
        const b = this.ctx.createBuffer(1, clip.audio.length, 24000);
        b.copyToChannel(clip.audio, 0);
        return b;
      })();
      // Right after the last clip, with its pause; or now, if that was a while ago.
      const at = Math.max(now + 0.01, this.end > now - 0.05 ? this.end + PAUSE[this.lastKind] : now);
      const src = this.ctx.createBufferSource();
      src.buffer = clip.buffer;
      src.connect(this.gain);
      src.start(at);
      Object.assign(clip, { src, at, until: at + clip.buffer.duration });
      this.end = clip.until;
      this.lastKind = clip.kind;
      this.scheduled.push(clip);
      clip.timer = setTimeout(() => {
        clip.started?.();
        this.onChange();
      }, Math.max(0, (at - now) * 1000));
      src.onended = () => {
        this.scheduled.splice(this.scheduled.indexOf(clip), 1);
        clip.done();
        this.onChange();
      };
    }
  }

  /** Nothing new starts for `reason` (the user talking, a reply asked ahead): clips scheduled but not started go
   *  back to wait. */
  hold(reason) {
    this.holds.add(reason);
    const now = this.ctx.currentTime, later = this.scheduled.filter((c) => c.at > now + 0.005);
    for (const c of later) {
      clearTimeout(c.timer);
      c.src.onended = null;
      c.src.stop();
      this.scheduled.splice(this.scheduled.indexOf(c), 1);
    }
    this.ready.unshift(...later);
    const last = this.scheduled.at(-1);
    this.end = last?.until ?? Math.min(this.end, now);
    if (last) this.lastKind = last.kind;
  }

  release(reason) {
    this.holds.delete(reason);
    this.pump();
  }

  /** Turned down (`on`) while the user talks over it, or back up. */
  duck(on) {
    if (this.ducked === on) return;
    this.ducked = on;
    const g = this.gain.gain, now = this.ctx.currentTime;
    g.cancelScheduledValues(now);
    g.setValueAtTime(g.value, now);
    g.setTargetAtTime(on ? DUCK : 1, now, on ? 0.03 : 0.12);
  }

  /** Playing now. */
  audible() {
    const now = this.ctx.currentTime;
    return this.scheduled.some((c) => c.at <= now && now < c.until);
  }

  /** Something playing, scheduled or made and waiting. */
  busy() {
    return this.scheduled.length > 0 || this.ready.some((c) => c.audio);
  }

  /** The RMS of what it is playing now. */
  rms() {
    if (!this.scheduled.length) return 0;
    this.analyser.getFloatTimeDomainData(this.samples);
    return rmsOf(this.samples);
  }

  /** How loud it is now, 0 to 1. */
  level() {
    return Math.min(1, this.rms() * 6);
  }

  /** Stops everything, with a quick fade rather than a click. */
  cancel() {
    this.epoch++;
    this.worker.postMessage({ type: 'cancel' });
    for (const r of this.made.values()) r(null);
    for (const c of this.ready) c.done();
    this.ready = [];
    const now = this.ctx.currentTime, g = this.gain.gain;
    if (this.scheduled.length) {
      g.cancelScheduledValues(now);
      g.setValueAtTime(g.value, now);
      g.linearRampToValueAtTime(0, now + 0.06);
      for (const c of this.scheduled) {
        clearTimeout(c.timer);
        c.src.onended = null;
        try {
          c.src.stop(now + 0.07);
        } catch {}
        c.done();
      }
      g.setValueAtTime(1, now + 0.08);
    } else {
      g.cancelScheduledValues(now);
      g.setValueAtTime(1, now);
    }
    this.scheduled = [];
    this.end = 0;
    this.ducked = false;
    this.onChange();
  }
}

// A worker that answers 'ready' or 'error' to its init message. (Each is made where it is named, as
// new Worker(new URL(...)), so the build bundles it.)
function startWorker(w, init) {
  const ready = new Promise((resolve, reject) => {
    const on = ({ data: m }) => {
      if (m.type === 'ready') resolve();
      else if (m.type === 'error' && m.id === undefined) reject(new Error(m.message));
      else return;
      w.removeEventListener('message', on);
    };
    w.addEventListener('message', on);
    w.onerror = (e) => reject(new Error(e.message || 'a voice worker failed to start'));
  });
  w.postMessage(init);
  return { w, ready };
}

const KEEP_MIC_MS = 5 * 60 * 1000;

/** What to say while the browser asks for the microphone: when it is going to ask (not already allowed for good),
 *  how to have it remember, in the words of this browser's prompt. No page can make the choice for the user. */
async function micHint() {
  let state = 'prompt';
  try {
    state = (await navigator.permissions.query({ name: 'microphone' })).state;
  } catch {}
  if (state !== 'prompt') return 'Starting the microphone…';
  const ua = navigator.userAgent;
  const how = /Firefox\//.test(ua) ? 'tick “Remember this decision”'
    : /Safari\//.test(ua) && !/Chrome|Chromium|Android/.test(ua) ? 'allow it in Safari’s Settings for This Website'
    : 'choose “Allow while visiting the site”';
  return `Allow the microphone. To skip this next time, ${how}.`;
}

// What it says when voice mode opens, one at random: short, so the first question isn't kept waiting.
const GREETINGS = ["What's on your mind?", 'Hi! What can I help with?', 'Hey there. What would you like to talk about?',
  "I'm listening. What's up?", 'Go ahead, I\'m all ears.', 'What would you like to know?'];

const pick = (list, not) => {
  const some = list.filter((x) => x !== not);
  return some[Math.floor(Math.random() * some.length)];
};

/**
 * Voice mode. `hooks`: state(name, detail) as it changes ('loading', 'listening', 'hearing', 'thinking',
 * 'speaking'), caption(text) with the user's words as they are heard, saying(sentence) as each sentence of a reply
 * starts being said, prepare(text) with the words so far while the user talks, guess(text) to ask them ahead,
 * unguess() to drop what was asked ahead, commit(text) when the user has finished (asking it, or showing what was
 * asked ahead), retract() when they carry on with the question just asked, interrupt(said) when they talk over a
 * reply (with what had been said of it), error(message). levels() is how loud the microphone and the voice are now,
 * for the talk screen. The chat calls begin({ question, ahead }) when a reply starts, text(t) as it is written and
 * end(t) when it is done.
 */
export class Voice {
  constructor(server, hooks) {
    this.server = server.replace(/\/$/, '');
    this.hooks = hooks;
    this.on = false;
    this.workers = null;
    this.micLevel = 0;
    Object.assign(this, { turn: null, reply: null, lastAsk: null, turnSeq: 0, replySeq: 0, hearSeq: 0, hearing: new Map(), fillers: new Map(), lastFiller: null });
  }

  /** How loud the microphone (`input`) and the voice (`output`) are now, each 0 to 1. */
  levels() {
    return { input: this.on ? this.micLevel : 0, output: this.speaker?.level() ?? 0 };
  }

  /** What it is doing (`s`), with words for it and, for a download, how far it has got (0 to 1). */
  setState(s, detail = '', fraction = null) {
    if (s === this.state && detail === this.detail) return;
    this.state = s;
    this.detail = detail;
    this.hooks.state(s, detail, fraction);
  }

  // What it is doing, from what is going on: the user talking, the voice speaking, a reply coming, or nothing.
  updateState() {
    if (!this.on || !this.turns) return;
    const t = this.turn, r = this.reply;
    if (t && t.decided !== 'ignore') this.setState('hearing');
    else if (this.speaker?.audible() || r?.said.length) this.setState('speaking', 'Talk to interrupt');
    else if (r?.committed && !r.greeting) this.setState('thinking');
    else this.setState('listening', this.speakerName);
  }

  async start() {
    if (this.on) return;
    this.on = true;
    clearTimeout(this.release);
    try {
      // The microphone kept from the last time voice mode was on, if it still is, so the browser doesn't ask again.
      if (this.mic?.getAudioTracks().some((t) => t.readyState === 'live')) {
        this.mic.getAudioTracks().forEach((t) => (t.enabled = true));
      } else {
        this.setState('loading', await micHint());
        this.mic = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
        });
      }
    } catch (e) {
      this.on = false;
      this.setState('off');
      throw new Error(e.name === 'NotAllowedError' ? 'the microphone was not allowed' : `no microphone (${e.message})`);
    }
    try {
      await this.loadModels();
      if (!this.ctx) {
        this.ctx = new AudioContext();
        // The browser can suspend the audio on its own (the output device changing or failing, Safari's
        // interruptions by a call): with voice mode on, it is resumed, or the microphone would go deaf unseen. Once
        // a second as well, as a resume can be ignored, or undone.
        let tried = 0;
        const wake = () => {
          if (!this.on || this.ctx.state === 'running' || this.ctx.state === 'closed' || performance.now() - tried < 900) return;
          tried = performance.now();
          this.ctx.resume().catch(() => {});
        };
        this.ctx.onstatechange = wake;
        setInterval(wake, 1000);
      }
      await this.ctx.resume();
      this.speaker ??= await this.makeSpeaker();
      this.speakerName = await this.speaker.load();
      // The voice's older files, from before a release, go from the cache.
      if (!this.forgot) {
        this.forgot = true;
        const c = this.config, at = (p) => `${this.server}/${p}`;
        forget([c.stt_wasm, c.vad_wasm, ...(c.student ? [`${c.student}/voice.bin`, `${c.student}/lexicon.txt.gz`] : [])].map(at));
      }
      // The microphone last, once everything it feeds is ready.
      await this.ctx.audioWorklet.addModule(new URL('./mic-worklet.js', import.meta.url));
      this.turns = new Turns();
      // What the voice played over the last quarter second, for telling its echo from the user (EchoGate).
      this.gate = new EchoGate();
      this.played = [];
      this.turn = null;
      this.updateState();
      this.source = this.ctx.createMediaStreamSource(this.mic);
      this.node = new AudioWorkletNode(this.ctx, 'mic');
      this.node.port.onmessage = ({ data: frame }) => {
        this.micLevel = Math.min(1, rmsOf(frame) * 8);
        this.workers.vad.w.postMessage({ type: 'frame', frame }, [frame.buffer]);
      };
      // The worklet needs to be pulled by the output to run; it writes nothing.
      this.source.connect(this.node).connect(this.ctx.destination);
      this.greet();
      this.makeFillers();
    } catch (e) {
      this.stop();
      throw e;
    }
  }

  async loadModels() {
    if (this.workers) return this.workers.ready;
    const res = await fetch(`${this.server}/models/voice.json`, { cache: 'no-cache' });
    if (!res.ok) throw new Error(`no voice models on the server (${res.status})`);
    this.config = await res.json();
    if (!this.config.vad_wasm || !this.config.stt_wasm) throw new Error('the server has no speech recogniser for this page yet');
    this.setState('loading', 'Loading speech recognition…');
    // The detector and the recogniser share one worker and one instance of the voice's WebAssembly.
    const hear = startWorker(new Worker(new URL('./hear-worker.js', import.meta.url), { type: 'module' }), {
      type: 'init', vad: `${this.server}/${this.config.vad_wasm}`, stt: `${this.server}/${this.config.stt_wasm}`,
    });
    hear.w.addEventListener('message', ({ data: m }) => {
      if (m.type === 'chance') this.frame(m.chance, m.frame);
      else if (m.type === 'progress') this.setState('loading', m.fresh ? `Downloading speech recognition: ${(m.got / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB` : 'Loading speech recognition…', m.fresh && m.total ? m.got / m.total : null);
      else if (m.type === 'heard') this.heard(m);
      else if (m.type === 'error' && m.id !== undefined) {
        this.hooks.error(m.message);
        this.heard({ ...m, text: '' });
      }
    });
    this.workers = { vad: hear, stt: hear, ready: hear.ready };
    try {
      await this.workers.ready;
    } catch (e) {
      hear.w.terminate();
      this.workers = null;
      throw e;
    }
  }

  async makeSpeaker() {
    const asked = new URLSearchParams(location.search).get('voice');
    const changed = () => this.updateState();
    const progress = (w) => w.addEventListener('message', ({ data: m }) => {
      if (m.type === 'progress') this.setState('loading', m.fresh === false ? 'Loading the voice…' : `Downloading the voice: ${(m.got / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB`, m.fresh !== false && m.total ? m.got / m.total : null);
    });
    if (asked === 'kokoro') {
      const tts = startWorker(new Worker(new URL('./voice-worker.js', import.meta.url), { type: 'module' }), { type: 'init', role: 'tts', config: this.config, server: this.server });
      progress(tts.w);
      await tts.ready;
      return new WorkerSpeaker(tts.w, this.ctx, this.config.voice, `Kokoro (${this.config.voice})`, changed);
    }
    if (asked !== 'device' && this.config.student) {
      const tts = startWorker(new Worker(new URL('./student-voice-worker.js', import.meta.url), { type: 'module' }), { type: 'init', url: `${this.server}/${this.config.student}` });
      progress(tts.w);
      try {
        await tts.ready;
        return new WorkerSpeaker(tts.w, this.ctx, null, 'the student voice', changed);
      } catch (e) {
        // The device's voice instead, rather than none.
        tts.w.terminate();
        this.hooks.error(`${e.message}; using this device's voice`);
      }
    }
    return new DeviceSpeaker(changed);
  }

  stop() {
    this.on = false;
    this.cancel();
    this.turn = null;
    this.speaker?.release('user');
    this.speaker?.duck(false);
    this.source?.disconnect();
    this.node?.disconnect();
    this.source = this.node = null;
    // The microphone is muted but kept for a while, so opening voice mode again doesn't ask for it again (Safari and
    // Firefox ask each time it is taken anew); it is let go after KEEP_MIC_MS, or as soon as the page is hidden.
    this.mic?.getAudioTracks().forEach((t) => (t.enabled = false));
    clearTimeout(this.release);
    this.release = setTimeout(() => this.releaseMic(), KEEP_MIC_MS);
    if (!this.watching) {
      this.watching = true;
      document.addEventListener('visibilitychange', () => document.hidden && !this.on && this.releaseMic());
    }
    this.workers?.vad.w.postMessage({ type: 'reset' });
    this.turns?.reset();
    this.state = null;
    this.setState('off');
  }

  releaseMic() {
    clearTimeout(this.release);
    this.mic?.getTracks().forEach((t) => t.stop());
    this.mic = null;
  }

  // One frame's chance of speech, from the detector.
  frame(chance, audio) {
    if (!this.on || !this.turns) return;
    const sp = this.speaker, audible = !!sp?.audible();
    // While a voice the page plays itself is speaking (and just after, as its echo arrives late), only what is
    // louder than its echo can be the user. (The device's own voice goes through the system, whose echo
    // cancellation removes it.)
    if (sp?.rms) {
      const out = sp.rms();
      if (out > 1e-4 || this.played.length) this.played.push(out);
      if (this.played.length > 8) this.played.shift();
      const loudest = this.played.length ? Math.max(...this.played) : 0;
      if (loudest <= 1e-4) this.played = [];
      else if (!this.gate.push(rmsOf(audio), loudest, !this.turn)) chance = Math.min(chance, 0.1);
    }
    const e = this.turns.push(chance, audio, audible);
    if (e) return this.onTurn(e);
    // While a turn goes on, its words so far, every PARTIAL_EVERY: shown, and sent ahead to be got ready on.
    const t = this.turn, n = this.turns.frames.length;
    if (t && this.turns.talking && !this.turns.paused && (!t.over || t.decided === 'question') && n - t.readAt >= PARTIAL_EVERY && n < PARTIAL_MOST && !this.hearing.size) {
      t.readAt = n;
      this.hear(t, this.turns.audio(), 'partial');
    }
  }

  // Sends `audio` of turn `t` to the recogniser; `why`: 'partial' (while it goes on) or 'pause'.
  hear(t, audio, why) {
    const id = ++this.hearSeq;
    this.hearing.set(id, { t, why, resumes: t.resumes });
    if (why === 'pause') t.waiting = id;
    this.workers.stt.w.postMessage({ type: 'hear', id, turn: t.n, audio }, [audio.buffer]);
  }

  onTurn(e) {
    const t = this.turn;
    if (e.type === 'start') {
      const r = this.reply;
      const n = (this.turn = { n: ++this.turnSeq, over: false, merge: false, decided: null, resumes: 0, readAt: 0, text: null, waiting: null, ended: false });
      if (r?.greeting) this.cancel();
      else if (r && (r.committed || r.said.length)) {
        // Over a reply that is coming or being said: nothing new starts while they talk, and what plays fades down.
        n.over = true;
        n.merge = !!this.lastAsk && r.question === this.lastAsk.text && (r.firstAudioAt === null || performance.now() - r.firstAudioAt < MERGE_SAID);
        this.speaker.hold('user');
        this.speaker.duck(true);
      }
    } else if (!t) {
      return;
    } else if (e.type === 'resume') {
      t.resumes++;
      t.text = null;
      // "Yeah… actually, wait": a turn let go as listening noise is weighed again.
      if (t.decided === 'ignore' && this.reply) {
        t.decided = null;
        this.speaker.hold('user');
        this.speaker.duck(true);
      }
      this.dropAhead();
    } else if (e.type === 'long') {
      if (t.over && !t.decided) this.takeOver(t);
    } else if (e.type === 'pause') {
      if (t.decided !== 'ignore') this.hear(t, e.audio, 'pause');
    } else if (e.type === 'drop') {
      this.turn = null;
      this.userDone();
    } else if (e.type === 'end') {
      t.ended = true;
      if (t.decided === 'ignore') {
        this.turn = null;
        this.userDone();
      } else if (t.waiting === null) {
        // The words of the pause are in (or there was none, a turn cut at its longest): commit, or read it first.
        if (t.text !== null) this.commit(t);
        else this.hear(t, e.audio, 'pause');
      }
      // Else heard() commits once the words come.
    }
    this.updateState();
  }

  // The user's words, from the recogniser.
  heard({ id, text }) {
    const q = this.hearing.get(id);
    this.hearing.delete(id);
    if (!this.on || !q || q.t !== this.turn) return;
    const t = q.t;
    if (q.why === 'partial') {
      if (/\p{L}{2,}/u.test(text)) {
        const words = join(t.before, text);
        this.hooks.caption?.(words);
        if (!t.over || t.decided === 'question') this.hooks.prepare?.(words);
      }
      return;
    }
    if (t.waiting === id) t.waiting = null;
    // They carried on since this pause: its words are already out of date.
    if (q.resumes !== t.resumes) return;
    if (t.over && !t.decided) {
      // Said over the reply: listening noises let it carry on, "stop" stops it, anything else is the next question.
      if (backchannel(text)) return this.ignore(t);
      if (stopWord(text)) {
        this.takeOver(t, false);
        return this.ignore(t);
      }
      this.takeOver(t);
    }
    if (t.decided === 'ignore') return;
    t.text = join(t.before, text);
    if (/\p{L}{2,}/u.test(t.text)) this.hooks.caption?.(t.text);
    if (t.ended) return this.commit(t);
    this.turns.wait(waitFor(t.text));
    // Sounds finished: asked ahead, so its reply is ready (or nearly) when the quiet has lasted long enough.
    if (finished(t.text)) this.hooks.guess?.(t.text);
    this.updateState();
  }

  /** Turn `t`, said over the reply, is for real: the reply stops (the conversation keeps what was said of it), or,
   *  just after the question was asked, the question is taken back to be asked again with this added (`merge`).
   *  `ask` false: it only asked the reply to stop. */
  takeOver(t, ask = true) {
    t.decided = ask ? 'question' : 'ignore';
    const r = this.reply;
    if (!r) return;
    if (r.greeting) return this.cancel();
    if (t.merge && ask) {
      t.before = this.lastAsk.text;
      this.lastAsk = null;
      this.cancel();
      this.hooks.retract?.();
      return;
    }
    const said = this.said;
    this.cancel();
    this.hooks.interrupt(said);
  }

  // Turn `t` was only listening ("mm-hmm") or noise: the reply carries on.
  ignore(t) {
    t.decided = 'ignore';
    if (t.ended) this.turn = null;
    this.userDone();
  }

  // The user has stopped talking: the voice comes back up, and what was held starts.
  userDone() {
    this.speaker?.duck(false);
    this.speaker?.release('user');
    this.updateState();
  }

  // The user has finished turn `t`: its words are asked (or what was asked ahead with them is shown and said).
  commit(t) {
    this.turn = null;
    this.userDone();
    const text = t.text;
    // Silence or a noise transcribed as nothing, or as a lone "you" or "." (as small speech models do).
    if (!text || !/\p{L}{2,}/u.test(text)) return this.updateState();
    this.lastAsk = { text, at: performance.now() };
    this.hooks.commit(text);
    const r = this.reply;
    if (r?.ahead && !r.committed && r.question !== text) this.cancel();
    else if (r && r.question === text) {
      r.committed = true;
      this.speaker.release('ahead');
      this.fill(r, text);
    }
    this.updateState();
  }

  /** A reply asked ahead of a pause that the user has now carried on from: dropped. */
  dropAhead() {
    const r = this.reply;
    if (!r?.ahead || r.committed) return;
    this.cancel();
    this.hooks.unguess?.();
  }

  // The thinking sounds, made once voice mode is on (the student voice; the device's voice says them as text).
  makeFillers() {
    if (!this.speaker.make) return;
    for (const f of new Set(Object.values(FILLERS).flat())) {
      if (this.fillers.has(f)) continue;
      this.speaker.make(f, { speed: fillerSpeed(f) }).then((a) => a && this.fillers.set(f, a));
    }
  }

  // If reply `r` has nothing to say a moment after the question, a "Hmm," (and a "Let me see." if it goes on).
  fill(r, text) {
    clearTimeout(this.fillTimer);
    let n = 0;
    const later = (wait) => (this.fillTimer = setTimeout(() => {
      if (this.reply !== r || r.said.length || this.turn || this.speaker.busy()) return;
      const f = pick(n ? FILLERS.again : /\?["'”’)]*$/.test(text.trim()) ? FILLERS.question : FILLERS.statement, this.lastFiller);
      this.lastFiller = f;
      const audio = this.fillers.get(f);
      if (this.speaker.play && audio) this.speaker.play(audio, () => this.updateState());
      else if (!this.speaker.play) this.speaker.say(f, () => this.updateState());
      else this.makeFillers();
      if (++n < 2) later(FILLER_AGAIN);
    }, wait));
    later(FILLER_AFTER);
  }

  /** Says a greeting, as a reply of its own that the conversation doesn't keep: talking over it or tapping the
   *  duck stops it without touching the chat, and a question asked meanwhile replaces it. */
  greet() {
    const r = (this.reply = { id: ++this.replySeq, greeting: true, question: null, committed: true, said: [], pending: 0, done: true, firstAudioAt: null });
    this.queue([pick(GREETINGS)]);
    this.finish(r);
  }

  /** A reply starts being written: to `question`, asked `ahead` of the user being known to have finished (held back
   *  until commit) or not. */
  begin({ question = null, ahead = false } = {}) {
    this.cancel();
    this.reply = { id: ++this.replySeq, question, ahead, committed: !ahead, sentences: new Sentences({ early: true }), said: [], pending: 0, done: false, firstAudioAt: null };
    if (ahead) this.speaker?.hold('ahead');
    this.updateState();
  }

  /** The reply so far; answers how many sentences of it are complete. */
  text(t) {
    const r = this.reply;
    if (!r || r.done) return 0;
    const s = r.sentences.take(t);
    r.count = r.sentences.ended;
    // Where in the reply the third sentence ended, for a reply stopped there.
    if (r.count >= 3 && r.stopAt === undefined) r.stopAt = r.sentences.at;
    this.queue(s);
    return r.count;
  }

  /** Where the reply's third sentence ended, if it has. */
  get stopAt() {
    return this.reply?.stopAt;
  }

  /** The whole reply. */
  end(t) {
    const r = this.reply;
    if (!r || r.done) return;
    this.queue(r.sentences.take(t, true));
    r.done = true;
    this.finish(r);
  }

  queue(sentences) {
    const r = this.reply;
    if (!this.speaker) return;
    for (const s of sentences) {
      r.pending++;
      const started = () => {
        if (this.reply !== r) return;
        r.said.push(s);
        r.firstAudioAt ??= performance.now();
        this.hooks.saying?.(s);
        this.updateState();
      };
      this.speaker.say(s, started, { kind: /,$/.test(s) ? 'piece' : 'sentence' }).then(() => {
        r.pending--;
        this.finish(r);
      });
    }
  }

  // Back to listening once the reply is written and every sentence has been said.
  finish(r) {
    if (r !== this.reply || !r.done || r.pending) return;
    this.reply = null;
    this.updateState();
  }

  /** What has been said of the reply (the sentences that started), or null if nothing is being said. */
  get said() {
    return this.reply && !this.reply.greeting ? this.reply.said.join(' ') : null;
  }

  /** Stops the reply being said, as talking over it would, and listens again. */
  interrupt() {
    const r = this.reply;
    if (!r) return;
    const said = this.said;
    this.cancel();
    if (!r.greeting) this.hooks.interrupt(said);
  }

  /** Stops speaking now. */
  cancel() {
    clearTimeout(this.fillTimer);
    this.speaker?.cancel();
    this.speaker?.release('ahead');
    this.reply = null;
    this.updateState();
  }
}
