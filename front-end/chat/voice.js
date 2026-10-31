// Voice mode for the chat (chat-app.js): talk, hear the reply, talk over it to interrupt. All on the device: the
// microphone's sound goes to a voice detector (vad-worker.js, Silero) whose chances drive the turn-taking
// (voice-turns.js); a finished turn goes to speech to text (voice-worker.js, Moonshine) and its words to the chat.
// The reply is said a sentence at a time as it is written (speech-text.js), by a speaker: the student voice
// (student-voice-worker.js: distilled from Kokoro, 14 MB, many times faster than real time) where the server has it,
// else the device's own voices (speechSynthesis, on-device ones only; ?voice=device), or Kokoro itself
// (voice-worker.js, ?voice=kokoro), which is too slow on most CPUs. While the reply is being written or said, the detector listens for an interruption, which
// stops both at once; `said` is then what was actually spoken, for the conversation to keep.
import { Sentences } from './speech-text.js';
import { EchoGate, Turns } from './voice-turns.js';

const rmsOf = (a) => {
  let sum = 0;
  for (const v of a) sum += v * v;
  return Math.sqrt(sum / a.length);
};

/** The device's own voices: instant and nothing to download, but robotic on some systems. Only voices that run on
 *  the device are used (Chrome's "Google" voices send the text away). */
class DeviceSpeaker {
  constructor() {
    this.voice = null;
    this.speaking = false;
  }

  /** How loud it is now, 0 to 1. Its sound can't be read, so a made-up wobble while it speaks. */
  level() {
    if (!this.speaking) return 0;
    const t = performance.now() / 1000;
    return 0.35 + 0.25 * Math.sin(t * 17) * Math.sin(t * 5.3);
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
    return new Promise((resolve) => {
      const u = new SpeechSynthesisUtterance(text);
      u.voice = this.voice;
      u.lang = this.voice.lang;
      u.onstart = () => {
        this.speaking = true;
        started();
      };
      u.onend = u.onerror = () => {
        this.speaking = false;
        resolve();
      };
      speechSynthesis.speak(u);
    });
  }

  cancel() {
    this.speaking = false;
    speechSynthesis.cancel();
  }
}

/** A voice in a worker (the student voice, or Kokoro-82M in voice-worker.js), played through the page's audio.
 *  Sentences are made in order while earlier ones play. */
class WorkerSpeaker {
  constructor(worker, ctx, voice, name) {
    // `epoch` counts cancels: a sentence made before one, waiting for the one before it to end, isn't played.
    Object.assign(this, { worker, ctx, voice, name, seq: 0, end: 0, epoch: 0, playing: new Set(), waiting: new Map() });
    // Everything it plays goes through this, so the talk screen can follow how loud it is.
    this.analyser = Object.assign(ctx.createAnalyser(), { fftSize: 1024 });
    this.analyser.connect(ctx.destination);
    this.samples = new Float32Array(this.analyser.fftSize);
    worker.addEventListener('message', ({ data: m }) => {
      if (m.type === 'said') this.waiting.get(m.seq)?.(m.audio);
    });
  }

  async load() {
    return this.name;
  }

  say(text, started) {
    const seq = this.seq++, epoch = this.epoch;
    const made = new Promise((r) => this.waiting.set(seq, r));
    this.worker.postMessage({ type: 'say', id: seq, seq, text, voice: this.voice });
    // Played in order: each starts when the one before has ended.
    const prev = this.last ?? Promise.resolve();
    this.last = (async () => {
      const audio = await made;
      this.waiting.delete(seq);
      await prev;
      if (!audio || epoch !== this.epoch) return;
      const buf = this.ctx.createBuffer(1, audio.length, 24000);
      buf.copyToChannel(audio, 0);
      const src = this.ctx.createBufferSource();
      src.buffer = buf;
      src.connect(this.analyser);
      this.playing.add(src);
      started();
      src.start();
      await new Promise((r) => (src.onended = r));
      this.playing.delete(src);
    })();
    return this.last;
  }

  /** The RMS of what it is playing now. */
  rms() {
    if (!this.playing.size) return 0;
    this.analyser.getFloatTimeDomainData(this.samples);
    return rmsOf(this.samples);
  }

  /** How loud it is now, 0 to 1. */
  level() {
    return Math.min(1, this.rms() * 6);
  }

  cancel() {
    this.epoch++;
    this.worker.postMessage({ type: 'cancel' });
    for (const r of this.waiting.values()) r(null);
    this.waiting.clear();
    for (const s of this.playing) s.stop();
    this.playing.clear();
    this.last = null;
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

/**
 * Voice mode. `hooks`: state(name, detail) as it changes ('loading', 'listening', 'hearing', 'thinking',
 * 'speaking'), heard(text) for each turn's words, saying(sentence) as each sentence of a reply starts being said,
 * interrupt(said) when the user talks over a reply (with what had been said of it), error(message). levels() is
 * how loud the microphone and the voice are now, for the talk screen.
 * The chat calls begin() when a reply starts, text(t) as it is written and end(t) when it is done.
 */
export class Voice {
  constructor(server, hooks) {
    this.server = server.replace(/\/$/, '');
    this.hooks = hooks;
    this.on = false;
    this.workers = null;
    this.micLevel = 0;
  }

  /** How loud the microphone (`input`) and the voice (`output`) are now, each 0 to 1. */
  levels() {
    return { input: this.on ? this.micLevel : 0, output: this.speaker?.level() ?? 0 };
  }

  setState(s, detail = '') {
    this.state = s;
    this.hooks.state(s, detail);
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
      this.ctx ??= new AudioContext();
      await this.ctx.resume();
      this.speaker ??= await this.makeSpeaker();
      const name = await this.speaker.load();
      // The microphone last, once everything it feeds is ready.
      await this.ctx.audioWorklet.addModule(new URL('./mic-worklet.js', import.meta.url));
      this.turns = new Turns();
      // What the voice played over the last quarter second, for telling its echo from the user (EchoGate).
      this.gate = new EchoGate();
      this.played = [];
      this.setState('listening', name);
      this.source = this.ctx.createMediaStreamSource(this.mic);
      this.node = new AudioWorkletNode(this.ctx, 'mic');
      this.node.port.onmessage = ({ data: frame }) => {
        this.micLevel = Math.min(1, rmsOf(frame) * 8);
        this.workers.vad.w.postMessage({ type: 'frame', frame }, [frame.buffer]);
      };
      // The worklet needs to be pulled by the output to run; it writes nothing.
      this.source.connect(this.node).connect(this.ctx.destination);
      this.greet();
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
    const vad = startWorker(new Worker(new URL('./vad-worker.js', import.meta.url), { type: 'module' }), { type: 'init', url: `${this.server}/${this.config.vad_wasm}` });
    const stt = startWorker(new Worker(new URL('./stt-worker.js', import.meta.url), { type: 'module' }), { type: 'init', url: `${this.server}/${this.config.stt_wasm}` });
    stt.w.addEventListener('message', ({ data: m }) => {
      if (m.type === 'progress') this.setState('loading', `Downloading speech recognition: ${(m.got / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB`);
      else if (m.type === 'heard') this.heard(m.text);
      else if (m.type === 'error' && m.id !== undefined) this.hooks.error(m.message);
    });
    vad.w.addEventListener('message', ({ data: m }) => {
      if (m.type === 'chance') this.frame(m.chance, m.frame);
    });
    this.workers = { vad, stt, ready: Promise.all([vad.ready, stt.ready]) };
    try {
      await this.workers.ready;
    } catch (e) {
      vad.w.terminate();
      stt.w.terminate();
      this.workers = null;
      throw e;
    }
  }

  async makeSpeaker() {
    const asked = new URLSearchParams(location.search).get('voice');
    const progress = (w) => w.addEventListener('message', ({ data: m }) => {
      if (m.type === 'progress') this.setState('loading', `Downloading the voice: ${(m.got / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB`);
    });
    if (asked === 'kokoro') {
      const tts = startWorker(new Worker(new URL('./voice-worker.js', import.meta.url), { type: 'module' }), { type: 'init', role: 'tts', config: this.config, server: this.server });
      progress(tts.w);
      await tts.ready;
      return new WorkerSpeaker(tts.w, this.ctx, this.config.voice, `Kokoro (${this.config.voice})`);
    }
    if (asked !== 'device' && this.config.student) {
      const tts = startWorker(new Worker(new URL('./student-voice-worker.js', import.meta.url), { type: 'module' }), { type: 'init', url: `${this.server}/${this.config.student}` });
      progress(tts.w);
      try {
        await tts.ready;
        return new WorkerSpeaker(tts.w, this.ctx, null, 'the student voice');
      } catch (e) {
        // The device's voice instead, rather than none.
        tts.w.terminate();
        this.hooks.error(`${e.message}; using this device's voice`);
      }
    }
    return new DeviceSpeaker();
  }

  stop() {
    this.on = false;
    this.cancel();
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
    const busy = this.state === 'thinking' || this.state === 'speaking';
    // While a voice the page plays itself is speaking, only what is louder than its echo can be the user. (The
    // device's own voice goes through the system, whose echo cancellation removes it.)
    if (busy && this.speaker?.rms) {
      this.played.push(this.speaker.rms());
      if (this.played.length > 8) this.played.shift();
      if (!this.gate.push(rmsOf(audio), Math.max(...this.played))) chance = Math.min(chance, 0.1);
    } else this.played = [];
    const e = this.turns.push(chance, audio, busy);
    if (!e) return;
    if (e.type === 'interrupt') {
      const said = this.said, greeting = this.reply?.greeting;
      this.cancel();
      if (!greeting) this.hooks.interrupt(said);
      this.setState('hearing');
    } else if (e.type === 'start') this.setState('hearing');
    else if (e.type === 'drop') this.setState(this.reply ? 'speaking' : 'listening');
    else if (e.type === 'end') {
      this.setState('thinking', 'Working out what you said…');
      this.workers.stt.w.postMessage({ type: 'hear', id: 0, audio: e.audio }, [e.audio.buffer]);
    }
  }

  heard(text) {
    if (!this.on) return;
    // Silence or a noise transcribed as nothing, or as a lone "you" or "." (as small speech models do).
    if (!/\p{L}{2,}/u.test(text)) {
      this.setState('listening');
      return;
    }
    this.hooks.heard(text);
  }

  /** Says a greeting, as a reply of its own that the conversation doesn't keep: talking over it or tapping the
   *  duck stops it without touching the chat, and a question asked meanwhile replaces it. */
  greet() {
    const r = (this.reply = { sentences: null, said: [], pending: 0, done: true, greeting: true });
    this.queue([GREETINGS[Math.floor(Math.random() * GREETINGS.length)]]);
    this.finish(r);
  }

  /** A reply starts being written. */
  begin() {
    this.cancel();
    this.reply = { sentences: new Sentences({ early: true }), said: [], pending: 0, done: false };
    if (this.on) this.setState('thinking');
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
    for (const s of sentences) {
      r.pending++;
      this.speaker
        .say(s, () => {
          if (this.reply !== r) return;
          r.said.push(s);
          this.hooks.saying?.(s);
          if (this.on && this.state !== 'hearing') this.setState('speaking', 'Talk to interrupt');
        })
        .then(() => {
          r.pending--;
          this.finish(r);
        });
    }
  }

  // Back to listening once the reply is written and every sentence has been said.
  finish(r) {
    if (r !== this.reply || !r.done || r.pending) return;
    this.reply = null;
    if (this.on && this.state !== 'hearing') this.setState('listening');
  }

  /** What has been said of the reply (the sentences that started), or null if nothing is being said. */
  get said() {
    return this.reply ? this.reply.said.join(' ') : null;
  }

  /** Stops the reply being said, as talking over it would, and listens again. */
  interrupt() {
    if (!this.reply && this.state !== 'speaking') return;
    const said = this.said, greeting = this.reply?.greeting;
    this.cancel();
    if (!greeting) this.hooks.interrupt(said);
    if (this.on) this.setState('listening');
  }

  /** Stops speaking now. */
  cancel() {
    this.speaker?.cancel();
    this.reply = null;
  }
}
