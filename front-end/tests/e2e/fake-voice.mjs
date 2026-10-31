// Voice mode in the tests (chat.spec.mjs), with no models and no microphone: stand-ins for vad-worker.js and
// voice-worker.js, the microphone (a quiet tone) and the device's voice (speechSynthesis, recording what it says),
// or with `student`, for student-voice-worker.js (quiet audio as long as `speakMs`; what it says recorded the same way).
// The fake detector's chances come from a script the test sends over the BroadcastChannel 'fake-voice'
// ({ chances: [...] }, one a frame, then quiet); the fake speech recogniser answers each turn with the next of
// the questions sent the same way ({ heard: [...] }).
import { ISOLATED } from './helpers.mjs';

const VAD = `
let script = [];
new BroadcastChannel('fake-voice').onmessage = ({ data }) => { if (data.chances) script.push(...data.chances); };
self.onmessage = ({ data: m }) => {
  if (m.type === 'init') self.postMessage({ type: 'ready' });
  else if (m.type === 'frame') self.postMessage({ type: 'chance', chance: script.length ? script.shift() : 0.01, frame: m.frame }, [m.frame.buffer]);
};`;

const STT = `
let heard = [];
new BroadcastChannel('fake-voice').onmessage = ({ data }) => { if (data.heard) heard.push(...data.heard); };
self.onmessage = ({ data: m }) => {
  if (m.type === 'init') self.postMessage({ type: 'ready', role: m.role });
  else if (m.type === 'hear') setTimeout(() => self.postMessage({ type: 'heard', id: m.id, text: heard.shift() ?? '', ms: 50 }), 50);
};`;

const STUDENT = (speakMs) => `
const said = new BroadcastChannel('fake-voice-said');
self.onmessage = ({ data: m }) => {
  if (m.type === 'init') self.postMessage({ type: 'ready' });
  else if (m.type === 'say') {
    said.postMessage(m.text);
    const audio = new Float32Array(Math.round(24 * ${speakMs}));
    self.postMessage({ type: 'said', id: m.id, seq: m.seq, audio, ms: 5 }, [audio.buffer]);
  }
};`;

/** The chat page's voice mode with the stand-ins; each sentence takes `speakMs` to say. */
export async function fakeVoice(page, { speakMs = 400, mic = true, student = false } = {}) {
  await page.route(/\/vad-worker[-.\w]*\.js$/, (r) => r.fulfill({ contentType: 'text/javascript', headers: ISOLATED, body: VAD }));
  await page.route(/\/(voice|stt)-worker[-.\w]*\.js$/, (r) => r.fulfill({ contentType: 'text/javascript', headers: ISOLATED, body: STT }));
  await page.route(/\/student-voice-worker[-.\w]*\.js$/, (r) => r.fulfill({ contentType: 'text/javascript', headers: ISOLATED, body: STUDENT(speakMs) }));
  const config = { tts: 'models/tts', stt_wasm: 'models/stt.bin', vad_wasm: 'models/vad.bin', voice: 'af_heart', ...(student ? { student: 'models/student' } : {}) };
  await page.route(/\/models\/voice\.json$/, (r) => r.fulfill({ contentType: 'application/json', headers: ISOLATED, body: JSON.stringify(config) }));
  await page.addInitScript(({ speakMs, mic }) => {
    window.__spoken = [];
    // When the page's own audio starts playing a sentence (the student voice), for tests of what is heard.
    window.__played = [];
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...a) {
      window.__played.push(performance.now());
      return start.apply(this, a);
    };
    new BroadcastChannel('fake-voice-said').onmessage = ({ data }) => window.__spoken.push(data);
    window.__askedMic = 0;
    navigator.mediaDevices.getUserMedia = async () => {
      window.__askedMic++;
      if (!mic) throw Object.assign(new Error('denied'), { name: 'NotAllowedError' });
      const ctx = new AudioContext();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      gain.gain.value = 0.01;
      const out = ctx.createMediaStreamDestination();
      osc.connect(gain).connect(out);
      osc.start();
      return out.stream;
    };
    const queue = [];
    let timer = null;
    const next = () => {
      const u = queue[0];
      if (!u) return (timer = null);
      window.__spoken.push(u.text);
      u.onstart?.();
      timer = setTimeout(() => {
        queue.shift();
        u.onend?.();
        next();
      }, speakMs);
    };
    const synth = {
      getVoices: () => [{ name: 'Test voice', lang: 'en-US', localService: true, default: true }],
      speak(u) {
        queue.push(u);
        if (!timer) next();
      },
      cancel() {
        clearTimeout(timer);
        timer = null;
        for (const u of queue.splice(0)) u.onend?.();
      },
    };
    Object.defineProperty(window, 'speechSynthesis', { value: synth, configurable: true });
    window.SpeechSynthesisUtterance = class { constructor(text) { this.text = text; } };
  }, { speakMs, mic });
}

/** Sends the fake detector a turn: quiet, `frames` of speech, then enough quiet to end it. */
export async function speak(page, frames = 20) {
  await page.evaluate((frames) => new BroadcastChannel('fake-voice').postMessage({ chances: [...Array(5).fill(0.01), ...Array(frames).fill(0.95), ...Array(30).fill(0.01)] }), frames);
}

/** The questions the fake recogniser hears, in order. */
export async function willHear(page, ...questions) {
  await page.evaluate((heard) => new BroadcastChannel('fake-voice').postMessage({ heard }), questions);
}

/** Opens voice mode and waits for its greeting to be said, then forgets it (and anything played), so a test sees only
 *  what comes after. Answers the greeting. */
export async function startTalk(page) {
  await page.locator('#talk').click();
  await page.waitForFunction(() => window.__spoken.length >= 1);
  await page.locator('#voice-state').filter({ hasText: /^Listening$/ }).waitFor();
  return page.evaluate(() => {
    const g = window.__spoken[0];
    window.__spoken = [];
    window.__played = [];
    return g;
  });
}
