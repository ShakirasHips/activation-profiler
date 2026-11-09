// The chat's timers (tools.js's timer, 2026-11-09): what the model sets, kept by the page. Each is a chip above the
// question box with what it is for, the time left and a button to cancel it; kept in this browser (localStorage
// `chat-timers`), so a reload keeps it; and when its time comes it rings: a few beeps, the tab's title, a vibration
// on a phone, and a notification where the browser was allowed to show them (the chip's Notify asks). A dedicated
// worker waits for them (timer-worker.js), since a tab in the background runs its own timeouts once a minute.
const KEY = 'chat-timers';
// Timers that ended while the page was closed ring when it opens, if they ended within this long.
const LATE = 60 * 60e3;

const pad = (n) => String(n).padStart(2, '0');
/** Time left as a clock: 1:05:09, 9:58, 0:07. */
export function left(ms) {
  const s = Math.max(0, Math.ceil(ms / 1000)), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h}:${pad(m)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
}

export class Timers {
  /** `el`: the chips' container. */
  constructor(el, { storage = globalThis.localStorage, now = () => Date.now(), worker = null } = {}) {
    this.el = el;
    this.storage = storage;
    this.now = now;
    this.list = [];
    this.title = document.title;
    try {
      this.waiter = worker ?? new Worker(new URL('./timer-worker.js', import.meta.url), { type: 'module' });
      this.waiter.onmessage = ({ data }) => data.ring != null && this.ring(data.ring);
    } catch {
      this.waiter = null;
    }
    let kept = [];
    try {
      kept = JSON.parse(storage?.getItem(KEY) ?? '[]');
    } catch {}
    for (const t of Array.isArray(kept) ? kept : []) if (t?.end > this.now() - LATE) this.add(t, { keep: false });
    this.save();
  }

  /** Starts a timer ({ label, end }, from the tool's call); one set again for the same question (`turn`, a Retry)
   *  takes the place of the one before. */
  add({ label, end, turn = null, id = null }, { keep = true } = {}) {
    if (turn != null) for (const t of this.list.filter((x) => x.turn === turn)) this.cancel(t.id, false);
    const t = { id: id ?? `${end}-${Math.random().toString(36).slice(2, 8)}`, label: String(label || 'Timer').slice(0, 60), end, turn, rung: false };
    t.chip = this.chip(t);
    this.list.push(t);
    this.el.append(t.chip);
    this.el.hidden = false;
    this.waiter?.postMessage({ set: t.id, at: end });
    // Without the worker, the page waits itself (late in a tab in the background).
    if (!this.waiter) t.timeout = setTimeout(() => this.ring(t.id), Math.max(0, end - this.now()));
    this.tick();
    if (keep) this.save();
    return t;
  }

  chip(t) {
    const chip = document.createElement('div'), what = document.createElement('span'), time = document.createElement('span');
    chip.className = 'timer';
    chip.setAttribute('role', 'timer');
    what.className = 'what';
    what.textContent = t.label;
    time.className = 'left';
    const cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.className = 'cancel';
    cancel.textContent = '×';
    cancel.title = `Cancel the timer for ${t.label}`;
    cancel.setAttribute('aria-label', cancel.title);
    cancel.onclick = () => this.cancel(t.id);
    chip.append(what, time);
    // Notifications, where the browser hasn't been asked yet: asked on a tap (a browser asks only after one).
    if (globalThis.Notification?.permission === 'default') {
      const ask = document.createElement('button');
      ask.type = 'button';
      ask.className = 'notify';
      ask.textContent = 'Notify';
      ask.title = 'Show a notification when a timer rings, even in another tab';
      ask.onclick = async () => {
        try {
          await Notification.requestPermission();
        } catch {}
        for (const x of this.el.querySelectorAll('.notify')) x.remove();
      };
      chip.append(ask);
    }
    chip.append(cancel);
    t.time = time;
    return chip;
  }

  cancel(id, keep = true) {
    const t = this.list.find((x) => x.id === id);
    if (!t) return;
    this.waiter?.postMessage({ clear: id });
    clearTimeout(t.timeout);
    clearInterval(t.beeping);
    t.chip.remove();
    this.list = this.list.filter((x) => x !== t);
    if (!this.list.length) this.el.hidden = true;
    if (!this.list.some((x) => x.rung)) document.title = this.title;
    if (keep) this.save();
  }

  // The time left on each chip, once a second while any is counting.
  tick() {
    for (const t of this.list) if (!t.rung) t.time.textContent = left(t.end - this.now());
    clearTimeout(this.ticking);
    if (this.list.some((t) => !t.rung)) this.ticking = setTimeout(() => this.tick(), 1000 - (this.now() % 1000) + 5);
  }

  ring(id) {
    const t = this.list.find((x) => x.id === id);
    if (!t || t.rung) return;
    t.rung = true;
    t.chip.classList.add('ringing');
    t.time.textContent = 'done';
    const cancel = t.chip.querySelector('.cancel');
    cancel.textContent = 'OK';
    cancel.title = `Stop the timer for ${t.label}`;
    cancel.setAttribute('aria-label', cancel.title);
    document.title = `Timer: ${t.label} - ${this.title}`;
    try {
      navigator.vibrate?.([300, 150, 300, 150, 300]);
    } catch {}
    try {
      if (globalThis.Notification?.permission === 'granted') new Notification('Timer done', { body: t.label, tag: t.id });
    } catch {}
    // Beeps every two seconds for a minute, or until it is stopped.
    let n = 0;
    this.beep();
    t.beeping = setInterval(() => (++n >= 30 ? clearInterval(t.beeping) : this.beep()), 2000);
    this.save();
  }

  beep() {
    try {
      this.audio ??= new AudioContext();
      const a = this.audio;
      a.resume?.();
      for (let k = 0; k < 3; k++) {
        const o = a.createOscillator(), g = a.createGain(), at = a.currentTime + k * 0.22;
        o.frequency.value = 880;
        g.gain.setValueAtTime(0.0001, at);
        g.gain.exponentialRampToValueAtTime(0.25, at + 0.02);
        g.gain.exponentialRampToValueAtTime(0.0001, at + 0.16);
        o.connect(g).connect(a.destination);
        o.start(at);
        o.stop(at + 0.18);
      }
    } catch {}
  }

  save() {
    try {
      // Those that rang are done with: a reload doesn't ring them again.
      this.storage?.setItem(KEY, JSON.stringify(this.list.filter((t) => !t.rung).map(({ id, label, end, turn }) => ({ id, label, end, turn }))));
    } catch {}
  }
}
