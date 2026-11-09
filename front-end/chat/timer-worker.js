// Waits for the chat's timers (timers.js) off the page's thread: a page's own timeouts in a tab left in the background
// fire at most once a minute (Chrome's intensive throttling), a dedicated worker's on time. In: { set: id, at } and
// { clear: id }; out: { ring: id } when its time comes.
const waiting = new Map();
self.onmessage = ({ data: m }) => {
  if (m.clear != null) {
    clearTimeout(waiting.get(m.clear));
    waiting.delete(m.clear);
  }
  if (m.set != null) {
    clearTimeout(waiting.get(m.set));
    // Long waits in steps, so a computer that slept rings when it wakes rather than a whole wait late.
    const wait = () => {
      const left = m.at - Date.now();
      if (left <= 0) {
        waiting.delete(m.set);
        self.postMessage({ ring: m.set });
      } else waiting.set(m.set, setTimeout(wait, Math.min(left, 30e3)));
    };
    wait();
  }
};
