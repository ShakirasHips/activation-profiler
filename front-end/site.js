// What every page shares beyond site.css: the service worker (sw.js, which keeps the site's files so the chat works
// offline and can be installed as an app), the theme button at the end of the top bar, and fetching a linked page
// ahead of a click. The theme goes auto (the device's setting) → light → dark, and the choice is kept in this
// browser; each page's <head> applies a kept choice before it draws, so there is no flash of the other theme.
const KEY = 'theme';
const ORDER = ['auto', 'light', 'dark'];

function get() {
  try {
    const t = localStorage.getItem(KEY);
    return ORDER.includes(t) ? t : 'auto';
  } catch {
    return 'auto';
  }
}

function apply(t) {
  if (t === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = t;
  try {
    if (t === 'auto') localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, t);
  } catch {}
}

const bar = document.querySelector('.topnav div');
if (bar) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'theme';
  const show = (t) => {
    b.innerHTML = `<span class="k">theme: </span>${t}`;
    b.title = t === 'auto' ? "Following your device's setting" : `Always ${t}`;
  };
  show(get());
  b.onclick = () => {
    const t = ORDER[(ORDER.indexOf(get()) + 1) % ORDER.length];
    apply(t);
    show(t);
  };
  bar.append(b);
}

// A page of the site that a link points to is fetched as the pointer rests on the link (or it is pressed), so it is
// there when clicked (browsers with speculation rules; elsewhere links work as ever).
if (HTMLScriptElement.supports?.('speculationrules')) {
  const rules = document.createElement('script');
  rules.type = 'speculationrules';
  rules.textContent = JSON.stringify({ prefetch: [{ where: { href_matches: '/*' }, eagerness: 'moderate' }] });
  document.head.append(rules);
}

// Where the browser allows it (https, or this computer); a browser that refuses (a private window, tests) just goes on.
if ('serviceWorker' in navigator) {
  addEventListener('load', () => navigator.serviceWorker.register('/sw.js').catch(() => {}));
}
