// The code page's workings without the page (code-view.js has the page): which of a reply's code blocks are HTML,
// CSS or JavaScript and which go together, how the chat hands them to the code page, the one page they make, and
// the colours of the editor's text. No DOM, so the unit tests run it in Node.

const KINDS = { html: 'html', htm: 'html', xhtml: 'html', svg: 'html', css: 'css', js: 'js', javascript: 'js', mjs: 'js' };

/** What a code block is: 'html', 'css' or 'js' by its fence's language (```html), or, with none, HTML if it
 *  starts with a tag and closes one; null for anything else (Python, a shell command, an untagged snippet). */
export function kindOf(lang, code) {
  const l = (lang ?? '').trim().toLowerCase();
  if (l) return KINDS[l] ?? null;
  return /^\s*<(!doctype\b|[a-z][\w-]*[\s>/])/i.test(code) && /<\/[a-z][\w-]*\s*>|\/>/i.test(code) ? 'html' : null;
}

const join = (blocks) => {
  const parts = { html: [], css: [], js: [] };
  for (const b of blocks) parts[b.kind].push(b.code.replace(/\s+$/, ''));
  return { html: parts.html.join('\n\n'), css: parts.css.join('\n\n'), js: parts.js.join('\n\n') };
};

/** A reply's fenced code blocks ({ lang, code }), read as the chat's md.js reads them: a block still being written
 *  (no closing fence yet) is the last, with `open` true. */
export function blocksOf(text) {
  const lines = text.split('\n'), blocks = [];
  const FENCE = /^[ \t]*```/;
  for (let i = 0; i < lines.length; i++) {
    if (!FENCE.test(lines[i])) continue;
    const lang = /^[ \t]*```[ \t]*([\w+#.-]*)/.exec(lines[i])[1];
    const body = [];
    for (i++; i < lines.length && !FENCE.test(lines[i]); i++) body.push(lines[i]);
    blocks.push({ lang, code: body.join('\n') });
    if (i >= lines.length) return { blocks, open: true };
  }
  return { blocks, open: false };
}

/** A reply's blocks ({ lang, code }) as the pages they make: each HTML block starts one, and the CSS and JS after it
 *  (before the next HTML) go with it, so three versions of a page are three pages and index.html, style.css and
 *  script.js are one; CSS or JS before the first HTML goes with that. Each page is { parts: { html, css, js },
 *  last }, `last` the index of its last block (where its Run goes). */
// The 0.8B model sometimes writes a DOM method's name split at a token boundary ("getElement ById": 5 of the web5
// packages' 84 benchmark answers, 2026-11-04), which is never valid JavaScript, so a page's code has those joined.
const SPLIT_NAME = /\b(getElements?|querySelector)\s+(ById|ByClassName|ByTagName|ByName|All)\b/g;
export const joinNames = (code) => code.replace(SPLIT_NAME, '$1$2');

export function groupsOf(blocks) {
  const groups = [];
  blocks.forEach((b, i) => {
    const kind = kindOf(b.lang, b.code);
    if (!kind) return;
    const code = kind === 'css' ? b.code : joinNames(b.code);
    const g = groups.at(-1);
    if (!g || (kind === 'html' && g.blocks.some((x) => x.kind === 'html'))) groups.push({ blocks: [{ kind, code }], last: i });
    else {
      g.blocks.push({ kind, code });
      g.last = i;
    }
  });
  return groups.map((g) => ({ parts: join(g.blocks), last: g.last }));
}

// The chat hands a page's code to the code page in localStorage (the address holds only its id, so a link can't
// bring code with it), as { original, edited }: the code page keeps your edits there, and Reset goes back. The id
// comes from the code, so the same reply's Run opens it again with your edits. The last KEEP are kept.
const KEEP = 20;
const LIST = 'code-list';

/** The id of `parts` ({ html, css, js }): FNV-1a of its JSON, 32 bits, in base 36. */
export function idOf(parts) {
  const text = JSON.stringify({ html: parts.html, css: parts.css, js: parts.js });
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
  return (h >>> 0).toString(36);
}

/** Keeps `parts` for the code page in `store` (localStorage) and gives its id. */
export function handOver(store, parts) {
  const id = idOf(parts);
  let ids = [];
  try {
    ids = JSON.parse(store.getItem(LIST)) ?? [];
  } catch {}
  if (!store.getItem(`code-${id}`)) store.setItem(`code-${id}`, JSON.stringify({ original: parts, edited: parts }));
  ids = [...ids.filter((x) => x !== id), id];
  while (ids.length > KEEP) store.removeItem(`code-${ids.shift()}`);
  store.setItem(LIST, JSON.stringify(ids));
  return id;
}

/** What `handOver` kept under `id` ({ original, edited }), or null. */
export function takeOver(store, id) {
  try {
    const k = JSON.parse(store.getItem(`code-${id}`));
    const clean = (p) => ({ html: String(p?.html ?? ''), css: String(p?.css ?? ''), js: String(p?.js ?? '') });
    return k?.original ? { original: clean(k.original), edited: clean(k.edited ?? k.original) } : null;
  } catch {
    return null;
  }
}

// The sandbox (an opaque origin) has no storage, so a page's localStorage and sessionStorage would throw: they are
// kept in memory instead, for as long as the page runs (a to-do list that saves its items works). One line, as below.
const STORAGE = '<script>try{localStorage.length}catch(e){'
  + 'const mk=()=>{const m=new Map();return{getItem:(k)=>m.has(String(k))?m.get(String(k)):null,setItem:(k,v)=>{m.set(String(k),String(v))},'
  + 'removeItem:(k)=>{m.delete(String(k))},clear:()=>m.clear(),key:(i)=>[...m.keys()][i]??null,get length(){return m.size}}};'
  + 'for(const n of["localStorage","sessionStorage"])Object.defineProperty(window,n,{value:mk(),configurable:true})}</script>';

// What the frame tells the page (code-view.js listens): each console call, uncaught error and unhandled rejection,
// as text. One line, so the page's HTML keeps its line numbers.
const BRIDGE = '<script>(()=>{'
  + 'const show=(a)=>{if(typeof a==="string")return a;if(a instanceof Error)return a.name+": "+a.message;'
  + 'if(typeof a==="function")return "function "+(a.name||"")+"()";if(typeof Node!=="undefined"&&a instanceof Node)return "<"+a.nodeName.toLowerCase()+">";'
  + 'try{const j=JSON.stringify(a);return j===undefined?String(a):j}catch(e){return String(a)}};'
  + 'const send=(kind,args,line)=>{try{parent.postMessage({codeView:1,kind,line,text:Array.from(args,show).join(" ").slice(0,4000)},"*")}catch(e){}};'
  + 'for(const k of ["log","info","warn","error","debug"]){const f=console[k];console[k]=function(...a){send(k,a);return f.apply(console,a)}}'
  + 'const c=console.clear;console.clear=function(){send("clear",[]);return c.apply(console)};'
  + 'addEventListener("error",(e)=>send("error",[e.message],e.lineno));'
  + 'addEventListener("unhandledrejection",(e)=>send("error",["Uncaught (in promise) "+show(e.reason)]));'
  // Safari (WebKit, every browser on an iPhone) hides an inline handler's error too (onclick="add()" with no add()):
  // there each handler attribute becomes a function that says its own errors, as the browser would have run it, on
  // an element as it comes and on one given a handler later (setAttribute). One that doesn't compile (onclick="-")
  // says so when its event first comes, as the browser would; left in place, the browser compiled it then and said
  // only "Script error.".
  + 'if(/AppleWebKit/.test(navigator.userAgent)&&!/Chrome\\/|Android/.test(navigator.userAgent)){'
  + 'const own=(el)=>{for(const a of Array.from(el.attributes||[])){const n=a.name.toLowerCase();if(!n.startsWith("on")||!(n in el))continue;'
  + 'let f,bad;try{f=new Function("event","with(document){with(this.form||{}){with(this){"+a.value+"\\n}}}")}catch(x){bad=x}'
  + 'el.removeAttribute(a.name);el[n]=bad?function(){el[n]=null;send("error",[show(bad)])}:function(event){try{return f.call(this,event)}catch(x){send("error",[show(x)])}}}};'
  + 'const ons=[];for(const p of [HTMLElement.prototype,HTMLBodyElement.prototype])for(const k in p)if(k.startsWith("on")&&!ons.includes(k))ons.push(k);'
  + 'new MutationObserver((rs)=>{for(const r of rs){if(r.type==="attributes"){if(r.target.hasAttribute(r.attributeName))own(r.target);continue}'
  + 'for(const n of r.addedNodes)if(n.nodeType===1){own(n);n.querySelectorAll("*").forEach(own)}}})'
  + '.observe(document,{childList:true,subtree:true,attributeFilter:ons})}'
  + '})()</script>' + STORAGE;

// Safari also hides the errors of a sandboxed page's own inline scripts ("Script error.", with no line), though not
// those of a script loaded from a data: address. So, run with the bridge, each classic script of the page runs from
// one: its text padded with blank lines so its lines are the page's, the tag on one line and the text's line breaks
// after it, so everything after it keeps its lines too. (async and defer do nothing on an inline script, and would
// on one with a src, so they go.) Firefox counts a data: address as another site and hides its scripts' errors
// ("Script error.", line 0: the user's snowfall page, 2026-11-04) unless the script is fetched with CORS, which a
// data: address always passes: crossorigin="anonymous" (the page's own crossorigin, if any, goes). Chromium, WebKit
// and Firefox then all say the error and its line.
const fromData = (attrs, code, line) => `<script${attrs.replace(/\s(async|defer|crossorigin)(?=[\s=>]|$)(\s*=\s*("[^"]*"|'[^']*'|[^\s>]*))?/gi, '')} crossorigin="anonymous" src="data:text/javascript;charset=utf-8,${encodeURIComponent('\n'.repeat(line - 1) + code)}"></script>${blank(code)}`;
const classic = (attrs) => !/\bsrc\s*=/i.test(attrs) && (!/\btype\s*=/i.test(attrs) || /\btype\s*=\s*["']?(text\/javascript|application\/javascript|text\/ecmascript)["']?(\s|$)/i.test(attrs));
function scriptsFromData(h) {
  return h.replace(/<script\b([^>]*)>([\s\S]*?)<\/script\s*>/gi, (t, attrs, code, at) =>
    classic(attrs) && code.trim() ? fromData(attrs, code, h.slice(0, at + t.indexOf('>') + 1).split('\n').length) : t);
}

// A stylesheet or script the page names by a path on its own site (style.css, ./js/app.js): the CSS and JS parts
// stand in for those files, which aren't there (the frame would ask this site for them).
const isLocal = (url) => !!url && !/^([a-z][\w+.-]*:|\/\/)/i.test(url);
const attr = (tag, name) => new RegExp(`\\b${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s>]+))`, 'i').exec(tag)?.slice(1).find((v) => v !== undefined);
const blank = (s) => s.replace(/[^\n]/g, '');

/** The page the three parts make, and the line of it where the JS part starts (to say where an error is).
 *  The HTML may be a whole document or a piece of one; the CSS goes in its head and the JS at the end of its
 *  body. Everything added before the HTML's own text is on its first line, so an error's line in the HTML is its
 *  line in the page. `bridge: false` leaves out the console's messages to this page (for saving it as a file). */
export function pageOf({ html = '', css = '', js = '' }, { bridge = true } = {}) {
  let h = html
    .replace(/<link\b[^>]*>/gi, (t) => (/\bstylesheet\b/i.test(attr(t, 'rel') ?? '') && isLocal(attr(t, 'href')) ? blank(t) : t))
    .replace(/<script\b[^>]*>\s*<\/script\s*>/gi, (t) => (isLocal(attr(t, 'src')) ? blank(t) : t));
  if (bridge) h = scriptsFromData(h);
  // On one line: a stylesheet's line breaks are only spaces.
  const head = (bridge ? BRIDGE : '') + (css.trim() ? `<style>${css.replace(/\r?\n/g, ' ')}</style>` : '');
  const at = /<head\b[^>]*>/i.exec(h) ?? /<html\b[^>]*>/i.exec(h) ?? /<!doctype\b[^>]*>/i.exec(h);
  let doc = at
    ? h.slice(0, at.index + at[0].length) + head + h.slice(at.index + at[0].length)
    : `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">${head}</head><body>${h}`;
  let jsLine = 0;
  if (js.trim()) {
    // A script can't hold "</script" (it would end there); "<\/script" is the same in every string and regex.
    const code = js.replace(/<\/(script)/gi, '<\\/$1');
    const module = /^\s*(import|export)\b/m.test(js);
    const lower = doc.toLowerCase();
    let i = lower.lastIndexOf('</body');
    if (i < 0) i = lower.lastIndexOf('</html');
    if (i < 0) i = doc.length;
    // The script's tag on a line of its own start, and its text from the next line.
    const tag = doc.slice(0, i).split('\n').length;
    jsLine = tag + 1;
    const script = bridge && !module ? fromData('', `\n${code}\n`, tag) : `<script${module ? ' type="module"' : ''}>\n${code}\n</script>`;
    doc = doc.slice(0, i) + script + doc.slice(i);
  }
  return { doc, jsLine };
}

// The editor's colours: each piece of the text in a span of its kind (t-c comment, t-s string, t-k keyword or tag,
// t-n number, t-a attribute or property), everything escaped, nothing else changed, so it lies exactly under
// the text being typed.
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function lex(s, re, names) {
  let out = '', i = 0;
  re.lastIndex = 0;
  for (let m; (m = re.exec(s)); ) {
    if (!m[0]) {
      re.lastIndex++;
      continue;
    }
    out += esc(s.slice(i, m.index));
    const g = m.findIndex((x, k) => k > 0 && x !== undefined);
    out += g > 0 ? `<span class="t-${names[g - 1]}">${esc(m[0])}</span>` : esc(m[0]);
    i = re.lastIndex;
  }
  return out + esc(s.slice(i));
}

const JS = new RegExp([
  /(\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$))/.source,
  /("(?:[^"\\\n]|\\.)*"?|'(?:[^'\\\n]|\\.)*'?|`(?:[^`\\]|\\[\s\S])*`?)/.source,
  /\b(async|await|break|case|catch|class|const|continue|default|delete|do|else|export|extends|false|finally|for|from|function|if|import|in|instanceof|let|new|null|of|return|static|super|switch|this|throw|true|try|typeof|undefined|var|void|while|yield)\b/.source,
  /(\b0[xX][\da-fA-F]+\b|\b\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?n?\b)/.source,
].join('|'), 'g');
const CSS = new RegExp([
  /(\/\*[\s\S]*?(?:\*\/|$))/.source,
  /("(?:[^"\\\n]|\\.)*"?|'(?:[^'\\\n]|\\.)*'?)/.source,
  /(@[\w-]+)/.source,
  // A property: a name, a colon, and a value ending before any { (so a:hover { is a selector).
  /(-{0,2}[a-zA-Z][\w-]*)(?=\s*:[^{};]*[;}])/.source,
  /(#[\da-fA-F]{3,8}\b|-?\b\d+(?:\.\d+)?(?:%|[a-zA-Z]+)?)/.source,
].join('|'), 'g');
const ATTRS = /("[^"]*"?|'[^']*'?)|([^\s"'=<>/]+)(?=\s*=)/g;
const TAG = /<!--[\s\S]*?(?:-->|$)|<![^>]*>?|<\/?[A-Za-z][\w-]*(?:"[^"]*"?|'[^']*'?|[^'">])*>?/g;

const js = (s) => lex(s, JS, ['c', 's', 'k', 'n']);
const css = (s) => lex(s, CSS, ['c', 's', 'k', 'a', 'n']);

function html(s) {
  let out = '', i = 0;
  TAG.lastIndex = 0;
  for (let m; (m = TAG.exec(s)); ) {
    out += esc(s.slice(i, m.index));
    const t = m[0];
    if (t.startsWith('<!--')) out += `<span class="t-c">${esc(t)}</span>`;
    else if (t.startsWith('<!')) out += `<span class="t-k">${esc(t)}</span>`;
    else {
      const p = /^(<\/?[\w-]+)([\s\S]*?)(\/?>)?$/.exec(t);
      out += `<span class="t-k">${esc(p[1])}</span>${lex(p[2], ATTRS, ['s', 'a'])}${p[3] ? `<span class="t-k">${esc(p[3])}</span>` : ''}`;
      // A <script> or <style>'s text is coloured as JavaScript or CSS, up to its closing tag.
      const inner = /^<(script|style)\b/i.exec(t);
      if (inner && t.endsWith('>')) {
        const close = s.toLowerCase().indexOf(`</${inner[1].toLowerCase()}`, TAG.lastIndex);
        const end = close < 0 ? s.length : close;
        out += (inner[1].toLowerCase() === 'script' ? js : css)(s.slice(TAG.lastIndex, end));
        TAG.lastIndex = end;
      }
    }
    i = TAG.lastIndex;
  }
  return out + esc(s.slice(i));
}

/** `code` as HTML for the editor's coloured layer: 'html', 'css' or 'js'. */
export function highlight(code, kind) {
  return (kind === 'html' ? html : kind === 'css' ? css : js)(code);
}
