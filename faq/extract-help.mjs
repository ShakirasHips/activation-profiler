// Turns a help-centre bundle (an ES module exporting `helpSections`: sections of topics whose titles and bodies are
// React elements, or functions of the client's settings returning them) into plain question/answer pairs.
//
//   node faq/extract-help.mjs data/faq faq/help.json [faq/help-options.json]
//
// The bundle runs with stand-ins for its imports: every component renders its children as text, lists become
// "- " lines and <strong> becomes **bold**. Bodies that depend on the client's settings (features, funding
// method, wording) are rendered with the settings in the options file.
import { readFileSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [src, out = 'faq/help.json', optsPath] = process.argv.slice(2);
if (!src) {
  console.error('usage: node faq/extract-help.mjs <bundle.js> [out.json] [options.json]');
  process.exit(1);
}
const settings = {
  terms: {},
  options: {
    enabledFeatures: ['credit-limits', 'tags'], fundingMethod: 'selfFunded', allowDirectDebit: true,
    allowInstorePurchase: true, allowRebates: true, creditCardProcessor: 'stripe', paymentProvider: null,
    hasIllionAuthenticate: false, canCreateSignatories: true, canCreateAdminAccounts: true,
  },
  closedLoop: { name: 'Support', email: 'support@example.com', phone: '', code: '' },
  ...(optsPath ? JSON.parse(readFileSync(optsPath, 'utf8')) : {}),
};

// Elements are plain records; kinds say how a component lays out its children.
const Fragment = Symbol('Fragment');
const el = (type, props) => ({ type, props: props ?? {} });
const runtime = { jsx: el, jsxs: el, Fragment };
const component = (kind) => Object.assign(() => null, { kind });
const List = component('list');
List.Item = component('item');
// Mantine's exports are minified to short names; these are the ones the help bundle uses for layout. Anything
// else renders its children inline.
const mantine = new Proxy({ en: () => runtime, St: component('para'), Y: List, k: component('stack'),
  dt: component('code'), C: component('icon') }, {
  get: (o, k) => (k in o ? o[k] : component('inline')),
});
const stubs = {
  mantine,
  icons: new Proxy({}, { get: () => component('icon') }),
  useClientConfig: new Proxy({}, { get: () => () => [{ supportEmail: settings.closedLoop.email }, false] }),
};

// Rewrite `import{A as b,...}from"./mantine-XYZ.js"` into a destructuring of the matching stand-in.
const code = readFileSync(src, 'utf8').replace(/import\{([^}]*)\}from"\.\/([A-Za-z]+)[^"]*";/g, (_, names, mod) => {
  if (!(mod in stubs)) throw new Error(`unknown import ./${mod}`);
  const fields = names.split(',').map((n) => n.replace(/^(\S+) as (\S+)$/, '$1:$2'));
  return `const{${fields.join(',')}}=globalThis.__helpStubs[${JSON.stringify(mod)}];`;
});
globalThis.__helpStubs = stubs;
const dir = mkdtempSync(join(tmpdir(), 'help-'));
const file = join(dir, 'help.mjs');
writeFileSync(file, code);
const { helpSections } = await import(pathToFileURL(file).href);
rmSync(dir, { recursive: true });

const ctx = { t: (s) => settings.terms[s] ?? s, options: settings.options, closedLoop: settings.closedLoop };

// Renders an element tree to lines of Markdown-ish text.
function render(node) {
  if (node == null || node === false || node === true) return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(render).join('');
  const { type, props } = node;
  if (type === 'strong') return `**${render(props.children)}**`;
  if (typeof type === 'string' || type === Fragment) return render(props.children);
  if (!type.kind) return render(type(props)); // a component of the bundle's own, such as the contact line
  const inner = render(props.children);
  switch (type.kind) {
    case 'para': case 'stack': case 'list': return `\n${inner.trim()}\n`;
    case 'item': return `\n- ${inner.trim()}\n`;
    case 'code': return `\`${inner}\``;
    case 'icon': return '';
    default: return inner;
  }
}
const text = (v) => render(typeof v === 'function' ? v(ctx) : v)
  .replace(/[ \t]+/g, ' ').replace(/ *\n */g, '\n').replace(/\n{2,}(?=- )/g, '\n').replace(/\n{3,}/g, '\n\n').trim();

const entries = [];
const ids = new Set();
for (const section of helpSections) {
  for (const topic of section.topics) {
    const a = text(topic.body);
    if (!a) continue; // a topic that doesn't apply with these settings
    let id = topic.id;
    for (let n = 2; ids.has(id); n++) id = `${topic.id}-${n}`; // a few ids are reused across sections
    ids.add(id);
    entries.push({ id, q: text(topic.title), a, section: text(section.title), group: section.group,
      audience: topic.audience ?? section.audience ?? 'all' });
  }
}
writeFileSync(out, JSON.stringify(entries, null, 1) + '\n');
console.log(`${entries.length} topics from ${helpSections.length} sections -> ${resolve(out)}`);
