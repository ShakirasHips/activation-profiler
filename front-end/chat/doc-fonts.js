// The documents' own fonts (2026-11-07): a display serif for titles and a script for names, embedded in the PDFs the
// page makes (pdf-kit.js) and named in their Word and slides files and views. The standard PDF fonts (Helvetica,
// Times, Courier) made every design look alike. Both are under the SIL Open Font License (fonts/OFL-*.txt) and
// subset to the Windows-1252 characters the PDF writer uses (fontTools' pyftsubset), so each is a few tens of KB.
import { EMBEDDED, registerFont } from './pdf-kit.js';

export const DOC_FONTS = {
  // (`key`: the GUID a Word file obfuscates the font with, fixed so the same document makes the same file.)
  display: { id: 'F11', name: 'DMSerifDisplay-Regular', family: 'DM Serif Display', key: '{5B0C6D1E-2F3A-4B5C-8D9E-0A1B2C3D4E5F}', url: new URL('./fonts/DMSerifDisplay-Regular.ttf', import.meta.url) },
  script: { id: 'F12', name: 'GreatVibes-Regular', family: 'Great Vibes', key: '{9E8D7C6B-5A49-4382-A1F0-E1D2C3B4A596}', url: new URL('./fonts/GreatVibes-Regular.ttf', import.meta.url), script: true },
};

/** A font as Word embeds it (ECMA-376 17.8.1): its first 32 bytes XORed with its key's 16 bytes, read right to left. */
export function obfuscated(bytes, key) {
  const hex = key.replace(/[{}-]/g, ''), k = [];
  for (let i = 0; i < 32; i += 2) k.unshift(parseInt(hex.slice(i, i + 2), 16));
  const out = new Uint8Array(bytes);
  for (let i = 0; i < 32; i++) out[i] ^= k[i % 16];
  return out;
}

let loading = null;
/** Loads the fonts once (fetch in the page, the file in Node). Until they are in, documents use Times in their place. */
export function loadDocFonts() {
  loading ??= Promise.all(Object.values(DOC_FONTS).map(async (f) => {
    if (EMBEDDED[f.id]) return;
    let bytes;
    if (f.url.protocol === 'file:') {
      const { readFileSync } = await import('node:fs');
      bytes = new Uint8Array(readFileSync(f.url));
    } else {
      const res = await fetch(f.url);
      if (!res.ok) throw new Error(`${f.family}: ${res.status}`);
      bytes = new Uint8Array(await res.arrayBuffer());
    }
    registerFont(f.id, f.name, bytes, { script: !!f.script });
  })).catch((e) => { loading = null; throw e; });
  return loading;
}

/** CSS that gives the documents' views (Word's and the slides') the same fonts. */
export const docFontFaces = () => Object.values(DOC_FONTS).map((f) => `@font-face { font-family: "${f.family}"; src: url("${f.url.href}") format("truetype"); font-display: swap; }`).join(' ');
