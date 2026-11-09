// The build's minifier for WGSL in the scripts (vite.config.mjs): each template literal marked `/* wgsl */` (chat-gpu.js's
// shaders) without its comments, indentation and blank lines. A JavaScript minifier leaves a string's insides alone,
// so the built chat worker carried the shaders' 177 lines of comments (2026-11-09, the user: "remove all the comments
// from chat-worker js and run it through a minify"). The sources keep them.

// Each `${…}` of the literal stands in the text as a mark of its own while the text is cut, then goes back.
const MARK = (i) => `\u0000${i}\u0000`;

/** WGSL `text` without its line and block comments, each line trimmed, runs of spaces as one, blank lines dropped. */
export function minWgsl(text) {
  let out = '', i = 0;
  while (i < text.length) {
    if (text.startsWith('//', i)) {
      const end = text.indexOf('\n', i);
      i = end < 0 ? text.length : end;
    } else if (text.startsWith('/*', i)) {
      // WGSL's block comments nest.
      let depth = 0;
      do {
        if (text.startsWith('/*', i)) depth++, (i += 2);
        else if (text.startsWith('*/', i)) depth--, (i += 2);
        else i++;
      } while (depth > 0 && i < text.length);
      out += ' ';
    } else out += text[i++];
  }
  return out.split('\n').map((l) => l.replace(/[ \t]+/g, ' ').trim()).filter(Boolean).join('\n');
}

/** `code` (a module's source) with the WGSL of every template literal marked wgsl minified, its `${…}` kept as they are. */
export function minWgslIn(code) {
  const re = /\/\*\s*wgsl\s*\*\/\s*`/g;
  let out = '', from = 0, m;
  while ((m = re.exec(code))) {
    const start = m.index + m[0].length;
    // The literal: its text, and each ${…} (braces counted; an expression with a template literal of its own isn't
    // read here, and none of the shaders has one).
    const exprs = [];
    let text = '', i = start;
    while (i < code.length && code[i] !== '`') {
      if (code[i] === '\\') {
        text += code.slice(i, i + 2);
        i += 2;
      } else if (code.startsWith('${', i)) {
        let depth = 0, j = i;
        do {
          if (code[j] === '{') depth++;
          else if (code[j] === '}') depth--;
          else if (code[j] === '`') throw new Error(`wgsl-min: a template literal inside \${…} at ${j}`);
          j++;
        } while (depth > 0 && j < code.length);
        text += MARK(exprs.length);
        exprs.push(code.slice(i, j));
        i = j;
      } else text += code[i++];
    }
    if (i >= code.length) throw new Error(`wgsl-min: no end to the literal at ${start}`);
    const min = minWgsl(text).replace(/\u0000(\d+)\u0000/g, (_, k) => exprs[Number(k)]);
    out += code.slice(from, start) + min;
    from = i;
    re.lastIndex = i + 1;
  }
  return out + code.slice(from);
}

/** The Vite plugin: modules with WGSL in them, minified before bundling. */
export const wgslMin = () => ({
  name: 'wgsl-min',
  transform(code, id) {
    if (!/\.m?js$/.test(id) || !/\/\*\s*wgsl\s*\*\//.test(code)) return null;
    return { code: minWgslIn(code), map: null };
  },
});
