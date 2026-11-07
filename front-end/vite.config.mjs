// Builds the site into dist/ (npm run build): every page, with the scripts, workers, styles and fonts bundled into
// assets/ under names from their contents, so browsers keep them for good and only the pages are checked on each
// load. deploy/deploy-frontend.sh uploads it. The sources stay plain modules, so
// front-end/ also runs unbuilt (activation-profiler serve, or any static server) and the self-tests import them.
//
// Files a script names with new URL('./file', import.meta.url) are followed and renamed too. The files bots and
// browsers ask for by name are copied as they are.
import { copyFileSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { defineConfig } from 'vite';

const root = import.meta.dirname;
const PAGES = ['chat/chat.html', 'packages/index.html', 'about/index.html', 'code/index.html', 'memtest/index.html', '404.html'];
// sw.js must keep its name and place (a service worker's address is its identity, and its folder its scope), and
// the manifest (which Vite renames like any asset) names its icons by path.
const AS_THEY_ARE = ['favicon.svg', 'favicon.ico', 'apple-touch-icon.png', 'og.png', 'robots.txt', 'sitemap.xml', 'fonts/OFL.txt',
  // (The documents' fonts' licences, beside the fonts they ship: chat/doc-fonts.js.)
  'chat/fonts/OFL-DMSerifDisplay.txt', 'chat/fonts/OFL-GreatVibes.txt',
  'sw.js', 'icon-192.png', 'icon-512.png', 'icon-maskable-512.png'];

// Vite moves stylesheets to the end of <head>, after each page's own <style>, which then loses to site.css where
// both set something. So they go back before the head's first script, where the sources have them.
const stylesFirst = {
  name: 'styles-first',
  transformIndexHtml: {
    order: 'post',
    handler(html) {
      const links = html.match(/<link rel="stylesheet"[^>]*>\n?/g) ?? [];
      for (const l of links) html = html.replace(l, '');
      return html.replace('<script>', `${links.join('')}<script>`);
    },
  },
};

// The files under their own names, and assets.json: this build's assets, which the deploy keeps (with the previous
// build's, for pages opened before it) when it clears out old ones.
const finish = {
  name: 'finish',
  writeBundle({ dir }) {
    for (const f of AS_THEY_ARE) {
      mkdirSync(dirname(join(dir, f)), { recursive: true });
      copyFileSync(join(root, f), join(dir, f));
    }
    copyFileSync(join(root, 'apple-touch-icon.png'), join(dir, 'apple-touch-icon-precomposed.png'));
    const assets = readdirSync(join(dir, 'assets')).sort().map((f) => `assets/${f}`);
    writeFileSync(join(dir, 'assets.json'), `${JSON.stringify(assets, null, 1)}\n`);
  },
};

export default defineConfig({
  root,
  base: '/',
  publicDir: false,
  plugins: [stylesFirst, finish],
  worker: { format: 'es' },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    // Always files: a small icon inlined as a data: URL gets requested as a path by crawlers.
    assetsInlineLimit: 0,
    modulePreload: { polyfill: false },
    rollupOptions: { input: PAGES.map((p) => join(root, p)) },
  },
});
