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
import { wgslMin } from './wgsl-min.mjs';

const root = import.meta.dirname;
const PAGES = ['chat/chat.html', 'packages/index.html', 'about/index.html', 'experiments/index.html', 'code/index.html', 'memtest/index.html', '404.html'];
// SITE_PAGES (a list such as chat,code: each page by its folder, 404 for 404.html) builds only those (the Hugging Face
// copy is the chat and the code page its Run opens), and the bar links to no page left out.
const ONLY = process.env.SITE_PAGES?.split(',').map((x) => x.trim());
const pageOf = (p) => (p.includes('/') ? p.split('/')[0] : p.replace(/\.html$/, ''));
const BUILT = ONLY ? PAGES.filter((p) => ONLY.includes(pageOf(p))) : PAGES;
// sw.js must keep its name and place (a service worker's address is its identity, and its folder its scope), and
// the manifest (which Vite renames like any asset) names its icons by path.
const AS_THEY_ARE = ['favicon.svg', 'favicon.ico', 'apple-touch-icon.png', 'og.png', 'robots.txt', 'sitemap.xml', 'fonts/OFL.txt',
  // (The documents' fonts' licences, beside the fonts they ship: chat/doc-fonts.js.)
  'chat/fonts/OFL-DMSerifDisplay.txt', 'chat/fonts/OFL-GreatVibes.txt',
  'sw.js', 'icon-192.png', 'icon-512.png', 'icon-maskable-512.png',
  // (The tiny-ai web extension as Mozilla signed it, which Firefox installs from here: base.json's webExtension.)
  'extension/tiny-ai-web-0.1.0.xpi'];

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

// A copy of the site whose data is elsewhere (deploy/deploy-hf.sh: the pages on a Hugging Face Space, the data in a
// model repo): SITE_DATA is where models/, packs/, router/ and packages.json are, and SITE_ROUTER=device says there
// is no POST /route beside them, so the pages pick packages on the device. Each page gets them as <meta>s, which
// chat-app.js and packages.js read; the site's own build has neither. With SITE_PAGES, a bar's links to pages left
// out go, and then a page's link to itself if it is the only one left.
const link = /<a href="([^"]*)"[^>]*>[^<]*<\/a>/g;
const linkedPage = (href) => (href === '/' ? 'chat' : href.replace(/^\/|\/$/g, ''));
const siteData = {
  name: 'site-data',
  transformIndexHtml(html) {
    if (ONLY) {
      html = html.replace(/<nav class="topnav"[\s\S]*?<\/nav>/, (nav) => {
        for (const [a, href] of [...nav.matchAll(link)]) if (!ONLY.includes(linkedPage(href))) nav = nav.replace(a, '');
        const left = [...nav.matchAll(link)];
        return left.length === 1 && left[0][0].includes('aria-current') ? nav.replace(left[0][0], '') : nav;
      });
    }
    const tags = [];
    if (process.env.SITE_DATA) tags.push({ tag: 'meta', attrs: { name: 'data-server', content: process.env.SITE_DATA }, injectTo: 'head' });
    if (process.env.SITE_ROUTER) tags.push({ tag: 'meta', attrs: { name: 'router', content: process.env.SITE_ROUTER }, injectTo: 'head' });
    return { html, tags };
  },
};

// What the scripts go out as: minified, with no comments left in them but the licences bundled code carries
// (@license, @preserve), and the WGSL in them minified too (wgsl-min.mjs), so the chat worker has no comments at all.
const output = { comments: { legal: true, annotation: false, jsdoc: false } };

export default defineConfig({
  root,
  base: '/',
  publicDir: false,
  plugins: [wgslMin(), siteData, stylesFirst, finish],
  worker: { format: 'es', plugins: () => [wgslMin()], rolldownOptions: { output } },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    // Always files: a small icon inlined as a data: URL gets requested as a path by crawlers.
    assetsInlineLimit: 0,
    modulePreload: { polyfill: false },
    rollupOptions: { input: BUILT.map((p) => join(root, p)), output },
  },
});
