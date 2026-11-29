// Minimal service worker: makes the app installable and keeps the page shell for offline start.
// API calls are never cached.
const CACHE = "ankahi-shell-v4-20261129b";
const SHELL = ["/", "/index.html", "/manifest.webmanifest", "/icon.svg"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (e) => {
  const req = e.request;
  // Self-hosted MediaPipe wasm + model: cache-first so lip check works offline.
  if (req.method === "GET" && new URL(req.url).origin === self.location.origin && new URL(req.url).pathname.startsWith("/mediapipe/")) {
    e.respondWith(caches.open(CACHE).then((c) => c.match(req).then((hit) => hit || fetch(req).then((res) => { if (res.ok) c.put(req, res.clone()); return res; }))));
    return;
  }
  // Built assets (hashed JS/CSS/fonts): cache-first so fonts and styles work offline.
  if (req.method === "GET" && new URL(req.url).origin === self.location.origin && new URL(req.url).pathname.startsWith("/assets/")) {
    e.respondWith(caches.open(CACHE).then((c) => c.match(req).then((hit) => hit || fetch(req).then((res) => { if (res.ok) c.put(req, res.clone()); return res; }))));
    return;
  }
  // Only same-origin navigations: network first, cached shell if offline.
  if (req.mode === "navigate" && new URL(req.url).origin === self.location.origin) {
    // no-store: never serve a stale page (e.g. /record) from the HTTP cache.
    e.respondWith(fetch(req, { cache: "no-store" }).catch(() => caches.match("/index.html")));
  }
});
