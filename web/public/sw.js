// Minimal service worker: makes the app installable and keeps the page shell for offline start.
// API calls are never cached.
const CACHE = "ankahi-shell-v1";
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
  // Only same-origin navigations: network first, cached shell if offline.
  if (req.mode === "navigate" && new URL(req.url).origin === self.location.origin) {
    e.respondWith(fetch(req).catch(() => caches.match("/index.html")));
  }
});
