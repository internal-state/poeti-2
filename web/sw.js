const CACHE_PREFIX = "poeti-2-";
const CACHE_NAME = "poeti-2-v231";
const IMMUTABLE_ASSETS = [
  "./index.html",
  "./app.js?v=231",
  "./filecheck.js?v=231",
  "./poeti2.js?v=231",
  "./worker.js?v=231",
  "./synth.js?v=231",
  "./manifest.json",
  "./icon.svg",
  "./icon-192.png",
  "./icon-512.png",
  "./poeti_2_vocab.json?v=231",
  "./poeti_2_f16.bin?v=231",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => Promise.allSettled(IMMUTABLE_ASSETS.map((url) => cache.add(url))))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k.startsWith(CACHE_PREFIX) && k !== CACHE_NAME)
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const reqUrl = new URL(event.request.url);
  if (reqUrl.origin !== self.location.origin) return;

  // Network-first for HTML navigations so fresh deploys arrive immediately,
  // with ignoreSearch offline fallback to cached ./index.html
  if (event.request.mode === "navigate" || reqUrl.pathname.endsWith("/") || reqUrl.pathname.endsWith("/index.html")) {
    event.respondWith(
      fetch(event.request)
        .then((res) => {
          if (res && res.status === 200) {
            const clone = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put("./index.html", clone));
          }
          return res;
        })
        .catch(() => caches.match("./index.html", { ignoreSearch: true }))
    );
    return;
  }

  // Cache-first for versioned model/code/icon assets only (avoid unbounded cache growth)
  const isKnownAsset = IMMUTABLE_ASSETS.some((a) => reqUrl.href.endsWith(a.replace("./", "/")));
  if (!isKnownAsset) return;

  event.respondWith(
    caches.match(event.request).then((cached) => {
      if (cached) return cached;
      return fetch(event.request).then((res) => {
        if (res && res.status === 200 && res.type === "basic") {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, clone));
        }
        return res;
      });
    })
  );
});
