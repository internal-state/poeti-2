const CACHE_PREFIX = "poeti-2-";
const CACHE_NAME = "poeti-2-v252";
// Keep install cache strictly lightweight (do NOT double-download the 10.3MB .bin on mobile install
// or intercept cross-origin LFS 302 redirects inside the Service Worker).
const IMMUTABLE_ASSETS = [
  "./index.html",
  "./app.js?v=252",
  "./filecheck.js?v=252",
  "./poeti2.js?v=252",
  "./worker.js?v=252",
  "./synth.js?v=252",
  "./manifest.json",
  "./icon.svg",
  "./icon-192.png",
  "./icon-512.png",
  "./poeti_2_vocab.json?v=252",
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
      fetch(event.request, { cache: "no-cache" })
        .then((res) => {
          if (res && res.status === 200 && !res.redirected) {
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
      if (cached && !cached.redirected) return cached;
      return fetch(event.request).then((res) => {
        if (res && res.status === 200 && res.type === "basic" && !res.redirected) {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, clone));
        }
        return res;
      });
    })
  );
});
