const CACHE_NAME = 'ppe-monitor-pwa-v2';
const PRECACHE_URLS = [
  '/',
  '/dashboard',
  '/manifest.json',
  '/static/pwa-register.js',
  '/static/pwa-icon-180.png',
  '/static/pwa-icon-192.png',
  '/static/pwa-icon-512.png'
];

self.addEventListener('install', event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);

    await Promise.allSettled(
      PRECACHE_URLS.map(async url => {
        const response = await fetch(url, { cache: 'reload' });
        if (!response.ok) {
          throw new Error(`Failed to precache ${url}: ${response.status}`);
        }
        await cache.put(url, response);
      })
    );

    await self.skipWaiting();
  })());
});

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(names =>
      Promise.all(names.filter(name => name !== CACHE_NAME).map(name => caches.delete(name)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  if (event.request.method !== 'GET') return;

  event.respondWith(
    caches.match(event.request).then(cached => {
      if (cached) return cached;
      return fetch(event.request).then(response => {
        if (!response || response.status !== 200 || response.type !== 'basic') return response;
        const clone = response.clone();
        caches.open(CACHE_NAME).then(cache => cache.put(event.request, clone));
        return response;
      });
    }).catch(() => {
      if (event.request.mode === 'navigate') {
        return caches.match('/');
      }
    })
  );
});
