/* ===========================================================
 * sw-registration.js
 * ===========================================================
 * Copyright 2016 @huxpro
 * Licensed under Apache 2.0
 * Register service worker.
 * ========================================================== */

if (navigator.serviceWorker) {
  const workerUrl = new URL('../sw.js', document.currentScript.src);
  navigator.serviceWorker.register(workerUrl).catch(error => {
    console.log('Service worker registration failed:', error);
  });

  navigator.serviceWorker.addEventListener('message', event => {
    if (event.data?.command === 'UPDATE_FOUND') {
      createSnackbar({
        message: '博客内容已更新。',
        actionText: '刷新',
        action: () => location.reload()
      });
    }
  });
}
