(function () {
  const installBtn = document.getElementById('installBtn');
  const isIos = () => /iphone|ipad|ipod/i.test(window.navigator.userAgent);
  const isAndroid = () => /android/i.test(window.navigator.userAgent);
  const isLocalhostLike = () => (
    window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1' ||
    window.location.hostname === '[::1]'
  );
  const isStandalone = () => (
    window.matchMedia('(display-mode: standalone)').matches ||
    window.navigator.standalone === true
  );
  const hasInstallableContext = () => window.isSecureContext || isLocalhostLike();
  const notify = (message, type) => {
    if (typeof window.showToast === 'function') {
      window.showToast(message, type || 'info');
      return;
    }
    console.log(`[PWA] ${message}`);
  };
  const showInstallGuide = (title, steps) => {
    const existing = document.getElementById('pwaInstallGuide');
    if (existing) {
      existing.remove();
    }

    const overlay = document.createElement('div');
    overlay.id = 'pwaInstallGuide';
    overlay.style.cssText = [
      'position:fixed',
      'inset:0',
      'background:rgba(17,17,16,0.58)',
      'display:flex',
      'align-items:flex-end',
      'justify-content:center',
      'padding:16px',
      'z-index:9999'
    ].join(';');

    const panel = document.createElement('div');
    panel.style.cssText = [
      'width:min(100%,420px)',
      'background:#ffffff',
      'color:#111110',
      'border-radius:18px 18px 0 0',
      'padding:18px 18px 20px',
      'box-shadow:0 16px 40px rgba(0,0,0,0.22)',
      'font-family:DM Sans, sans-serif'
    ].join(';');

    const heading = document.createElement('div');
    heading.textContent = title;
    heading.style.cssText = 'font-size:18px;font-weight:700;margin-bottom:10px;';

    const list = document.createElement('ol');
    list.style.cssText = 'margin:0;padding-left:20px;line-height:1.5;';
    steps.forEach(step => {
      const item = document.createElement('li');
      item.textContent = step;
      item.style.marginBottom = '8px';
      list.appendChild(item);
    });

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.textContent = 'Close';
    closeBtn.style.cssText = [
      'margin-top:14px',
      'width:100%',
      'border:0',
      'border-radius:12px',
      'padding:12px 14px',
      'background:#1a6b4a',
      'color:#ffffff',
      'font-weight:600',
      'cursor:pointer'
    ].join(';');

    closeBtn.addEventListener('click', () => overlay.remove());
    overlay.addEventListener('click', event => {
      if (event.target === overlay) {
        overlay.remove();
      }
    });

    panel.appendChild(heading);
    panel.appendChild(list);
    panel.appendChild(closeBtn);
    overlay.appendChild(panel);
    document.body.appendChild(overlay);
  };

  let deferredInstallPrompt = null;

  if (installBtn) {
    installBtn.style.display = 'inline-flex';
    if (isStandalone()) {
      installBtn.style.display = 'none';
    }
  }

  window.addEventListener('beforeinstallprompt', event => {
    event.preventDefault();
    deferredInstallPrompt = event;
  });

  if (installBtn) {
    installBtn.addEventListener('click', async () => {
      if (isStandalone()) {
        installBtn.style.display = 'none';
        return;
      }

      if (!hasInstallableContext()) {
        showInstallGuide('Phone install needs HTTPS', [
          'Open this app over HTTPS on your phone. Plain http://IP-address links cannot be installed as PWAs.',
          'If you are testing on the same computer, localhost works. On a phone, use a secure HTTPS URL.',
          'After reopening on HTTPS, tap Install App again.'
        ]);
        return;
      }

      if (deferredInstallPrompt) {
        deferredInstallPrompt.prompt();
        const choice = await deferredInstallPrompt.userChoice;

        if (choice.outcome === 'accepted') {
          notify('PPE Monitor install accepted.', 'success');
        } else {
          notify('PPE Monitor install dismissed.', 'info');
        }

        deferredInstallPrompt = null;
        installBtn.style.display = 'none';
        return;
      }

      if (isIos()) {
        showInstallGuide('Install on iPhone or iPad', [
          'Tap the Share button in Safari.',
          'Scroll down and choose Add to Home Screen.',
          'Tap Add in the top-right corner to finish installing the app.'
        ]);
        return;
      }

      if (isAndroid()) {
        showInstallGuide('Install on Android', [
          'Open this page in Chrome or another supported browser.',
          'Tap the browser menu and choose Install app or Add to Home screen.',
          'If the option is missing, stay on the site for a moment and try the button again.'
        ]);
        return;
      }

      notify('Use your browser menu to install this app.', 'info');
    });
  }

  window.addEventListener('appinstalled', () => {
    notify('PPE Monitor installed successfully.', 'success');
    if (installBtn) {
      installBtn.style.display = 'none';
    }
  });

  if (!('serviceWorker' in navigator)) {
    return;
  }

  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js')
      .then(() => {
        notify('PWA service worker registered.', 'success');
      })
      .catch(error => {
        console.warn('Service Worker registration failed', error);
        notify('Service Worker failed to register.', 'error');
      });
  });
})();
