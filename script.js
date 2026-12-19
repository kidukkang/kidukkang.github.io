(() => {
  // Keep footer year current
  const yearEl = document.getElementById('year');
  if (yearEl) {
    yearEl.textContent = String(new Date().getFullYear());
  }

  // Theme toggle
  const toggleBtn = document.querySelector('.theme-toggle');
  if (toggleBtn) {
    const getCurrentTheme = () => {
      const explicit = document.documentElement.getAttribute('data-theme');
      if (explicit === 'dark' || explicit === 'light') return explicit;
      return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    };

    toggleBtn.addEventListener('click', () => {
      const next = getCurrentTheme() === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try {
        localStorage.setItem('theme', next);
      } catch (e) {}
    });
  }

  // Hero photo slideshow
  const banner = document.querySelector('[data-slideshow]');
  if (!banner) return;

  const slides = Array.from(banner.querySelectorAll('.slide'));
  if (slides.length <= 1) {
    banner.classList.add('is-single');
    return;
  }

  const prevBtn = banner.querySelector('.slide-prev');
  const nextBtn = banner.querySelector('.slide-next');
  const dotsContainer = banner.querySelector('.slide-dots');
  const intervalMs = Number(banner.dataset.interval) || 6000;
  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let current = slides.findIndex((s) => s.classList.contains('is-active'));
  if (current < 0) current = 0;

  let timer = null;

  // Build dot indicators
  const dots = slides.map((_, idx) => {
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.className = 'slide-dot' + (idx === current ? ' is-active' : '');
    dot.setAttribute('role', 'tab');
    dot.setAttribute('aria-label', `Show photo ${idx + 1} of ${slides.length}`);
    dot.setAttribute('aria-selected', idx === current ? 'true' : 'false');
    dot.addEventListener('click', () => {
      goTo(idx);
      restartTimer();
    });
    dotsContainer?.appendChild(dot);
    return dot;
  });

  const preloadSlide = (index) => {
    const img = slides[(index + slides.length) % slides.length]?.querySelector('img');
    if (!img || img.dataset.preloaded) return;
    img.dataset.preloaded = 'true';
    img.loading = 'eager';
    const preloader = new Image();
    preloader.src = img.currentSrc || img.src;
  };

  const goTo = (index) => {
    const next = (index + slides.length) % slides.length;
    slides[current].classList.remove('is-active');
    dots[current].classList.remove('is-active');
    dots[current].setAttribute('aria-selected', 'false');

    current = next;
    slides[current].classList.add('is-active');
    dots[current].classList.add('is-active');
    dots[current].setAttribute('aria-selected', 'true');

    preloadSlide(current + 1);
  };

  const stopTimer = () => {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
  };

  const startTimer = () => {
    if (prefersReducedMotion || timer) return;
    timer = setInterval(() => goTo(current + 1), intervalMs);
  };

  const restartTimer = () => {
    stopTimer();
    preloadSlide(current + 1);
  startTimer();
  };

  prevBtn?.addEventListener('click', () => {
    goTo(current - 1);
    restartTimer();
  });

  nextBtn?.addEventListener('click', () => {
    goTo(current + 1);
    restartTimer();
  });

  // Pause on hover or keyboard focus
  banner.addEventListener('mouseenter', stopTimer);
  banner.addEventListener('mouseleave', startTimer);
  banner.addEventListener('focusin', stopTimer);
  banner.addEventListener('focusout', startTimer);

  // Keyboard navigation
  banner.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') {
      goTo(current - 1);
      restartTimer();
    } else if (e.key === 'ArrowRight') {
      goTo(current + 1);
      restartTimer();
    }
  });

  // Touch swipe support
  let touchStartX = 0;
  banner.addEventListener('touchstart', (e) => {
    touchStartX = e.changedTouches[0].clientX;
  }, { passive: true });

  banner.addEventListener('touchend', (e) => {
    const delta = e.changedTouches[0].clientX - touchStartX;
    if (Math.abs(delta) > 40) {
      goTo(delta > 0 ? current - 1 : current + 1);
      restartTimer();
    }
  }, { passive: true });

  preloadSlide(current + 1);
  startTimer();
})();
