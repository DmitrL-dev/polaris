// Runs before the first paint, so that a chosen appearance does not flash. Without a choice the device decides.
try { document.querySelector('meta[name="color-scheme"]').content = localStorage.getItem('color-scheme') || 'light dark' } catch { /* storage is off: follow the device */ }
document.documentElement.classList.add('js');
