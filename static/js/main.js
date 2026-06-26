/* PlaceIQ — Main JS */

// Toggle sidebar (mobile)
function toggleSidebar() {
  document.getElementById('sidebar').classList.toggle('open');
}

// Auto-dismiss flash messages
document.addEventListener('DOMContentLoaded', () => {
  const flashes = document.querySelectorAll('.flash');
  flashes.forEach(f => {
    setTimeout(() => { f.style.opacity = '0'; f.style.transition = 'opacity .5s'; setTimeout(() => f.remove(), 500); }, 4000);
  });

  // Animate KPI values counting up
  document.querySelectorAll('.kpi-value').forEach(el => {
    const text = el.textContent.trim();
    const num = parseFloat(text);
    if (isNaN(num) || text.length > 8) return;
    el.textContent = '0';
    let start = 0;
    const end = num;
    const duration = 800;
    const step = (end / duration) * 16;
    const timer = setInterval(() => {
      start += step;
      if (start >= end) { el.textContent = text; clearInterval(timer); return; }
      el.textContent = Number.isInteger(num) ? Math.floor(start) : start.toFixed(2);
    }, 16);
  });

  // Animate prediction bars
  document.querySelectorAll('.pred-bar, .rc-bar').forEach(bar => {
    const w = bar.style.width;
    bar.style.width = '0';
    setTimeout(() => { bar.style.width = w; }, 100);
  });
});
