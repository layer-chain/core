(function () {
  'use strict';

  var KEYS = ['nodes_total', 'nodes_ready', 'chains_tracked',
              'same_pool_rtt_ms', 'cross_pool_rtt_ms', 'layer_ms'];
  var state = null;

  function fmt(v) {
    if (v === null || v === undefined || v === '') return '—';
    if (typeof v === 'number') return v.toLocaleString('en-US');
    return String(v);
  }

  function setVal(k, v) {
    var els = document.querySelectorAll('[data-k="' + k + '"]');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      if (el.firstChild && el.firstChild.nodeType === 3) el.firstChild.nodeValue = fmt(v);
      else el.textContent = fmt(v);
    }
  }

  function readable(iso) {
    var d = new Date(iso);
    if (isNaN(d.getTime())) return String(iso || '—');
    var p = function (n) { return n < 10 ? '0' + n : '' + n; };
    return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) +
           ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
  }

  function age(iso) {
    var t = new Date(iso).getTime();
    if (isNaN(t)) return '时间未知';
    var s = Math.max(0, Math.floor((Date.now() - t) / 1000));
    if (s < 60) return '刚刚';
    if (s < 3600) return Math.floor(s / 60) + ' 分钟前';
    if (s < 86400) return Math.floor(s / 3600) + ' 小时前';
    return Math.floor(s / 86400) + ' 天前';
  }

  function render(d) {
    state = d;
    KEYS.forEach(function (k) { setVal(k, d[k]); });
    var notice = document.getElementById('data-notice');
    if (notice) {
      notice.classList.remove('error');
      var dot = notice.querySelector('.dot');
      if (dot) dot.classList.remove('red');
    }
    var cap = document.getElementById('captured-at');
    if (cap) cap.textContent = readable(d.captured_at);
    var foot = document.getElementById('foot-captured');
    if (foot) foot.textContent = readable(d.captured_at);
    var src = document.getElementById('source');
    if (src) src.textContent = d.source || '—';
    tick();
  }

  function tick() {
    if (!state) return;
    var el = document.getElementById('age');
    if (el) el.textContent = age(state.captured_at);
  }

  function fail() {
    var notice = document.getElementById('data-notice');
    if (!notice) return;
    notice.classList.add('error');
    var dot = notice.querySelector('.dot');
    if (dot) dot.classList.add('red');
    var span = notice.querySelector('span');
    if (span) span.textContent = '数据不可用：快照文件读取失败。此处不会用占位数字冒充实测值。';
    KEYS.forEach(function (k) { setVal(k, null); });
  }

  function load() {
    fetch('/stats.json', { cache: 'no-store', headers: { 'Accept': 'application/json' } })
      .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(render)
      .catch(fail);
  }

  load();
  setInterval(load, 60000);
  setInterval(tick, 30000);
})();
