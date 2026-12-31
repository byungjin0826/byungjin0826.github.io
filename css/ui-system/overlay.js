/* 모달 창과 알림의 동작 (D315, D240, D244) — ui-system 에서 받은 사본. 손대지 않는다.

   불러오기만 하면 showModal() 로 연 모든 <dialog> 가 똑같이 닫힌다.
     <script src="/ui-system/overlay.js"></script>      일반 앱. 앱 스크립트보다 먼저 불러온다
     import './ui-system/overlay.js';                    React 앱. 'use client' 파일에서 불러온다

   창 닫기
     바깥을 누르거나 Esc 를 누르거나 data-dialog-close 를 단 단추를 누르면 닫힌다. 닫힌 뒤의 일은 dialog 의 close 이벤트에서 한다.
       <button class="icon-btn icon-btn-sm" type="button" data-dialog-close aria-label="닫기">…</button>
     창 안에 쓰던 글이 있으면 "쓰던 내용을 버릴까요?" 를 한 번 묻는다. 앱이 저장을 마치고 부르는 dialog.close() 는 묻지 않는다.
     한 번만 보이는 키처럼 닫으면 잃는 것이 있는 창에는 data-ask-close="키를 복사했나요?" 를 단다. 설명은 data-ask-text 에 적는다.
     복사를 마쳤으면 data-ask-close 를 지운다. 쓰던 글을 앱이 따로 보관하는 창은 data-ask-close="no" 로 묻지 않게 한다.
     앱에서 같은 규칙으로 닫으려면 overlay.close(dialog) 를 부른다.

   묻기 — 창을 HTML 에 적지 않아도 된다. 바깥, Esc, 닫기는 "아니요" 로 본다
     if (await overlay.ask({ title: '글을 지울까요?', text: '되살릴 수 없어요.', yes: '지우기', danger: true })) …

   알림 — 한 번에 하나만 6초 보인다. 행동이 있으면 사람이 닫을 때까지 둔다. 새 알림은 앞 알림을 바꾼다
     overlay.toast('저장했어요');
     overlay.toast('지웠어요', { action: { label: '되돌리기', run: undo } });
     overlay.toast('저장하지 못했어요', { kind: 'danger' });      kind: success, warning, danger
     overlay.toast('설치를 마쳤어요', { wait: true });              사람이 방금 누른 것이 아닌 알림. 떠 있는 알림이 사라지면 보인다 */
(() => {
  if (typeof document === 'undefined' || globalThis.overlay?.ask) return;   // 서버에서 그릴 때와 두 번 불러온 때

  const SHOW = 6000;
  const ICONS = {
    success: '<circle cx="12" cy="12" r="10"/><path d="m16 9-5.5 5.5L8 12"/>',
    danger: '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
    warning: '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    x: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  };
  const icon = (name, cls = '') => `<svg class="i ${cls}" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name]}</svg>`;

  /* ── 창 닫기 ── */
  const first = new WeakMap();     // 글 칸 → 고치기 전 값
  const wired = new WeakSet();     // 바깥 누름을 듣는 창
  const asking = new WeakSet();    // 닫을지 묻고 있는 창
  let pressed = null;              // 바깥에서 누르기 시작한 창

  const isText = el => el.isContentEditable || el.matches?.('textarea, input:not([type=radio], [type=checkbox], [type=search], [type=button], [type=submit], [type=range], [type=hidden])');
  const valueOf = el => (el.isContentEditable ? el.textContent : el.value);
  const texts = d => [...d.querySelectorAll('input, textarea, [contenteditable]')];
  const written = d => texts(d).some(el => first.has(el) && valueOf(el) !== first.get(el));
  const isModal = d => d?.open && d.matches(':modal');
  const outside = (d, e) => {
    if (e.target !== d) return false;
    const r = d.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  /* 닫기 전에 물을 말. 물을 것이 없으면 null */
  const question = d => {
    const own = d.dataset.askClose;
    if (own === 'no') return null;
    if (own) return { title: own, text: d.dataset.askText || '닫으면 다시 볼 수 없어요.', yes: '닫기', no: '돌아가기' };
    return written(d) ? { title: '쓰던 내용을 버릴까요?', text: '저장하지 않은 내용은 사라져요.', yes: '버리기', no: '계속 쓰기', danger: true } : null;
  };
  async function close(d) {
    if (!d?.open || asking.has(d)) return false;
    const q = question(d);
    if (q) {
      asking.add(d);
      const yes = await ask(q).finally(() => asking.delete(d));
      if (!yes || !d.open) return false;
    }
    d.close();
    return true;
  }

  const remember = e => { const el = e.target; if (el.closest?.('dialog') && isText(el) && !first.has(el)) first.set(el, e.type === 'input' ? '' : valueOf(el)); };
  addEventListener('beforeinput', remember, true);
  addEventListener('input', remember, true);     // 날짜와 파일 칸은 beforeinput 이 없다
  addEventListener('close', e => { if (e.target.matches?.('dialog')) texts(e.target).forEach(el => first.delete(el)); }, true);

  /* 창 안에서 글을 끌어 고르다 밖에서 놓은 것은 닫지 않는다. 누른 곳과 뗀 곳이 모두 바깥일 때만 닫는다.
     iOS 는 듣는 곳이 없는 요소에 click 을 보내지 않으므로 창에 직접 건다 */
  addEventListener('pointerdown', e => {
    const d = e.target;
    pressed = d instanceof HTMLDialogElement && isModal(d) && !e.button && outside(d, e) ? d : null;
    if (!pressed || wired.has(d)) return;
    wired.add(d);
    d.addEventListener('click', ev => { if (pressed === d && outside(d, ev)) { pressed = null; close(d); } });
  }, true);
  addEventListener('click', e => {
    const b = e.target.closest?.('[data-dialog-close]');
    if (b && !e.defaultPrevented) close(b.closest('dialog'));
  });

  /* Esc — 물을 것이 있을 때만 브라우저의 닫기를 막는다. 메뉴나 목록이 먼저 쓴 Esc 와 한글 조합 중의 Esc 는 건드리지 않는다 */
  addEventListener('keydown', e => {
    if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing) return;
    const open = [...document.querySelectorAll('dialog')].filter(isModal);
    const d = open.find(x => x === document.activeElement?.closest('dialog')) || open.at(-1);
    if (d && question(d)) { e.preventDefault(); close(d); }
  });
  addEventListener('cancel', e => {                // 휴대폰의 뒤로 가기도 이 이벤트로 온다
    const d = e.target;
    if (d instanceof HTMLDialogElement && isModal(d) && question(d)) { e.preventDefault(); close(d); }
  }, true);

  /* ── 묻기 ── */
  let count = 0;
  function ask({ title, text = '', yes = '확인', no = '취소', danger = false }) {
    const d = document.createElement('dialog'), id = `overlay-ask-${++count}`;
    d.className = 'dialog';
    d.setAttribute('role', 'alertdialog');
    d.setAttribute('aria-labelledby', `${id}-t`);
    d.innerHTML = `<div class="dialog-head"><h2 class="dialog-title" id="${id}-t"></h2><button class="icon-btn icon-btn-sm" type="button" data-dialog-close aria-label="닫기">${icon('x')}</button></div>`
      + `<div class="dialog-body" id="${id}-d"><p></p></div>`
      + `<div class="dialog-actions"><button class="btn btn-secondary" type="button" data-dialog-close autofocus></button><button class="btn ${danger ? 'btn-danger' : 'btn-primary'}" type="button"></button></div>`;
    d.querySelector('.dialog-title').textContent = title;
    d.querySelector('p').textContent = text;
    d.querySelector('p').style.whiteSpace = 'pre-line';   // 설명의 줄바꿈(\n)을 그대로 보인다
    if (text) d.setAttribute('aria-describedby', `${id}-d`); else d.querySelector('.dialog-body').hidden = true;
    const [noBtn, yesBtn] = d.querySelectorAll('.dialog-actions button');
    noBtn.textContent = no; yesBtn.textContent = yes;
    document.body.append(d);
    return new Promise(done => {
      let answer = false;
      yesBtn.addEventListener('click', () => { answer = true; d.close(); });
      d.addEventListener('close', () => { d.remove(); done(answer); }, { once: true });
      d.showModal();
    });
  }

  /* ── 알림 ── */
  const waiting = [];
  let shown = null;
  const region = () => {
    let r = document.querySelector('.toast-region');
    if (!r) { r = document.createElement('div'); r.className = 'toast-region'; r.setAttribute('role', 'status'); r.setAttribute('aria-live', 'polite'); document.body.append(r); }
    return r;
  };
  function toast(message, { kind = 'success', action = null, wait = false } = {}) {
    const t = { message, kind, action };
    if (shown && !shown.el.isConnected) shown = null;   // 앱이 화면을 다시 그리며 지웠다
    waiting[wait ? 'push' : 'unshift'](t);              // 바로 보일 알림은 기다리는 알림보다 앞에 선다
    if (!shown) next(); else if (!wait) shown.close();
    return () => { const at = waiting.indexOf(t); if (at >= 0) waiting.splice(at, 1); else if (shown?.t === t) shown.close(); };
  }
  function next() {
    const t = waiting.shift();
    if (!t) return;
    const el = document.createElement('div');
    el.className = `toast toast-${t.kind}`;
    if (t.kind === 'danger') el.setAttribute('role', 'alert');
    el.innerHTML = `${icon(ICONS[t.kind] ? t.kind : 'success', 'toast-icon')}<span class="toast-message"></span>${t.action ? '<button class="toast-action" type="button"></button>' : ''}<button class="toast-close" type="button" aria-label="알림 닫기">${icon('x')}</button>`;
    el.querySelector('.toast-message').textContent = t.message;
    let timer = 0, left = SHOW, since = 0, gone = false;
    const shut = () => { if (gone) return; gone = true; clearTimeout(timer); el.remove(); shown = null; next(); };
    const run = () => { if (t.action || gone) return; clearTimeout(timer); since = Date.now(); timer = setTimeout(shut, left); };
    const hold = () => { if (t.action || gone) return; clearTimeout(timer); left = Math.max(1000, left - (Date.now() - since)); };
    el.addEventListener('mouseenter', hold); el.addEventListener('mouseleave', run);    // 읽는 동안 멈춘다 (D246)
    el.addEventListener('focusin', hold); el.addEventListener('focusout', run);
    el.querySelector('.toast-close').addEventListener('click', shut);
    if (t.action) {
      const b = el.querySelector('.toast-action');
      b.textContent = t.action.label;
      b.addEventListener('click', () => { shut(); t.action.run(); });
    }
    shown = { t, el, close: shut };
    region().append(el);
    run();
  }

  globalThis.overlay = { toast, ask, close };
})();
