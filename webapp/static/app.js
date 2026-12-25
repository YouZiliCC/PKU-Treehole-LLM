(() => {
  "use strict";

  // Persistent anonymous browser session ID (zero login friction)
  const SESSION_KEY = "pku_treehole_session_v1";
  let sessionId = localStorage.getItem(SESSION_KEY);
  if (!sessionId) {
    sessionId = "u_" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
    localStorage.setItem(SESSION_KEY, sessionId);
  }

  const DESKTOP_MQ = window.matchMedia("(min-width: 900px)");
  const isDesktop = () => DESKTOP_MQ.matches;

  const ALPHA_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Francis", "Grace", "Hans",
    "Isabella", "Jason", "Kate", "Louis", "Margaret", "Nathan", "Olivia", "Paul",
    "Queen", "Richard", "Susan", "Thomas", "Uma", "Vivian", "Winnie", "Xander",
    "Yasmine", "Zach",
  ];

  // Classic PKUHelper golden-ratio hue spacing per anonymous speaker
  function getSpeakerHue(speakerName, isLz) {
    if (isLz || speakerName === "洞主") return 42;
    const idx = ALPHA_NAMES.indexOf(speakerName);
    let seed;
    if (idx >= 0) {
      seed = idx + 1;
    } else {
      let hash = 0;
      const s = String(speakerName || "");
      for (let i = 0; i < s.length; i++) {
        hash = (hash * 31 + s.charCodeAt(i)) >>> 0;
      }
      seed = (hash % 97) + 27;
    }
    return Math.round(((seed * 0.618033988749895) % 1) * 360);
  }

  // URL param ?god=1 / ?god=0 hidden trigger
  const urlGodParam = new URLSearchParams(location.search).get("god");
  if (urlGodParam === "1") {
    localStorage.setItem("pku_th_god", "1");
  } else if (urlGodParam === "0") {
    localStorage.setItem("pku_th_god", "0");
  }

  const state = {
    mode: "latest", // latest | active | hot | starred | image
    tag: "全部",
    q: "",
    godMode: localStorage.getItem("pku_th_god") === "1",
    darkMode: localStorage.getItem("pku_th_dark") === "1",
    tags: [],
    holes: [],
    offset: 0,
    limit: 30,
    hasMore: false,
    currentHole: null,
    selectedPid: null,
    quoteCid: null,
    quoteSpeaker: "",
    composeTag: "",
    composeFile: null,
    typingMap: {},
    desktopDismissed: false,
    citedCache: {},     // pid(string) -> brief object | null
    citedInflight: new Set(),
    user: null,         // { id, username, role } | null
    authMode: "login",  // "login" | "register"
    pendingAction: null,
    notifications: [],
    unreadCount: 0,
    reportTarget: null, // { target_type, pid, cid, label }
    reportReason: "广告引流",
    eventSource: null,
  };

  const isAdmin = () => !!(state.user && state.user.role === "admin");

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const el = {
    topbar: $("topbar"),
    brandBtn: $("brandBtn"),
    refreshBtn: $("refreshBtn"),
    searchForm: $("searchForm"),
    searchInput: $("searchInput"),
    searchClear: $("searchClear"),
    topComposeBtn: $("topComposeBtn"),
    notifBtn: $("notifBtn"),
    notifBadge: $("notifBadge"),
    authBtn: $("authBtn"),
    themeBtn: $("themeBtn"),
    themeIconMoon: $("themeIconMoon"),
    themeIconSun: $("themeIconSun"),
    workspace: $("workspace"),
    newBanner: $("newBanner"),
    feedList: $("feedList"),
    loadMoreBtn: $("loadMoreBtn"),
    godFooterBar: $("godFooterBar"),
    godFooterExit: $("godFooterExit"),
    composeFab: $("composeFab"),
    detailPane: $("detailPane"),
    threadView: $("threadView"),
    threadCloseBtn: $("threadCloseBtn"),
    desktopCloseBtn: $("desktopCloseBtn"),
    threadRefreshBtn: $("threadRefreshBtn"),
    threadPidTitle: $("threadPidTitle"),
    summonBtn: $("summonBtn"),
    threadMoreBtn: $("threadMoreBtn"),
    threadStarBtn: $("threadStarBtn"),
    threadStarNum: $("threadStarNum"),
    threadScroll: $("threadScroll"),
    threadBody: $("threadBody"),
    typingIndicator: $("typingIndicator"),
    typingText: $("typingText"),
    quotePreview: $("quotePreview"),
    quotePreviewText: $("quotePreviewText"),
    quoteCancelBtn: $("quoteCancelBtn"),
    replyDock: $("replyDock"),
    guestDock: $("guestDock"),
    guestLoginBtn: $("guestLoginBtn"),
    archiveDock: $("archiveDock"),
    replyForm: $("replyForm"),
    replyInput: $("replyInput"),
    replySendBtn: $("replySendBtn"),
    composeOverlay: $("composeOverlay"),
    composeBackdrop: $("composeBackdrop"),
    composeCancelBtn: $("composeCancelBtn"),
    composeSubmitBtn: $("composeSubmitBtn"),
    composeText: $("composeText"),
    composeFile: $("composeFile"),
    composeImgWrap: $("composeImgWrap"),
    composeImgPreview: $("composeImgPreview"),
    composeImgRemove: $("composeImgRemove"),
    composeCounter: $("composeCounter"),
    composeTags: $("composeTags"),
    authOverlay: $("authOverlay"),
    authBackdrop: $("authBackdrop"),
    authCloseBtn: $("authCloseBtn"),
    authTabLogin: $("authTabLogin"),
    authTabRegister: $("authTabRegister"),
    authForm: $("authForm"),
    authUsername: $("authUsername"),
    authPassword: $("authPassword"),
    authConfirmWrap: $("authConfirmWrap"),
    authConfirm: $("authConfirm"),
    authError: $("authError"),
    authSubmitBtn: $("authSubmitBtn"),
    accountOverlay: $("accountOverlay"),
    accountBackdrop: $("accountBackdrop"),
    accountCloseBtn: $("accountCloseBtn"),
    accountUsername: $("accountUsername"),
    accountRoleBadge: $("accountRoleBadge"),
    changePwdForm: $("changePwdForm"),
    oldPwdInput: $("oldPwdInput"),
    newPwdInput: $("newPwdInput"),
    pwdError: $("pwdError"),
    changePwdBtn: $("changePwdBtn"),
    logoutBtn: $("logoutBtn"),
    actionMenu: $("actionMenu"),
    reportOverlay: $("reportOverlay"),
    reportBackdrop: $("reportBackdrop"),
    reportCloseBtn: $("reportCloseBtn"),
    reportModalTitle: $("reportModalTitle"),
    reportForm: $("reportForm"),
    reportReasons: $("reportReasons"),
    reportDetail: $("reportDetail"),
    reportError: $("reportError"),
    reportSubmitBtn: $("reportSubmitBtn"),
    notifOverlay: $("notifOverlay"),
    notifBackdrop: $("notifBackdrop"),
    notifCloseBtn: $("notifCloseBtn"),
    notifReadAllBtn: $("notifReadAllBtn"),
    notifList: $("notifList"),
    lightbox: $("lightbox"),
    lightboxImg: $("lightboxImg"),
    toast: $("toast"),
  };

  let toastTimer = null;
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add("hidden"), 2200);
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Safari-safe extraction of #pid (5-8 digits) and bare 7-digit hole numbers
  function extractCandidatePids(str, selfPid = 0) {
    if (!str) return [];
    const s = String(str);
    const out = [];
    const seen = new Set();
    const re = /#(\d{5,8})|(^|[^0-9A-Za-z.#/_:-])(\d{7})(?!\d)/g;
    let m;
    while ((m = re.exec(s)) !== null) {
      const numStr = m[1] || m[3];
      if (!numStr) continue;
      const pid = Number(numStr);
      if (pid && pid !== selfPid && !seen.has(pid)) {
        seen.add(pid);
        out.push(pid);
      }
    }
    return out;
  }

  function linkifyText(str, selfPid = 0) {
    const safe = escapeHtml(str);
    return safe.replace(
      /#(\d{5,8})|#([^\s#\n\r,，。！？!?：:；;、()（）【】\[\]<>&quot;]{1,20})|(^|[^0-9A-Za-z.#/_:-])(\d{7})(?!\d)/g,
      (full, hashNum, hashTag, prefix, bareNum) => {
        if (hashNum) {
          return `<a href="#hole/${hashNum}" class="pid-link" data-jump-pid="${hashNum}">#${hashNum}</a>`;
        }
        if (hashTag) {
          return `<a href="javascript:void(0)" class="inline-hashtag" data-search-tag="${hashTag}">#${hashTag}</a>`;
        }
        const p = Number(bareNum);
        if (p && p !== selfPid && state.citedCache[String(p)]) {
          return `${prefix}<a href="#hole/${bareNum}" class="pid-link" data-jump-pid="${bareNum}">${bareNum}</a>`;
        }
        return full;
      }
    );
  }

  function renderCitedCards(str, selfPid = 0, maxCards = 3, compact = false) {
    const pids = extractCandidatePids(str, selfPid);
    const cards = [];
    for (const p of pids) {
      const info = state.citedCache[String(p)];
      if (!info) continue;
      const badge = info.is_archive
        ? `<span class="cited-badge archive">历史神洞</span>`
        : info.tag
          ? `<span class="cited-badge">${escapeHtml(info.tag)}</span>`
          : "";
      const txt = info.text ? escapeHtml(info.text) : (info.image_url ? "[图片树洞]" : "");
      cards.push(`
        <div class="cited-card" data-jump-pid="${info.pid}" role="button" tabindex="0" title="点击查看 #${info.pid}">
          <div class="cited-card-main">
            <div class="cited-card-head">
              <span class="cited-pid">#${info.pid}</span>
              ${badge}
              <span class="cited-stats">☆ ${info.likenum} · 💬 ${info.reply_count}</span>
            </div>
            <div class="cited-card-text">${txt}</div>
          </div>
          ${info.image_url ? `<img class="cited-thumb" src="${escapeHtml(info.image_url)}" loading="lazy" alt="引用配图" />` : ""}
        </div>`);
      if (cards.length >= maxCards) break;
    }
    if (!cards.length) return "";
    return `<div class="cited-holes ${compact ? "compact" : ""}">${cards.join("")}</div>`;
  }

  async function resolveCitations(items) {
    // items: array of { text, selfPid }
    const need = [];
    const seen = new Set();
    for (const it of items) {
      for (const pid of extractCandidatePids(it.text, it.selfPid || 0)) {
        const key = String(pid);
        if (!(key in state.citedCache) && !state.citedInflight.has(key) && !seen.has(key)) {
          seen.add(key);
          need.push(pid);
        }
      }
    }
    if (!need.length) return;

    const batch = need.slice(0, 30);
    batch.forEach((p) => state.citedInflight.add(String(p)));
    try {
      const data = await api(`/api/holes/brief?pids=${batch.join(",")}`);
      const found = (data && data.items) || {};
      let anyHit = false;
      for (const p of batch) {
        const key = String(p);
        if (found[key]) {
          state.citedCache[key] = found[key];
          anyHit = true;
        } else {
          state.citedCache[key] = null;
        }
      }
      if (anyHit) {
        renderFeed();
        if (state.currentHole) renderThread(state.currentHole);
      }
    } catch (_) {
      // Allow retry later on transient network error
    } finally {
      batch.forEach((p) => state.citedInflight.delete(String(p)));
    }
  }

  function formatRelTime(ts) {
    const diff = Math.max(0, Math.floor(Date.now() / 1000 - ts));
    if (diff < 30) return "刚刚";
    if (diff < 3600) return `${Math.floor(diff / 60)}分钟前`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}小时前`;
    const d = new Date(ts * 1000);
    const pad = (n) => String(n).padStart(2, "0");
    return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function formatFullTime(ts) {
    const d = new Date(ts * 1000);
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function updateHeaderHeightVar() {
    if (!el.topbar) return;
    const h = Math.ceil(el.topbar.getBoundingClientRect().height);
    if (h > 40) {
      document.documentElement.style.setProperty("--topbar-total-h", `${h}px`);
    }
  }

  async function api(path, opts = {}) {
    const headers = Object.assign({ "X-Session-Id": sessionId }, opts.headers || {});
    const res = await fetch(path, Object.assign({ credentials: "same-origin" }, opts, { headers }));
    if (!res.ok) {
      let detail = `请求失败 (${res.status})`;
      try {
        const j = await res.json();
        if (j.detail) detail = j.detail;
      } catch (_) {}
      const err = new Error(detail);
      err.status = res.status;
      throw err;
    }
    return res.json();
  }

  // ==================== Auth & Account UI ====================
  function lockModalScroll() {
    const sbw = Math.max(0, window.innerWidth - document.documentElement.clientWidth);
    document.documentElement.style.setProperty("--sbw", `${sbw}px`);
    document.body.classList.add("modal-open");
  }

  function unlockModalScroll() {
    const anyOpen =
      !el.composeOverlay.classList.contains("hidden") ||
      !el.authOverlay.classList.contains("hidden") ||
      !el.accountOverlay.classList.contains("hidden") ||
      !el.reportOverlay.classList.contains("hidden") ||
      !el.notifOverlay.classList.contains("hidden");
    if (!anyOpen) {
      document.body.classList.remove("modal-open");
      document.documentElement.style.setProperty("--sbw", "0px");
    }
  }

  function syncAccountModalInfo() {
    if (el.accountUsername && state.user) {
      el.accountUsername.textContent = state.user.username;
      el.accountRoleBadge.textContent = isAdmin() ? "管理员" : "普通用户";
      el.accountRoleBadge.classList.toggle("admin", isAdmin());
    }
  }

  function updateNotifBadge() {
    if (!el.notifBtn || !el.notifBadge) return;
    el.notifBtn.classList.toggle("hidden", !state.user);
    if (state.user && state.unreadCount > 0) {
      el.notifBadge.textContent = state.unreadCount > 99 ? "99+" : String(state.unreadCount);
      el.notifBadge.classList.remove("hidden");
    } else {
      el.notifBadge.classList.add("hidden");
    }
  }

  async function loadNotifications() {
    if (!state.user) {
      state.notifications = [];
      state.unreadCount = 0;
      updateNotifBadge();
      return;
    }
    try {
      const data = await api("/api/notifications");
      state.notifications = data.items || [];
      state.unreadCount = Number(data.unread_count || 0);
      updateNotifBadge();
      if (!el.notifOverlay.classList.contains("hidden")) {
        renderNotifications();
      }
    } catch (_) {}
  }

  function renderNotifications() {
    if (!state.notifications.length) {
      el.notifList.innerHTML = `<div class="empty-state">暂无通知</div>`;
      return;
    }
    const typeLabelMap = { reply: "回复", admin_delete: "删除通知", report: "举报" };
    el.notifList.innerHTML = state.notifications
      .map((n) => {
        const lbl = typeLabelMap[n.ntype] || "通知";
        const isReport = n.ntype === "report";
        const adminBtns =
          isReport && isAdmin()
            ? `<div class="notif-actions">
                ${n.pid ? `<button type="button" class="notif-act-btn" data-notif-jump="${n.pid}" data-notif-id="${n.id}">查看原洞</button>` : ""}
                ${
                  n.cid
                    ? `<button type="button" class="notif-act-btn danger" data-notif-del-cid="${n.cid}" data-notif-id="${n.id}">删除该评论</button>`
                    : n.pid
                      ? `<button type="button" class="notif-act-btn danger" data-notif-del-pid="${n.pid}" data-notif-id="${n.id}">删除该树洞</button>`
                      : ""
                }
              </div>`
            : "";
        return `
        <div class="notif-item ${n.is_read ? "" : "unread"}" data-notif-item="${n.id}" data-notif-pid="${n.pid || ""}">
          <div class="notif-item-head">
            <div class="notif-head-left">
              ${n.is_read ? "" : '<span class="notif-dot"></span>'}
              <span class="notif-type-tag ${escapeHtml(n.ntype)}">${lbl}</span>
            </div>
            <span class="time-txt">${formatRelTime(n.created_at)}</span>
          </div>
          <div class="notif-title">${escapeHtml(n.title)}</div>
          ${n.body ? `<div class="notif-body">${escapeHtml(n.body)}</div>` : ""}
          ${adminBtns}
        </div>`;
      })
      .join("");
  }

  async function openNotifModal() {
    if (!state.user) {
      openAuthModal("login");
      return;
    }
    lockModalScroll();
    el.notifOverlay.classList.remove("hidden");
    el.notifOverlay.setAttribute("aria-hidden", "false");
    renderNotifications();
    await loadNotifications();
  }

  function closeNotifModal() {
    el.notifOverlay.classList.add("hidden");
    el.notifOverlay.setAttribute("aria-hidden", "true");
    unlockModalScroll();
  }

  // ==================== Three-Dot Context Menu & Report Modal ====================
  function closeActionMenu() {
    if (el.actionMenu) {
      el.actionMenu.classList.add("hidden");
      el.actionMenu.innerHTML = "";
    }
  }

  function openActionMenu(anchorEl, items) {
    if (!items.length) return;
    el.actionMenu.innerHTML = items
      .map(
        (it, i) =>
          `<button type="button" class="action-menu-item ${it.danger ? "danger" : ""}" data-menu-idx="${i}" role="menuitem">${escapeHtml(it.label)}</button>`
      )
      .join("");
    el.actionMenu._handlers = items.map((it) => it.onClick);
    el.actionMenu.classList.remove("hidden");

    const rect = anchorEl.getBoundingClientRect();
    const mw = el.actionMenu.offsetWidth || 130;
    const mh = el.actionMenu.offsetHeight || 90;
    let left = rect.right - mw;
    let top = rect.bottom + 4;
    if (left < 8) left = 8;
    if (left + mw > window.innerWidth - 8) left = window.innerWidth - mw - 8;
    if (top + mh > window.innerHeight - 12) top = Math.max(8, rect.top - mh - 4);
    el.actionMenu.style.left = `${Math.round(left)}px`;
    el.actionMenu.style.top = `${Math.round(top)}px`;
  }

  function openHoleMoreMenu(anchorEl, pid, isMine, isHot = false) {
    const items = [];
    if (isAdmin()) {
      items.push({
        label: isHot ? "取消火热标记" : "🔥 标记火热（热榜提前）",
        onClick: () => toggleHoleHot(pid),
      });
    }
    if (isMine || isAdmin()) {
      items.push({
        label: isMine ? "删除我的树洞" : "管理员删除树洞",
        danger: true,
        onClick: () => deleteHoleWithConfirm(pid, isMine),
      });
    }
    if (!isMine) {
      items.push({
        label: "举报树洞",
        onClick: () =>
          requireLogin(
            () => openReportModal({ target_type: "hole", pid, cid: null, label: `树洞 #${pid}` }),
            "请先登录后再举报"
          ),
      });
    }
    items.push({
      label: `复制 #${pid}`,
      onClick: () => {
        if (navigator.clipboard) navigator.clipboard.writeText(`#${pid}`).catch(() => {});
        showToast(`已复制 #${pid}`);
      },
    });
    openActionMenu(anchorEl, items);
  }

  async function toggleHoleHot(pid) {
    try {
      const res = await api(`/api/holes/${pid}/hot`, { method: "POST" });
      applyHotUpdate(pid, res.is_hot);
      showToast(res.is_hot ? `已标记 #${pid} 为火热，热榜将优先展示` : `已取消 #${pid} 的火热标记`);
    } catch (err) {
      showToast(err.message || "操作失败");
    }
  }

  function applyHotUpdate(pid, isHot) {
    const h = state.holes.find((x) => x.pid === pid);
    if (h) h.is_hot = isHot ? 1 : 0;
    if (state.currentHole && state.currentHole.pid === pid) {
      state.currentHole.is_hot = isHot ? 1 : 0;
      renderThread(state.currentHole);
    }
    if (state.mode === "hot") {
      loadFeed(false);
    } else {
      renderFeed();
    }
  }

  function openCommentMoreMenu(anchorEl, pid, cid, speaker, floorNo, isMine) {
    const items = [];
    if (isMine || isAdmin()) {
      items.push({
        label: isMine ? "删除我的评论" : "管理员删除评论",
        danger: true,
        onClick: () => deleteCommentWithConfirm(cid, speaker, floorNo, isMine),
      });
    }
    if (!isMine) {
      items.push({
        label: "举报评论",
        onClick: () =>
          requireLogin(
            () => openReportModal({ target_type: "comment", pid, cid, label: `#${pid} #${floorNo} [${speaker}]` }),
            "请先登录后再举报"
          ),
      });
    }
    openActionMenu(anchorEl, items);
  }

  function openReportModal(target) {
    state.reportTarget = target;
    state.reportReason = "广告引流";
    el.reportModalTitle.textContent = `举报 ${target.label}`;
    el.reportDetail.value = "";
    el.reportError.classList.add("hidden");
    el.reportReasons.querySelectorAll(".tag-chip").forEach((b) => {
      b.classList.toggle("active", b.dataset.reason === state.reportReason);
    });
    lockModalScroll();
    el.reportOverlay.classList.remove("hidden");
    el.reportOverlay.setAttribute("aria-hidden", "false");
  }

  function closeReportModal() {
    el.reportOverlay.classList.add("hidden");
    el.reportOverlay.setAttribute("aria-hidden", "true");
    unlockModalScroll();
  }

  function updateAuthUI(rerenderContent = true) {
    if (el.authBtn) {
      el.authBtn.classList.toggle("logged-in", !!state.user);
      if (state.user) {
        el.authBtn.title = `当前账号：${state.user.username}${isAdmin() ? "（管理员）" : ""}`;
      } else {
        el.authBtn.title = "登录 / 注册";
      }
    }
    syncAccountModalInfo();
    updateNotifBadge();
    if (rerenderContent) {
      renderFeed();
      if (state.currentHole) renderThread(state.currentHole);
    }
  }

  async function loadCurrentUser() {
    try {
      const data = await api("/api/auth/me");
      state.user = data.user || null;
    } catch (_) {
      state.user = null;
    }
    updateAuthUI(false);
    if (state.user) {
      loadNotifications();
    }
  }

  function setAuthMode(mode) {
    state.authMode = mode === "register" ? "register" : "login";
    const isReg = state.authMode === "register";
    el.authTabLogin.classList.toggle("active", !isReg);
    el.authTabRegister.classList.toggle("active", isReg);
    el.authConfirmWrap.classList.toggle("hidden", !isReg);
    el.authConfirm.required = isReg;
    el.authPassword.setAttribute("autocomplete", isReg ? "new-password" : "current-password");
    el.authSubmitBtn.textContent = isReg ? "注册并登录" : "登录";
    el.authError.classList.add("hidden");
  }

  function openAuthModal(mode = "login", pendingFn = null) {
    state.pendingAction = pendingFn;
    setAuthMode(mode);
    el.authError.classList.add("hidden");
    el.authPassword.value = "";
    el.authConfirm.value = "";
    lockModalScroll();
    el.authOverlay.classList.remove("hidden");
    el.authOverlay.setAttribute("aria-hidden", "false");
    if (isDesktop()) {
      el.authUsername.focus({ preventScroll: true });
    }
  }

  function closeAuthModal() {
    el.authOverlay.classList.add("hidden");
    el.authOverlay.setAttribute("aria-hidden", "true");
    unlockModalScroll();
  }

  function openAccountModal() {
    if (!state.user) {
      openAuthModal("login");
      return;
    }
    el.oldPwdInput.value = "";
    el.newPwdInput.value = "";
    el.pwdError.classList.add("hidden");
    syncAccountModalInfo();
    lockModalScroll();
    el.accountOverlay.classList.remove("hidden");
    el.accountOverlay.setAttribute("aria-hidden", "false");
  }

  function closeAccountModal() {
    el.accountOverlay.classList.add("hidden");
    el.accountOverlay.setAttribute("aria-hidden", "true");
    unlockModalScroll();
  }

  function requireLogin(actionFn, hint = "请先登录后再操作") {
    if (state.user) {
      actionFn();
      return true;
    }
    showToast(hint);
    openAuthModal("login", actionFn);
    return false;
  }

  async function deleteHoleWithConfirm(pid, isMine = false) {
    if (!isMine && !isAdmin()) return;
    if (!window.confirm(`确定永久删除树洞 #${pid} 及其全部回复吗？`)) return;
    try {
      await api(`/api/holes/${pid}`, { method: "DELETE" });
      state.holes = state.holes.filter((h) => h.pid !== pid);
      delete state.citedCache[String(pid)];
      if (state.currentHole && state.currentHole.pid === pid) {
        closeHole(true);
      }
      renderFeed();
      showToast(`已删除树洞 #${pid}`);
    } catch (err) {
      showToast(err.message);
    }
  }

  async function deleteCommentWithConfirm(cid, speakerName, floorNo, isMine = false) {
    if (!isMine && !isAdmin()) return;
    if (!window.confirm(`确定删除 #${floorNo} [${speakerName}] 这条评论吗？`)) return;
    try {
      const res = await api(`/api/comments/${cid}`, { method: "DELETE" });
      applyDeletedComment(res.pid, cid, res.reply_count);
      showToast(`已删除 #${floorNo} 评论`);
    } catch (err) {
      showToast(err.message);
    }
  }

  function applyDeletedComment(pid, cid, replyCount) {
    const cardHole = state.holes.find((h) => h.pid === pid);
    if (cardHole) {
      cardHole.reply_count = replyCount;
      cardHole.preview_comments = (cardHole.preview_comments || []).filter((c) => c.cid !== cid);
      renderFeed();
    }
    if (state.currentHole && state.currentHole.pid === pid) {
      state.currentHole.comments = (state.currentHole.comments || []).filter((c) => c.cid !== cid);
      state.currentHole.reply_count = replyCount;
      renderThread(state.currentHole);
    }
  }

  function spinBtn(btn) {
    if (!btn) return;
    btn.classList.remove("spinning");
    void btn.offsetWidth;
    btn.classList.add("spinning");
    setTimeout(() => btn.classList.remove("spinning"), 600);
  }

  // ==================== Theme, Mode Sync & Hidden God Mode ====================
  function applyTheme() {
    document.documentElement.classList.toggle("dark", state.darkMode);
    el.themeIconMoon.classList.toggle("hidden", state.darkMode);
    el.themeIconSun.classList.toggle("hidden", !state.darkMode);
    if (el.themeBtn) el.themeBtn.title = state.darkMode ? "切换日间模式" : "切换夜间模式";
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.setAttribute("content", state.darkMode ? "#540b0e" : "#9B0000");
  }

  function syncModeButtons() {
    document.querySelectorAll(".sort-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === state.mode);
    });
  }

  function setMode(newMode) {
    state.mode = newMode;
    syncModeButtons();
    loadFeed(false);
  }

  function applyGodMode() {
    if (el.godFooterBar) el.godFooterBar.classList.toggle("hidden", !state.godMode);
    if (el.summonBtn) el.summonBtn.classList.toggle("hidden", !state.godMode);
    renderFeed();
    if (state.currentHole) renderThread(state.currentHole);
  }

  function toggleGodMode(forceValue) {
    const next = typeof forceValue === "boolean" ? forceValue : !state.godMode;
    state.godMode = next;
    localStorage.setItem("pku_th_god", next ? "1" : "0");
    applyGodMode();
    showToast(next ? "已开启透视" : "已关闭透视");
  }

  function renderIdentityTag(obj) {
    if (!state.godMode) return "";
    if (obj.author_type === "human") {
      return `<span class="human-reveal">人类洞友</span>`;
    }
    if (obj.bot_meta) {
      return `<span class="bot-reveal">${escapeHtml(obj.bot_meta.avatar)} ${escapeHtml(obj.bot_meta.codename)}</span>`;
    }
    return "";
  }

  // ==================== Meta & Tags ====================
  async function loadMeta() {
    try {
      const data = await api("/api/meta");
      state.tags = data.tags || [];
      renderComposeTags();
      updateHeaderHeightVar();
    } catch (_) {}
  }

  function renderComposeTags() {
    el.composeTags.innerHTML = state.tags
      .map(
        (t) =>
          `<button type="button" class="tag-chip ${state.composeTag === t ? "active" : ""}" data-ctag="${escapeHtml(t)}">#${escapeHtml(t)}</button>`
      )
      .join("");
  }

  // ==================== Feed Loading & Rendering ====================
  async function loadFeed(append = false) {
    if (!append) {
      state.offset = 0;
      el.newBanner.classList.add("hidden");
    }
    const params = new URLSearchParams();
    const sortVal = state.mode === "hot" ? "hot" : state.mode === "active" ? "active" : "latest";
    params.set("sort", sortVal);
    if (state.mode === "starred") params.set("only_starred", "true");
    if (state.mode === "image") params.set("only_image", "true");
    if (state.tag && state.tag !== "全部") params.set("tag", state.tag);
    if (state.q) params.set("q", state.q);
    params.set("limit", String(state.limit));
    params.set("offset", String(state.offset));

    try {
      const data = await api(`/api/holes?${params.toString()}`);
      const list = data.holes || [];
      if (append) {
        const seen = new Set(state.holes.map((h) => h.pid));
        for (const h of list) if (!seen.has(h.pid)) state.holes.push(h);
      } else {
        state.holes = list;
      }
      for (const h of list) {
        if (h.typing_count) state.typingMap[h.pid] = h.typing_count;
        // Pre-populate citation cache with holes already in feed!
        state.citedCache[String(h.pid)] = {
          pid: h.pid,
          created_at: h.created_at,
          text: (h.text || "").slice(0, 260),
          tag: h.tag || "",
          image_url: h.image_url || "",
          likenum: h.likenum || 0,
          reply_count: h.reply_count || 0,
          is_archive: false,
        };
      }
      state.hasMore = list.length >= state.limit;
      el.loadMoreBtn.classList.toggle("hidden", !state.hasMore);
      renderFeed();
      resolveCitations(
        list.flatMap((h) => [
          { text: h.text, selfPid: h.pid },
          ...(h.preview_comments || []).map((c) => ({ text: c.text, selfPid: h.pid })),
        ])
      );
    } catch (e) {
      showToast(e.message);
    }
  }

  function renderFeed() {
    if (!state.holes.length) {
      if (state.mode === "starred" && !state.user) {
        el.feedList.innerHTML = `<div class="empty-state">登录后查看你的关注列表 <button type="button" class="flat-btn primary" id="emptyLoginBtn" style="margin-left:8px">登录 / 注册</button></div>`;
        const b = $("emptyLoginBtn");
        if (b) b.addEventListener("click", () => openAuthModal("login"));
        return;
      }
      el.feedList.innerHTML = `<div class="empty-state">暂无匹配的树洞，点「+ 发表」开启新话题吧</div>`;
      return;
    }

    el.feedList.innerHTML = state.holes
      .map((h) => {
        const previews = (h.preview_comments || [])
          .map((c) => {
            const isLz = !!c.is_lz;
            const hue = getSpeakerHue(c.speaker_name, isLz);
            const spClass = isLz ? "preview-speaker lz" : "preview-speaker";
            const re = c.quote_speaker ? `<span class="preview-re">Re ${escapeHtml(c.quote_speaker)}:</span>` : "";
            return `<div class="preview-row ${isLz ? "is-lz" : ""}" style="--floor-h:${hue}"><span class="${spClass}">[${escapeHtml(c.speaker_name)}]</span>${re}${renderIdentityTag(c)} ${escapeHtml(c.text)}</div>`;
          })
          .join("");

        const typing = state.typingMap[h.pid] || h.typing_count || 0;
        const typingHtml =
          typing > 0
            ? `<div class="card-typing-badge"><span class="typing-dots"><i></i><i></i><i></i></span> 有洞友正在回复...</div>`
            : "";

        const isSel = state.selectedPid === h.pid;

        return `
        <article class="hole-card ${isSel ? "selected" : ""}" data-pid="${h.pid}">
          <div class="hole-meta">
            <div class="hole-meta-left">
              <span class="pid-code">#${h.pid}</span>
              ${h.is_pinned ? '<span class="pin-badge">置顶</span>' : ""}
              ${h.is_hot ? '<span class="hot-badge">🔥 火热</span>' : ""}
              <span class="time-txt">${formatRelTime(h.created_at)}</span>
              ${h.tag ? `<span class="tag-pill">${escapeHtml(h.tag)}</span>` : ""}
              ${renderIdentityTag(h)}
            </div>
            <div class="hole-meta-right">
              <button type="button" class="stat-btn ${h.starred ? "starred" : ""}" data-star-pid="${h.pid}" aria-label="关注">
                <span>${h.starred ? "★" : "☆"}</span><span>${h.likenum}</span>
              </button>
              <span class="stat-btn" aria-label="回复数">
                <svg class="stat-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
                </svg>
                <span>${h.reply_count}</span>
              </span>
              <button type="button" class="more-btn" data-more-hole="${h.pid}" data-is-mine="${h.is_mine ? "1" : "0"}" data-is-hot="${h.is_hot ? "1" : "0"}" title="更多操作" aria-label="更多操作">⋯</button>
            </div>
          </div>
          ${h.text ? `<div class="hole-text">${linkifyText(h.text, h.pid)}</div>` : ""}
          ${h.text ? renderCitedCards(h.text, h.pid, 2, true) : ""}
          ${h.image_url ? `<div class="hole-img-box"><img src="${escapeHtml(h.image_url)}" loading="lazy" alt="树洞配图" /></div>` : ""}
          ${previews ? `<div class="card-previews">${previews}</div>` : ""}
          ${typingHtml}
        </article>`;
      })
      .join("");
  }

  // ==================== Thread Detail View (Desktop Split-Pane & Mobile Sheet) ====================
  function updateSelectedHighlight() {
    document.querySelectorAll(".hole-card").forEach((card) => {
      card.classList.toggle("selected", Number(card.dataset.pid) === state.selectedPid);
    });
  }

  let closeThreadTimer = null;

  async function openHole(pid, historyMode = "push") {
    clearTimeout(closeThreadTimer);
    state.selectedPid = pid;
    state.desktopDismissed = false;
    updateSelectedHighlight();

    el.threadView.classList.remove("hidden");
    el.detailPane.classList.add("open");
    if (el.workspace) el.workspace.classList.add("has-thread");
    if (!isDesktop()) {
      document.body.classList.add("mobile-thread-open");
    }

    el.threadPidTitle.textContent = `#${pid}`;
    el.threadBody.innerHTML = `<div class="skeleton-card"></div><div class="skeleton-card" style="margin-top:6px"></div>`;
    clearQuote();

    if (historyMode === "push" && location.hash !== `#hole/${pid}`) {
      history.pushState({ pid }, "", `#hole/${pid}`);
    } else if (historyMode === "replace" && location.hash !== `#hole/${pid}`) {
      history.replaceState({ pid }, "", `#hole/${pid}`);
    }

    try {
      const hole = await api(`/api/holes/${pid}`);
      if (state.selectedPid !== pid) return;
      state.currentHole = hole;
      state.typingMap[pid] = hole.typing_count || 0;
      state.citedCache[String(hole.pid)] = {
        pid: hole.pid,
        created_at: hole.created_at,
        text: (hole.text || "").slice(0, 260),
        tag: hole.tag || "",
        image_url: hole.image_url || "",
        likenum: hole.likenum || 0,
        reply_count: hole.reply_count || 0,
        is_archive: !!hole.is_archive,
      };
      renderThread(hole);
      updateTypingUI(pid);
      el.threadScroll.scrollTop = 0;
      resolveCitations([
        { text: hole.text, selfPid: hole.pid },
        ...(hole.comments || []).map((c) => ({ text: c.text, selfPid: hole.pid })),
      ]);
    } catch (e) {
      showToast(e.message);
      closeHole(false);
    }
  }

  function closeHole(updateHistory = true) {
    el.detailPane.classList.remove("open");
    if (el.workspace) el.workspace.classList.remove("has-thread");
    document.body.classList.remove("mobile-thread-open");
    state.currentHole = null;
    state.selectedPid = null;
    state.desktopDismissed = true;
    updateSelectedHighlight();
    clearQuote();

    clearTimeout(closeThreadTimer);
    if (isDesktop()) {
      // Wait for slide-out animation before hiding inner content so collapse stays silky
      closeThreadTimer = setTimeout(() => {
        if (!state.selectedPid) el.threadView.classList.add("hidden");
      }, 300);
    } else {
      el.threadView.classList.add("hidden");
    }

    if (updateHistory && location.hash.startsWith("#hole/")) {
      if (isDesktop()) {
        history.replaceState(null, "", location.pathname + location.search);
      } else {
        history.back();
      }
    }
  }

  function renderThread(hole) {
    const isArchive = !!hole.is_archive;
    const isLoggedIn = !!state.user;
    el.threadPidTitle.textContent = `#${hole.pid}`;
    el.threadStarBtn.classList.toggle("hidden", isArchive);
    if (el.summonBtn) el.summonBtn.classList.toggle("hidden", isArchive || !isLoggedIn || !state.godMode);
    if (el.threadMoreBtn) el.threadMoreBtn.classList.toggle("hidden", isArchive);
    if (el.replyDock) el.replyDock.classList.toggle("hidden", isArchive || !isLoggedIn);
    if (el.guestDock) el.guestDock.classList.toggle("hidden", isArchive || isLoggedIn);
    if (el.archiveDock) el.archiveDock.classList.toggle("hidden", !isArchive);
    el.threadStarBtn.classList.toggle("starred", !!hole.starred);
    el.threadStarBtn.innerHTML = `${hole.starred ? "★" : "☆"} <span id="threadStarNum">${hole.likenum}</span>`;

    const comments = hole.comments || [];
    const timeLabel = isArchive && hole.date ? escapeHtml(hole.date) : formatFullTime(hole.created_at);
    const opHtml = `
      <div class="detail-op-card">
        <div class="hole-meta">
          <div class="hole-meta-left">
            <span class="dz-inline-label">[洞主]</span>
            <span class="pid-code">#${hole.pid}</span>
            ${hole.is_hot ? '<span class="hot-badge">🔥 火热</span>' : ""}
            ${isArchive ? '<span class="cited-badge archive">历史神洞存档</span>' : ""}
            ${hole.tag ? `<span class="tag-pill">${escapeHtml(hole.tag)}</span>` : ""}
            ${renderIdentityTag(hole)}
          </div>
          <span class="time-txt">${timeLabel}</span>
        </div>
        ${hole.text ? `<div class="hole-text">${linkifyText(hole.text, hole.pid)}</div>` : ""}
        ${hole.text ? renderCitedCards(hole.text, hole.pid, 3, false) : ""}
        ${hole.image_url ? `<div class="detail-img-box"><img src="${escapeHtml(hole.image_url)}" data-lightbox="${escapeHtml(hole.image_url)}" alt="树洞大图" /></div>` : ""}
      </div>
      <div class="comments-section-title">
        <span>${isArchive ? `历史记录：★ ${hole.likenum} · 💬 ${hole.reply_count}` : `共 ${comments.length} 条回复`}</span>
        <span>${isArchive ? "只读存档" : "点击楼层可 Re 引用"}</span>
      </div>
    `;

    const commentsHtml = isArchive
      ? ""
      : comments.length
      ? comments
          .map((c) => {
            const isLz = !!c.is_lz;
            const hue = getSpeakerHue(c.speaker_name, isLz);
            const rePart = c.quote_speaker
              ? `<span class="re-target">Re ${escapeHtml(c.quote_speaker)}:</span>`
              : "";
            const quoteRef =
              c.quote_speaker && c.quote_text
                ? `<div class="quote-ref" data-toggle-quote="1" title="点击展开/收起引用原文">↳ ${escapeHtml(c.quote_speaker)}: ${escapeHtml(c.quote_text)}</div>`
                : "";
            const citedHtml = renderCitedCards(c.text, hole.pid, 2, true);
            return `
          <div class="comment-card ${isLz ? "is-lz" : ""}" style="--floor-h:${hue}" data-quote-cid="${c.cid}" data-quote-speaker="${escapeHtml(c.speaker_name)}" data-quote-text="${escapeHtml(c.text.slice(0, 48))}">
            <div class="comment-head">
              <div class="comment-head-left">
                <span class="floor-num">#${c.floor_no}</span>
                <span class="time-txt">${formatRelTime(c.created_at)}</span>
                ${renderIdentityTag(c)}
              </div>
              <div class="comment-head-right">
                <button type="button" class="more-btn" data-more-comment="${c.cid}" data-c-pid="${hole.pid}" data-c-speaker="${escapeHtml(c.speaker_name)}" data-c-floor="${c.floor_no}" data-c-mine="${c.is_mine ? "1" : "0"}" title="更多操作" aria-label="更多操作">⋯</button>
                <span class="comment-re-hint">Re</span>
              </div>
            </div>
            <div class="comment-body"><span class="speaker-bracket">[${escapeHtml(c.speaker_name)}]</span>${rePart}${linkifyText(c.text, hole.pid)}</div>
            ${citedHtml}
            ${quoteRef}
          </div>`;
          })
          .join("")
      : `<div class="empty-state">还没有回复，来抢沙发吧～</div>`;

    el.threadBody.innerHTML = opHtml + commentsHtml;
  }

  function updateTypingUI(pid) {
    if (!state.currentHole || state.currentHole.pid !== pid) return;
    const cnt = state.typingMap[pid] || 0;
    el.typingIndicator.classList.toggle("hidden", cnt <= 0);
    if (cnt > 0) {
      el.typingText.textContent = "有洞友正在回复...";
    }
  }

  function setQuote(cid, speaker, text) {
    state.quoteCid = cid;
    state.quoteSpeaker = speaker;
    el.quotePreviewText.textContent = `Re ${speaker}: ${text}`;
    el.quotePreview.classList.remove("hidden");
    el.replyInput.placeholder = `Re ${speaker}...`;
    el.replyInput.focus();
  }

  function clearQuote() {
    state.quoteCid = null;
    state.quoteSpeaker = "";
    el.quotePreview.classList.add("hidden");
    el.replyInput.placeholder = "点击楼层可 Re，写下回复...";
  }

  // ==================== Compose Modal ====================
  function openCompose() {
    lockModalScroll();
    el.composeOverlay.classList.remove("hidden");
    el.composeOverlay.setAttribute("aria-hidden", "false");
    if (isDesktop()) {
      el.composeText.focus({ preventScroll: true });
    }
  }

  function closeCompose() {
    el.composeOverlay.classList.add("hidden");
    el.composeOverlay.setAttribute("aria-hidden", "true");
    unlockModalScroll();
  }

  function clearComposeForm() {
    el.composeText.value = "";
    el.composeCounter.textContent = "0 / 2000";
    state.composeTag = "";
    state.composeFile = null;
    el.composeFile.value = "";
    el.composeImgWrap.classList.add("hidden");
    el.composeImgPreview.src = "";
    renderComposeTags();
  }

  async function compressImageIfNeeded(file) {
    if (!file || !file.type.startsWith("image/")) return file;
    return new Promise((resolve) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        URL.revokeObjectURL(url);
        const maxSide = 1280;
        let w = img.width;
        let h = img.height;
        if (w > maxSide || h > maxSide) {
          const ratio = Math.min(maxSide / w, maxSide / h);
          w = Math.round(w * ratio);
          h = Math.round(h * ratio);
        }
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, w, h);
        canvas.toBlob(
          (blob) => {
            if (blob) {
              resolve(new File([blob], "upload.jpg", { type: "image/jpeg" }));
            } else {
              resolve(file);
            }
          },
          "image/jpeg",
          0.86
        );
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        resolve(file);
      };
      img.src = url;
    });
  }

  // ==================== Real-time SSE ====================
  function connectSSE() {
    if (state.eventSource) {
      try { state.eventSource.close(); } catch (_) {}
      state.eventSource = null;
    }
    const es = new EventSource("/api/events");
    state.eventSource = es;

    es.addEventListener("new_hole", (ev) => {
      try {
        const { hole } = JSON.parse(ev.data);
        if (!hole) return;
        const exists = state.holes.some((h) => h.pid === hole.pid);
        if (!exists && state.mode === "latest" && !state.q && (state.tag === "全部" || state.tag === hole.tag)) {
          if (window.scrollY < 160) {
            state.holes.unshift(hole);
            renderFeed();
            resolveCitations([{ text: hole.text, selfPid: hole.pid }]);
          } else {
            el.newBanner.classList.remove("hidden");
          }
        }
      } catch (_) {}
    });

    es.addEventListener("new_comment", (ev) => {
      try {
        const { pid, comment } = JSON.parse(ev.data);
        const cardHole = state.holes.find((h) => h.pid === pid);
        if (cardHole) {
          const existing = (cardHole.preview_comments || []).some((c) => c.cid === comment.cid);
          if (!existing) {
            cardHole.reply_count = Math.max(cardHole.reply_count + 1, comment.floor_no);
            cardHole.preview_comments = cardHole.preview_comments || [];
            if (cardHole.preview_comments.length < 2) {
              cardHole.preview_comments.push(comment);
            }
            renderFeed();
          }
        }
        if (state.currentHole && state.currentHole.pid === pid) {
          const already = (state.currentHole.comments || []).some((c) => c.cid === comment.cid);
          if (!already) {
            state.currentHole.comments.push(comment);
            state.currentHole.reply_count = state.currentHole.comments.length;
            const nearBottom =
              el.threadScroll.scrollHeight - el.threadScroll.scrollTop - el.threadScroll.clientHeight < 140;
            renderThread(state.currentHole);
            if (nearBottom) {
              el.threadScroll.scrollTop = el.threadScroll.scrollHeight;
            }
            resolveCitations([{ text: comment.text, selfPid: pid }]);
          }
        }
      } catch (_) {}
    });

    es.addEventListener("typing", (ev) => {
      try {
        const { pid, count } = JSON.parse(ev.data);
        state.typingMap[pid] = count;
        updateTypingUI(pid);
        if (state.holes.some((h) => h.pid === pid)) renderFeed();
      } catch (_) {}
    });

    es.addEventListener("star_update", (ev) => {
      try {
        const { pid, likenum } = JSON.parse(ev.data);
        const h = state.holes.find((x) => x.pid === pid);
        if (h) {
          h.likenum = likenum;
          renderFeed();
        }
        if (state.currentHole && state.currentHole.pid === pid) {
          state.currentHole.likenum = likenum;
          const span = $("threadStarNum");
          if (span) span.textContent = String(likenum);
        }
      } catch (_) {}
    });

    es.addEventListener("hot_update", (ev) => {
      try {
        const { pid, is_hot } = JSON.parse(ev.data);
        applyHotUpdate(pid, is_hot);
      } catch (_) {}
    });

    es.addEventListener("delete_hole", (ev) => {
      try {
        const { pid } = JSON.parse(ev.data);
        state.holes = state.holes.filter((h) => h.pid !== pid);
        delete state.citedCache[String(pid)];
        if (state.currentHole && state.currentHole.pid === pid) {
          closeHole(true);
          showToast(`树洞 #${pid} 已被管理员删除`);
        }
        renderFeed();
      } catch (_) {}
    });

    es.addEventListener("delete_comment", (ev) => {
      try {
        const { pid, cid, reply_count } = JSON.parse(ev.data);
        applyDeletedComment(pid, cid, reply_count);
      } catch (_) {}
    });

    es.addEventListener("notification", (ev) => {
      try {
        const { item, unread_count } = JSON.parse(ev.data);
        if (item) {
          state.notifications.unshift(item);
          if (state.notifications.length > 60) state.notifications.pop();
        }
        state.unreadCount = typeof unread_count === "number" ? unread_count : state.unreadCount + 1;
        updateNotifBadge();
        if (!el.notifOverlay.classList.contains("hidden")) {
          renderNotifications();
        }
      } catch (_) {}
    });

    es.onerror = () => {
      // Browser EventSource reconnects automatically
    };
  }

  // ==================== Event Listeners ====================
  async function refreshAll() {
    spinBtn(el.refreshBtn);
    await loadFeed(false);
    if (state.currentHole) {
      openHole(state.currentHole.pid, "none");
    }
  }

  // Hidden Easter Egg #1: Rapidly click topbar logo/title 5 times within 2s to toggle God Mode
  let brandClickTimes = [];
  let brandResetTimer = null;
  el.brandBtn.addEventListener("click", () => {
    const now = Date.now();
    brandClickTimes = brandClickTimes.filter((t) => now - t <= 2000);
    brandClickTimes.push(now);

    if (brandClickTimes.length >= 5) {
      brandClickTimes = [];
      clearTimeout(brandResetTimer);
      toggleGodMode();
      return;
    }

    clearTimeout(brandResetTimer);
    brandResetTimer = setTimeout(() => {
      window.scrollTo({ top: 0, behavior: "smooth" });
      state.q = "";
      el.searchInput.value = "";
      el.searchClear.classList.add("hidden");
      state.tag = "全部";
      setMode("latest");
    }, 280);
  });

  el.refreshBtn.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
    refreshAll();
  });

  if (el.threadRefreshBtn) {
    el.threadRefreshBtn.addEventListener("click", () => {
      if (!state.currentHole) return;
      spinBtn(el.threadRefreshBtn);
      openHole(state.currentHole.pid, "none");
    });
  }

  // Hidden Easter Egg #2: Type "/god" in search box and press Enter
  el.searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const raw = el.searchInput.value.trim();
    if (raw.toLowerCase() === "/god") {
      el.searchInput.value = "";
      state.q = "";
      el.searchClear.classList.add("hidden");
      el.searchInput.blur();
      toggleGodMode();
      return;
    }
    state.q = raw;
    el.searchClear.classList.toggle("hidden", !state.q);
    el.searchInput.blur();
    loadFeed(false);
  });

  el.searchInput.addEventListener("input", () => {
    el.searchClear.classList.toggle("hidden", !el.searchInput.value);
    if (!el.searchInput.value && state.q) {
      state.q = "";
      loadFeed(false);
    }
  });

  el.searchClear.addEventListener("click", () => {
    el.searchInput.value = "";
    state.q = "";
    el.searchClear.classList.add("hidden");
    loadFeed(false);
  });

  function searchInlineHashtag(tagText) {
    if (!isDesktop() && state.currentHole) {
      closeHole(false);
    }
    const q = `#${tagText}`;
    el.searchInput.value = q;
    state.q = q;
    el.searchClear.classList.remove("hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });
    loadFeed(false);
  }

  el.themeBtn.addEventListener("click", () => {
    state.darkMode = !state.darkMode;
    localStorage.setItem("pku_th_dark", state.darkMode ? "1" : "0");
    applyTheme();
  });

  if (el.godFooterExit) {
    el.godFooterExit.addEventListener("click", () => toggleGodMode(false));
  }

  document.querySelectorAll(".sort-tab").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  el.newBanner.addEventListener("click", () => {
    if (el.topbar) el.topbar.classList.remove("topbar-hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });
    loadFeed(false);
  });

  // Mobile auto-hide header on scroll down (swipe up) to free reading space, reveal smoothly on scroll up
  let lastScrollY = window.scrollY || 0;
  let scrollAccum = 0;
  let scrollRafPending = false;
  function handleMobileHeaderScroll() {
    scrollRafPending = false;
    if (!el.topbar) return;
    if (isDesktop()) {
      el.topbar.classList.remove("topbar-hidden");
      return;
    }
    if (
      document.body.classList.contains("modal-open") ||
      document.body.classList.contains("mobile-thread-open") ||
      document.activeElement === el.searchInput
    ) {
      return;
    }
    const y = Math.max(0, window.scrollY || 0);
    const dy = y - lastScrollY;
    lastScrollY = y;

    if (y <= 16) {
      scrollAccum = 0;
      el.topbar.classList.remove("topbar-hidden");
      return;
    }
    const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
    if (y >= maxScroll - 8 && dy > 0) {
      return;
    }

    if ((dy > 0 && scrollAccum < 0) || (dy < 0 && scrollAccum > 0)) {
      scrollAccum = 0;
    }
    scrollAccum += dy;

    const headerH = el.topbar.offsetHeight || 80;
    if (scrollAccum > 16 && y > headerH) {
      el.topbar.classList.add("topbar-hidden");
      scrollAccum = 0;
    } else if (scrollAccum < -12) {
      el.topbar.classList.remove("topbar-hidden");
      scrollAccum = 0;
    }
  }
  window.addEventListener(
    "scroll",
    () => {
      if (!scrollRafPending) {
        scrollRafPending = true;
        requestAnimationFrame(handleMobileHeaderScroll);
      }
    },
    { passive: true }
  );

  el.loadMoreBtn.addEventListener("click", () => {
    state.offset += state.limit;
    loadFeed(true);
  });

  // Feed click delegation
  el.feedList.addEventListener("click", async (e) => {
    const moreBtn = e.target.closest("[data-more-hole]");
    if (moreBtn) {
      e.stopPropagation();
      openHoleMoreMenu(moreBtn, Number(moreBtn.dataset.moreHole), moreBtn.dataset.isMine === "1", moreBtn.dataset.isHot === "1");
      return;
    }

    const hashLink = e.target.closest("[data-search-tag]");
    if (hashLink) {
      e.preventDefault();
      e.stopPropagation();
      searchInlineHashtag(hashLink.dataset.searchTag);
      return;
    }

    const jump = e.target.closest("[data-jump-pid]");
    if (jump) {
      e.preventDefault();
      e.stopPropagation();
      openHole(Number(jump.dataset.jumpPid));
      return;
    }

    const starBtn = e.target.closest("[data-star-pid]");
    if (starBtn) {
      e.stopPropagation();
      const pid = Number(starBtn.dataset.starPid);
      requireLogin(async () => {
        try {
          const res = await api(`/api/holes/${pid}/star`, { method: "POST" });
          const h = state.holes.find((x) => x.pid === pid);
          if (h) {
            h.starred = res.starred;
            h.likenum = res.likenum;
            renderFeed();
          }
          if (state.currentHole && state.currentHole.pid === pid) {
            state.currentHole.starred = res.starred;
            state.currentHole.likenum = res.likenum;
            renderThread(state.currentHole);
          }
        } catch (err) {
          showToast(err.message);
        }
      }, "登录后可关注收藏树洞");
      return;
    }

    const card = e.target.closest(".hole-card");
    if (card) {
      openHole(Number(card.dataset.pid));
    }
  });

  // Thread interactions
  el.threadCloseBtn.addEventListener("click", () => closeHole(true));
  if (el.desktopCloseBtn) {
    el.desktopCloseBtn.addEventListener("click", () => closeHole(true));
  }

  el.threadBody.addEventListener("click", (e) => {
    const moreC = e.target.closest("[data-more-comment]");
    if (moreC) {
      e.stopPropagation();
      openCommentMoreMenu(
        moreC,
        Number(moreC.dataset.cPid),
        Number(moreC.dataset.moreComment),
        moreC.dataset.cSpeaker,
        Number(moreC.dataset.cFloor),
        moreC.dataset.cMine === "1"
      );
      return;
    }
    const lb = e.target.closest("[data-lightbox]");
    if (lb) {
      el.lightboxImg.src = lb.dataset.lightbox;
      el.lightbox.classList.remove("hidden");
      return;
    }
    const hashLink = e.target.closest("[data-search-tag]");
    if (hashLink) {
      e.preventDefault();
      e.stopPropagation();
      searchInlineHashtag(hashLink.dataset.searchTag);
      return;
    }

    const jump = e.target.closest("[data-jump-pid]");
    if (jump) {
      e.preventDefault();
      e.stopPropagation();
      openHole(Number(jump.dataset.jumpPid));
      return;
    }
    const quoteToggle = e.target.closest("[data-toggle-quote]");
    if (quoteToggle) {
      e.stopPropagation();
      quoteToggle.classList.toggle("expanded");
      return;
    }
    const ccard = e.target.closest(".comment-card");
    if (ccard) {
      requireLogin(() => {
        setQuote(Number(ccard.dataset.quoteCid), ccard.dataset.quoteSpeaker, ccard.dataset.quoteText);
      }, "登录后可 Re 引用回复");
    }
  });

  el.lightbox.addEventListener("click", () => {
    el.lightbox.classList.add("hidden");
    el.lightboxImg.src = "";
  });

  el.quoteCancelBtn.addEventListener("click", clearQuote);

  el.threadStarBtn.addEventListener("click", async () => {
    if (!state.currentHole) return;
    const pid = state.currentHole.pid;
    requireLogin(async () => {
      try {
        const res = await api(`/api/holes/${pid}/star`, { method: "POST" });
        state.currentHole.starred = res.starred;
        state.currentHole.likenum = res.likenum;
        renderThread(state.currentHole);
        const h = state.holes.find((x) => x.pid === pid);
        if (h) {
          h.starred = res.starred;
          h.likenum = res.likenum;
          renderFeed();
        }
      } catch (err) {
        showToast(err.message);
      }
    }, "登录后可关注收藏树洞");
  });

  if (el.threadMoreBtn) {
    el.threadMoreBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!state.currentHole || state.currentHole.is_archive) return;
      openHoleMoreMenu(el.threadMoreBtn, state.currentHole.pid, !!state.currentHole.is_mine, !!state.currentHole.is_hot);
    });
  }

  // Action menu click & outside-close
  if (el.actionMenu) {
    el.actionMenu.addEventListener("click", (e) => {
      e.stopPropagation();
      const btn = e.target.closest("[data-menu-idx]");
      if (!btn) return;
      const fn = el.actionMenu._handlers && el.actionMenu._handlers[Number(btn.dataset.menuIdx)];
      closeActionMenu();
      if (typeof fn === "function") fn();
    });
  }
  document.addEventListener("click", (e) => {
    if (el.actionMenu && !el.actionMenu.classList.contains("hidden")) {
      if (!e.target.closest("#actionMenu") && !e.target.closest(".more-btn") && !e.target.closest("#threadMoreBtn")) {
        closeActionMenu();
      }
    }
  });
  window.addEventListener("scroll", closeActionMenu, { passive: true });
  el.threadScroll.addEventListener("scroll", closeActionMenu, { passive: true });

  // Report modal listeners
  el.reportBackdrop.addEventListener("click", closeReportModal);
  el.reportCloseBtn.addEventListener("click", closeReportModal);
  el.reportReasons.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-reason]");
    if (!chip) return;
    state.reportReason = chip.dataset.reason;
    el.reportReasons.querySelectorAll(".tag-chip").forEach((b) => {
      b.classList.toggle("active", b.dataset.reason === state.reportReason);
    });
  });
  el.reportForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.reportTarget) return;
    const extra = el.reportDetail.value.trim();
    const reason = extra ? `${state.reportReason}：${extra}` : state.reportReason;
    el.reportError.classList.add("hidden");
    el.reportSubmitBtn.disabled = true;
    try {
      await api("/api/reports", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_type: state.reportTarget.target_type,
          pid: state.reportTarget.pid,
          cid: state.reportTarget.cid,
          reason,
        }),
      });
      closeReportModal();
      showToast("已提交举报，管理员将收到通知");
    } catch (err) {
      el.reportError.textContent = err.message || "举报失败";
      el.reportError.classList.remove("hidden");
    } finally {
      el.reportSubmitBtn.disabled = false;
    }
  });

  // Notifications modal listeners
  if (el.notifBtn) {
    el.notifBtn.addEventListener("click", openNotifModal);
  }
  el.notifBackdrop.addEventListener("click", closeNotifModal);
  el.notifCloseBtn.addEventListener("click", closeNotifModal);
  el.notifReadAllBtn.addEventListener("click", async () => {
    try {
      await api("/api/notifications/read", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      state.notifications.forEach((n) => (n.is_read = 1));
      state.unreadCount = 0;
      updateNotifBadge();
      renderNotifications();
    } catch (err) {
      showToast(err.message);
    }
  });
  el.notifList.addEventListener("click", async (e) => {
    const delP = e.target.closest("[data-notif-del-pid]");
    if (delP) {
      e.stopPropagation();
      const pid = Number(delP.dataset.notifDelPid);
      const nid = Number(delP.dataset.notifId);
      await deleteHoleWithConfirm(pid, false);
      api("/api/notifications/read", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: nid }) }).then(() => loadNotifications()).catch(() => {});
      return;
    }
    const delC = e.target.closest("[data-notif-del-cid]");
    if (delC) {
      e.stopPropagation();
      const cid = Number(delC.dataset.notifDelCid);
      const nid = Number(delC.dataset.notifId);
      await deleteCommentWithConfirm(cid, "被举报楼层", "", false);
      api("/api/notifications/read", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: nid }) }).then(() => loadNotifications()).catch(() => {});
      return;
    }
    const jumpBtn = e.target.closest("[data-notif-jump]");
    const row = e.target.closest("[data-notif-item]");
    if (!row && !jumpBtn) return;
    const nid = Number((jumpBtn && jumpBtn.dataset.notifId) || (row && row.dataset.notifItem));
    const pid = Number((jumpBtn && jumpBtn.dataset.notifJump) || (row && row.dataset.notifPid));
    const found = state.notifications.find((x) => x.id === nid);
    if (found && !found.is_read) {
      found.is_read = 1;
      state.unreadCount = Math.max(0, state.unreadCount - 1);
      updateNotifBadge();
      api("/api/notifications/read", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: nid }) }).catch(() => {});
    }
    if (pid) {
      closeNotifModal();
      openHole(pid);
    } else {
      renderNotifications();
    }
  });

  if (el.guestLoginBtn) {
    el.guestLoginBtn.addEventListener("click", () => openAuthModal("login"));
  }

  // Auth & Account event listeners
  if (el.authBtn) {
    el.authBtn.addEventListener("click", () => {
      if (state.user) openAccountModal();
      else openAuthModal("login");
    });
  }
  el.authBackdrop.addEventListener("click", closeAuthModal);
  el.authCloseBtn.addEventListener("click", closeAuthModal);
  el.authTabLogin.addEventListener("click", () => setAuthMode("login"));
  el.authTabRegister.addEventListener("click", () => setAuthMode("register"));

  el.authForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = el.authUsername.value.trim();
    const password = el.authPassword.value;
    el.authError.classList.add("hidden");

    if (state.authMode === "register" && password !== el.authConfirm.value) {
      el.authError.textContent = "两次输入的密码不一致";
      el.authError.classList.remove("hidden");
      return;
    }

    el.authSubmitBtn.disabled = true;
    try {
      const endpoint = state.authMode === "register" ? "/api/auth/register" : "/api/auth/login";
      const res = await api(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      state.user = res.user;
      closeAuthModal();
      updateAuthUI();
      connectSSE();
      loadNotifications();
      loadFeed(false);
      showToast(state.authMode === "register" ? `注册成功，欢迎 ${state.user.username}` : `欢迎回来，${state.user.username}`);
      const pending = state.pendingAction;
      state.pendingAction = null;
      if (typeof pending === "function") pending();
    } catch (err) {
      el.authError.textContent = err.message || "操作失败";
      el.authError.classList.remove("hidden");
    } finally {
      el.authSubmitBtn.disabled = false;
    }
  });

  el.accountBackdrop.addEventListener("click", closeAccountModal);
  el.accountCloseBtn.addEventListener("click", closeAccountModal);

  el.changePwdForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    el.pwdError.classList.add("hidden");
    el.changePwdBtn.disabled = true;
    try {
      await api("/api/auth/change-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          old_password: el.oldPwdInput.value,
          new_password: el.newPwdInput.value,
        }),
      });
      el.oldPwdInput.value = "";
      el.newPwdInput.value = "";
      showToast("密码已修改");
    } catch (err) {
      el.pwdError.textContent = err.message || "修改失败";
      el.pwdError.classList.remove("hidden");
    } finally {
      el.changePwdBtn.disabled = false;
    }
  });

  el.logoutBtn.addEventListener("click", async () => {
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch (_) {}
    state.user = null;
    state.notifications = [];
    state.unreadCount = 0;
    closeAccountModal();
    updateAuthUI();
    connectSSE();
    loadFeed(false);
    showToast("已退出登录");
  });

  if (el.summonBtn) {
    el.summonBtn.addEventListener("click", async () => {
      if (!state.currentHole) return;
      try {
        await api(`/api/holes/${state.currentHole.pid}/summon`, { method: "POST" });
        showToast(`已捞一下 #${state.currentHole.pid}`);
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  // Auto-grow reply textarea
  el.replyInput.addEventListener("input", () => {
    el.replyInput.style.height = "auto";
    el.replyInput.style.height = Math.min(120, el.replyInput.scrollHeight) + "px";
  });

  el.replyForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.currentHole) return;
    const text = el.replyInput.value.trim();
    if (!text) return;

    el.replySendBtn.disabled = true;
    try {
      const comment = await api(`/api/holes/${state.currentHole.pid}/comments`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, quote_cid: state.quoteCid }),
      });
      el.replyInput.value = "";
      el.replyInput.style.height = "auto";
      clearQuote();
      if (!state.currentHole.comments.some((c) => c.cid === comment.cid)) {
        state.currentHole.comments.push(comment);
        renderThread(state.currentHole);
        resolveCitations([{ text: comment.text, selfPid: state.currentHole.pid }]);
      }
      el.threadScroll.scrollTop = el.threadScroll.scrollHeight;
    } catch (err) {
      showToast(err.message);
    } finally {
      el.replySendBtn.disabled = false;
    }
  });

  // Compose interactions (require login)
  const triggerCompose = () => requireLogin(openCompose, "请先登录后再发表树洞");
  el.composeFab.addEventListener("click", triggerCompose);
  el.topComposeBtn.addEventListener("click", triggerCompose);
  el.composeBackdrop.addEventListener("click", closeCompose);
  el.composeCancelBtn.addEventListener("click", closeCompose);

  el.composeText.addEventListener("input", () => {
    el.composeCounter.textContent = `${el.composeText.value.length} / 2000`;
  });

  el.composeTags.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-ctag]");
    if (!chip) return;
    const t = chip.dataset.ctag;
    state.composeTag = state.composeTag === t ? "" : t;
    renderComposeTags();
  });

  el.composeFile.addEventListener("change", async () => {
    const f = el.composeFile.files && el.composeFile.files[0];
    if (!f) return;
    const compressed = await compressImageIfNeeded(f);
    state.composeFile = compressed;
    el.composeImgPreview.src = URL.createObjectURL(compressed);
    el.composeImgWrap.classList.remove("hidden");
  });

  el.composeImgRemove.addEventListener("click", () => {
    state.composeFile = null;
    el.composeFile.value = "";
    el.composeImgWrap.classList.add("hidden");
    el.composeImgPreview.src = "";
  });

  el.composeSubmitBtn.addEventListener("click", async () => {
    const text = el.composeText.value.trim();
    if (!text && !state.composeFile) {
      showToast("先写点内容或选一张图吧～");
      return;
    }
    el.composeSubmitBtn.disabled = true;
    el.composeSubmitBtn.textContent = "发表中...";
    try {
      const fd = new FormData();
      fd.append("text", text);
      fd.append("tag", state.composeTag);
      if (state.composeFile) fd.append("image", state.composeFile);

      const hole = await api("/api/holes", { method: "POST", body: fd });
      clearComposeForm();
      closeCompose();
      if (!state.holes.some((h) => h.pid === hole.pid)) {
        state.holes.unshift(hole);
        renderFeed();
      }
      showToast(`发表成功 #${hole.pid}`);
      openHole(hole.pid);
    } catch (err) {
      showToast(err.message);
    } finally {
      el.composeSubmitBtn.disabled = false;
      el.composeSubmitBtn.textContent = "发表";
    }
  });

  // Keyboard shortcuts on desktop (J/K navigate, R refresh, Esc close)
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    const editing = tag === "INPUT" || tag === "TEXTAREA" || e.target.isContentEditable;

    if (e.key === "Escape") {
      if (el.actionMenu && !el.actionMenu.classList.contains("hidden")) {
        closeActionMenu();
        return;
      }
      if (!el.lightbox.classList.contains("hidden")) {
        el.lightbox.classList.add("hidden");
        el.lightboxImg.src = "";
        return;
      }
      if (!el.reportOverlay.classList.contains("hidden")) {
        closeReportModal();
        return;
      }
      if (!el.notifOverlay.classList.contains("hidden")) {
        closeNotifModal();
        return;
      }
      if (!el.authOverlay.classList.contains("hidden")) {
        closeAuthModal();
        return;
      }
      if (!el.accountOverlay.classList.contains("hidden")) {
        closeAccountModal();
        return;
      }
      if (!el.composeOverlay.classList.contains("hidden")) {
        closeCompose();
        return;
      }
      if (state.currentHole) {
        closeHole(true);
      }
      return;
    }

    if (editing || e.metaKey || e.ctrlKey || e.altKey) return;

    if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      refreshAll();
    } else if ((e.key === "j" || e.key === "k") && state.holes.length) {
      e.preventDefault();
      const idx = state.holes.findIndex((h) => h.pid === state.selectedPid);
      let nextIdx;
      if (idx < 0) {
        nextIdx = 0;
      } else {
        nextIdx = e.key === "j" ? Math.min(state.holes.length - 1, idx + 1) : Math.max(0, idx - 1);
      }
      const nextHole = state.holes[nextIdx];
      if (nextHole && nextHole.pid !== state.selectedPid) {
        openHole(nextHole.pid, "replace");
        const card = el.feedList.querySelector(`.hole-card[data-pid="${nextHole.pid}"]`);
        if (card) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    }
  });

  // Back button closes thread naturally on mobile
  window.addEventListener("popstate", () => {
    const m = location.hash.match(/^#hole\/(\d+)$/);
    if (m) {
      openHole(Number(m[1]), "none");
    } else if (state.currentHole) {
      closeHole(false);
    }
  });

  // Handle responsive viewport switches smoothly
  DESKTOP_MQ.addEventListener("change", () => {
    updateHeaderHeightVar();
    if (isDesktop()) {
      document.body.classList.remove("mobile-thread-open");
      if (el.topbar) el.topbar.classList.remove("topbar-hidden");
    } else if (state.currentHole) {
      document.body.classList.add("mobile-thread-open");
    }
  });

  window.addEventListener("resize", updateHeaderHeightVar);

  // Boot
  applyTheme();
  syncModeButtons();
  if (el.godFooterBar) el.godFooterBar.classList.toggle("hidden", !state.godMode);
  if (el.summonBtn) el.summonBtn.classList.toggle("hidden", !state.godMode || !state.user);
  updateHeaderHeightVar();
  loadMeta();
  loadCurrentUser().then(() => loadFeed(false)).then(() => {
    updateHeaderHeightVar();
    const m = location.hash.match(/^#hole\/(\d+)$/);
    if (m) {
      openHole(Number(m[1]), "none");
    }
  });
  connectSSE();
})();
