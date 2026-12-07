// HALT, in one place for the whole console: the button in the top right corner of the header, on every view, and Escape
// pressed twice from anywhere, a view's own page included. Loaded by the console and by every page it embeds.
//
// - Inside the console a page hands both to the console (class "in-console" on its <html> hides its own HALT button:
//   there is one, and it does not move). Opened in its own tab a page keeps its own button, and Escape twice works.
// - It only ever stops: a second press stops again, it never starts anything.
// - The stop is sent twice, the second time to the manager's other port. A browser gives one address six
//   connections, and a console whose requests are all waiting would hold the stop back too; the other port has
//   its own six. Stopping twice does no harm.
(function () {
  let consoleWin = null;
  try { if (window.top !== window && window.top.location.origin === location.origin) consoleWin = window.top; } catch (e) { /* another site's frame */ }
  if (consoleWin) document.documentElement.classList.add("in-console");

  async function send() {
    try {
      const other = location.port === "8092" ? "" : ":8092";
      navigator.sendBeacon(`${location.protocol}//${location.hostname}${other}/api/halt`);
    } catch (e) { /* no second port here */ }
    const r = await fetch("/api/halt", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}", keepalive: true });
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }

  async function halt(how) {
    const btn = document.getElementById("hdr-halt"), say = typeof window.toast === "function" ? window.toast : () => {};
    if (btn) btn.classList.add("busy");
    try {
      const r = await send();
      if (r.ok === false || (r.did || []).includes("no ROS bridge")) throw new Error(r.error || "this console has no robot (no ROS bridge): nothing was stopped");
      say("HALTED" + (how ? " (" + how + ")" : "") + ": " + ((r.did || []).join(" · ") || "sent"), "ok");
      if (btn) { btn.classList.add("sent"); setTimeout(() => btn.classList.remove("sent"), 1500); }
      return r;
    } catch (e) {
      say("HALT did not get through: " + e + ". Use the pad's dead man or the big button.", "err");
      throw e;
    } finally { if (btn) btn.classList.remove("busy"); }
  }
  window.rdHalt = (how) => (consoleWin && consoleWin.rdHalt ? consoleWin.rdHalt(how) : halt(how));

  // Escape twice within 0.7 s. One Escape keeps what it means on the page (close, disarm the drive pad, back to orbit).
  let last = 0;
  window.rdEscape = () => {
    if (consoleWin && consoleWin.rdEscape) return consoleWin.rdEscape();
    const now = Date.now();
    if (now - last < 700) { last = 0; window.rdHalt("Esc twice").catch(() => {}); } else last = now;
  };
  window.addEventListener("keydown", (e) => { if (e.key === "Escape" && !e.repeat) window.rdEscape(); }, true);

  const wire = () => { const btn = document.getElementById("hdr-halt"); if (btn) btn.addEventListener("click", () => window.rdHalt().catch(() => {})); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire); else wire();
})();
